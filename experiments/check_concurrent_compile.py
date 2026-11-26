#!/usr/bin/env python3
"""Exercise fresh native attention compilations concurrently, without weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import traceback

ROOT=Path(os.environ['H3_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    import torch
    import infinicore as ic
    from songshan_h3.attention_bridge import install
    from songshan_h3.attention_policy import configure
    from check_attention_bridge import math_attention_reference
    install()
    configure('score-fp32-kpack2-causal')
    report=dict(completed=False,scope='Concurrent native callback compilation only; no model or performance claim',
        device_count=torch.cuda.device_count(),results=[])

    def check(worker):
        device=worker%torch.cuda.device_count()
        torch.cuda.set_device(device)
        ic.set_device(ic.device('cuda',device))
        results=[]
        # Same bindings start together, stressing simultaneous first JIT use.
        for length,heads,kv_heads,causal,dtype in (
            (307,4,1,True,torch.bfloat16),(1301,14,14,False,torch.bfloat16),
            (211,4,1,True,torch.float16),(977,14,14,False,torch.float16)):
            q=torch.randn(1,length,heads,128,device=f'cuda:{device}',dtype=dtype)
            k,v=(torch.randn(1,length,kv_heads,128,device=q.device,dtype=dtype) for _ in range(2))
            output=torch.empty_like(q)
            def wrap(t):
                return ic.strided_from_blob(t.data_ptr(),list(t.shape),list(t.stride()),
                    dtype=ic.bfloat16 if dtype==torch.bfloat16 else ic.float16,device=ic.device('cuda',device))
            ic.mha(*(wrap(t) for t in (q,k,v)),scale=128**-.5,is_causal=causal,out=wrap(output))
            torch.cuda.synchronize(device)
            expected=math_attention_reference(*(t.permute(0,2,1,3) for t in (q,k,v)),
                is_causal=causal,enable_gqa=heads!=kv_heads).permute(0,2,1,3)
            torch.testing.assert_close(output,expected,rtol=.04,atol=.03)
            results.append(dict(worker=worker,device=device,length=length,heads=heads,kv_heads=kv_heads,
                                causal=causal,dtype=str(dtype)))
        return results

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for result in pool.map(check,range(4)):
                report['results'].extend(result)
        report['completed']=True
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['completed'] else 1


if __name__=='__main__':raise SystemExit(main())
