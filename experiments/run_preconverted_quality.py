#!/usr/bin/env python3
"""Full-work A/B/A/B quality trial for the isolated overflow-safe precision path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['H3_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(HERE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--gpus',default='0,1,2,3')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    path=args.output_dir/'quality.json'
    report=dict(completed=False,requests=[],performance_claim=False,
        registered_in_default_inference=False,generated_results_reused=False,reduced_work=False,
        experiment_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),HERE/'preconverted_attention_values.py')})
    def save(phase):
        report.update(phase=phase,updated_unix_seconds=time.time())
        path.write_text(json.dumps(report,indent=2)+'\n')
        print('Preconverted quality phase:',phase,flush=True)
    from songshan_h3 import attention_policy
    from songshan_h3.attention_bridge import install
    from songshan_h3.session import H3Session
    from preconverted_attention_values import kernels,launch,statistics
    from compare_outputs import compare
    import torch
    original=attention_policy.configure
    label='safe-preconverted-values-experiment'
    def configure(policy):
        if policy!=label:return original(policy)
        original('score-fp32-kpack2-causal')
        attention_policy._candidate=launch
        attention_policy._policy=label
    attention_policy.configure=configure
    devices=list(map(int,args.gpus.split(',')))
    try:
        save('preflight')
        install();kernels()
        # Run through the real native callback and each selected device stream.
        from check_attention_bridge import check_main_candidate
        configure(label)
        report['preflight']={str(device):check_main_candidate(device) for device in devices}
        # The TP4 model uses 14 heads with packed V and a two-element final flag
        # vector. Warm this exact binding on each device before native workers
        # can compile it simultaneously. Keep all keys and generated math intact.
        import infinicore as ic
        from check_attention_bridge import math_attention_reference
        for device in devices:
            torch.cuda.set_device(device);ic.set_device(ic.device('cuda',device))
            q,k=(torch.randn(1,40653,14,128,device=f'cuda:{device}',dtype=torch.bfloat16) for _ in range(2))
            packed=torch.randn(1,40653,42,128,device=q.device,dtype=q.dtype)
            v=packed[:,:,28:42,:]
            output=torch.empty_like(q)
            def wrap(tensor):
                return ic.strided_from_blob(tensor.data_ptr(),list(tensor.shape),list(tensor.stride()),
                    dtype=ic.bfloat16,device=ic.device('cuda',device))
            ic.mha(*(wrap(t) for t in (q,k,v)),scale=128**-.5,is_causal=False,out=wrap(output))
            ic.sync_device()
            rows=torch.linspace(0,40652,17,device=q.device).long()
            expected=math_attention_reference(q.index_select(1,rows).permute(0,2,1,3),
                k.permute(0,2,1,3),v.permute(0,2,1,3)).permute(0,2,1,3)
            actual=output.index_select(1,rows)
            torch.testing.assert_close(actual,expected,rtol=.04,atol=.03)
            report['preflight'][str(device)].append(dict(kind='actual_tp4_packed_v_binding',heads=14,
                sequence=40653,relative_l2_error=float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                    torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))))
            del q,k,v,packed,output,actual,expected,rows
            torch.cuda.empty_cache()
        report['prewarm_statistics']=statistics()
        save('loading_weights')
        with H3Session(args.model_path,devices) as session:
            report.update(runtime_identity=session.runtime_identity,model_startup_seconds=session.startup_seconds)
            request=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),height=768,width=1344,
                num_frames=124,steps=50,seed=42)
            for index,policy in enumerate(('score-fp32-kpack2-causal',label,'score-fp32-kpack2-causal',label)):
                report['active_request']=dict(index=index,policy=policy)
                save('generating')
                result=session.generate(dict(request,output=str(args.output_dir/f'{index:02d}-{policy}/video.mp4')),
                    attention_policy=policy,modulation_policy='ninetoothed-fused',
                    auxiliary_math_policy='ninetoothed-aux',vae_math_policy='ninetoothed-fl2va-vae-streaming',
                    trace_attention=False)
                assert attention_policy.current()==policy
                assert result['vae_adapter_calls']['pipeline']['video_decode_streaming']==1
                report['requests'].append(result)
                report['preconverted_statistics']=statistics()
                save('request_completed')
        requests=report['requests']
        report['comparisons']={name:compare(requests[a]['output'],requests[b]['output'],
            args.output_dir/f'{name}.json')['video'] for name,a,b in
            (('base_repeat',0,2),('candidate_repeat',1,3),('base_vs_candidate',2,3))}
        report['completed']=True
        save('completed')
        return 0
    except Exception:
        report['error']=traceback.format_exc();save('failed');print(report['error'],flush=True)
        return 1
    finally:attention_policy.configure=original;original('restored')


if __name__=='__main__':raise SystemExit(main())
