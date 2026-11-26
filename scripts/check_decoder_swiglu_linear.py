#!/usr/bin/env python3
"""Check gated GEMM epilogue fusion and measure candidate layouts."""
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.decoder_swiglu_linear import linear_swiglu
from songshan_h3.linear_variants import linear
from songshan_h3.video_decoder_kernels import swiglu


def main():
    torch.manual_seed(227)
    report=dict(results=[],end_to_end_speedup_verified=False,overlaps_reference_allocation=True)
    destination=ROOT/'artifacts/decoder-swiglu-linear-check.json'
    with torch.inference_mode():
        for rows,inputs,outputs,strided in ((34,64,128,True),(1797,2048,8192,False)):
            source=torch.randn(1,rows,inputs*(2 if strided else 1),device='cuda',dtype=torch.bfloat16)
            x=source[...,::2] if strided else source
            weight=torch.randn(outputs*2,inputs,device='cuda',dtype=torch.bfloat16)*0.02
            bias=torch.randn(outputs*2,device='cuda',dtype=torch.bfloat16)
            def original():
                a,b=linear(x,weight,bias).chunk(2,dim=-1)
                return swiglu(a,b)
            expected=original()
            for layout in ((64,64,32,4,2),(64,128,32,4,2),(128,128,32,8,2)):
                record=dict(shape=[1,rows,inputs],outputs=outputs,layout=layout,passed=False)
                try:
                    actual=linear_swiglu(x,weight,bias,layout=layout)
                    error=float(torch.linalg.vector_norm(actual.float()-expected.float())/
                        torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                    torch.testing.assert_close(actual,expected,rtol=0.02,atol=0.03)
                    assert error<0.001
                    times={}
                    for name,function in (('separate',original),('fused',lambda:linear_swiglu(x,weight,bias,layout=layout))):
                        function();torch.cuda.synchronize()
                        samples=[]
                        for _ in range(7):
                            begin=time.perf_counter();function();torch.cuda.synchronize()
                            samples.append((time.perf_counter()-begin)*1000)
                        times[name]=statistics.median(samples)
                    record.update(passed=True,relative_l2_error=error,milliseconds=times)
                except Exception:
                    record['error']=traceback.format_exc()
                print(json.dumps(record),flush=True)
                report['results'].append(record)
                destination.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if all(item['passed'] for item in report['results']) else 1


if __name__=='__main__':
    raise SystemExit(main())
