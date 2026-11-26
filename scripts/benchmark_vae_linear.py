#!/usr/bin/env python3
"""Check and time NineToothed GEMM layouts at observed decoder dimensions."""
import json
from pathlib import Path
import statistics
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from songshan_h3.linear_variants import kernel
from songshan_h3.vae_kernels import linear_kernel


def main():
    torch.manual_seed(191)
    output=ROOT/'artifacts/vae-linear-experiment.json'
    report=dict(results=[],scope='Operator experiments at observed shapes; overlaps independent reference allocation',
                end_to_end_speedup_verified=False)
    configurations=((32,64,32,4,1),(64,64,32,4,1),(64,128,32,4,1),
        (128,64,32,4,1),(128,128,32,4,1),(128,128,32,8,1),
        (64,128,64,4,2),(128,128,32,8,2))
    with torch.inference_mode():
        for inputs,outputs in ((2048,2048),(2048,16384),(8192,2048)):
            x=torch.randn(1797,inputs,device='cuda',dtype=torch.bfloat16)
            weight=torch.randn(outputs,inputs,device='cuda',dtype=torch.bfloat16)*0.02
            bias=torch.randn(outputs,device='cuda',dtype=torch.bfloat16)
            expected=F.linear(x,weight,bias)
            actual=torch.empty_like(expected)
            for configuration in configurations:
                record=dict(inputs=inputs,outputs=outputs,rows=1797,configuration=configuration,passed=False)
                try:
                    function=(linear_kernel(inputs,outputs,True,False) if configuration==configurations[0]
                              else kernel(inputs,outputs,True,False,*configuration))
                    function(x,weight,bias,True,False,actual)
                    torch.testing.assert_close(actual,expected,rtol=0.02,atol=0.035)
                    error=float(torch.linalg.vector_norm(actual.float()-expected.float())/
                                torch.linalg.vector_norm(expected.float()))
                    assert error<0.004 and bool(torch.isfinite(actual).all())
                    for _ in range(2):function(x,weight,bias,True,False,actual)
                    samples=[]
                    for _ in range(7):
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record();function(x,weight,bias,True,False,actual);end.record();end.synchronize()
                        samples.append(start.elapsed_time(end))
                    record.update(passed=True,milliseconds=statistics.median(samples),timing_samples_ms=samples,
                                  relative_l2_error=error)
                    print(inputs,outputs,configuration,record['milliseconds'],'ms',flush=True)
                except Exception:
                    record['error']=traceback.format_exc()
                    print(record['error'],flush=True)
                report['results'].append(record)
                output.write_text(json.dumps(report,indent=2)+'\n')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
