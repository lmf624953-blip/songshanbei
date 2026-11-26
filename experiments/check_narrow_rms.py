#!/usr/bin/env python3
"""Measure row-grouped NineToothed RMS against native Core, without inference hooks."""
import argparse
from functools import partial
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import infinicore as ic
from infinicore.nn import functional as core_f
import ninetoothed as nt
import ninetoothed.language as ntl
from songshan_h3.compiler_compat import configure_hygon_compiler


def arrangement(input,weight,epsilon,output,*,rows):
    return (input.tile((rows,128)),
            weight[None,:].expand((input.shape[0],-1)).tile((rows,128)),
            epsilon,output.tile((rows,128)))


def application(input,weight,epsilon,output):
    values=input.to(ntl.float32)
    inverse=ntl.rsqrt(ntl.sum(values*values,1)/128.0+epsilon)
    output=values*inverse[:,None]*weight.to(ntl.float32)


def wrap(tensor):
    dtype={torch.bfloat16:ic.bfloat16,torch.float16:ic.float16}[tensor.dtype]
    return ic.strided_from_blob(tensor.data_ptr(),list(tensor.shape),list(tensor.stride()),
        dtype=dtype,device=ic.device('cuda',tensor.device.index))


def measure(function):
    for _ in range(4):function()
    torch.cuda.synchronize()
    samples=[]
    for _ in range(9):
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(10):function()
        end.record();end.synchronize()
        samples.append(start.elapsed_time(end)/10)
    return dict(median_ms=statistics.median(samples),samples_ms=samples)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    configure_hygon_compiler()
    ic.set_device(ic.device('cuda',0))
    torch.manual_seed(231)
    report=dict(completed=False,registered_in_inference=False,cases=[])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with torch.inference_mode():
        for count,stride,dtype in ((67,128,torch.bfloat16),(40653*7,128,torch.bfloat16),
                                  (40653*14,128,torch.bfloat16),(4097,384,torch.bfloat16),
                                  (4097,128,torch.float16)):
            source=torch.randn(count,stride,device='cuda',dtype=dtype)[:,:128]
            weight=torch.randn(128,device='cuda',dtype=dtype)
            expected=torch.empty((count,128),device='cuda',dtype=dtype)
            output=torch.empty_like(expected)
            core_input,core_weight,core_output=map(wrap,(source,weight,expected))
            def native():core_f.rms_norm(core_input,[128],core_weight,1e-5,out=core_output)
            native();ic.sync_device()
            reference=(source.float()*torch.rsqrt(source.float().square().mean(-1,keepdim=True)+1e-5)
                       *weight.float()).to(dtype)
            torch.testing.assert_close(expected,reference,atol=.016,rtol=.016)
            case=dict(rows=count,stride=stride,dtype=str(dtype),native=measure(native),candidates=[])
            for rows,warps in ((1,4),(2,4),(4,4),(8,4),(16,4),(32,4),(8,8),
                               (1,1),(1,2),(4,1),(4,2),(8,1),(8,2)):
                function=nt.make(partial(arrangement,rows=rows),application,
                    (nt.Tensor(shape=(None,128),other=0),nt.Tensor(shape=(128,)),
                     nt.Tensor(0,dtype=nt.float32),nt.Tensor(shape=(None,128))),
                    backend='triton',platform='hygon-bw1000',num_warps=warps,num_stages=1,
                    max_num_configs=1,enable_fp_fusion=False)
                def candidate():function(source,weight,1e-5,output)
                candidate();torch.cuda.synchronize()
                torch.testing.assert_close(output,expected,atol=.016,rtol=.016)
                error=float(torch.linalg.vector_norm(output.float()-expected.float()) /
                            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                assert error<.001
                record=dict(rows_per_program=rows,warps=warps,relative_l2_error=error,
                            **measure(candidate))
                case['candidates'].append(record)
                print(count,stride,dtype,record,flush=True)
            case['native_after']=measure(native)
            report['cases'].append(case)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
    report['completed']=True
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
