#!/usr/bin/env python3
"""Check packed QKV precision, noncontiguous inputs and actual-size timing."""
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.decoder_qkv import PackedQKV
from songshan_h3.linear_variants import linear


def main():
    torch.manual_seed(211)
    checks=[]
    with torch.inference_mode():
        for shape,strided,bias in (((2,17,64),True,True),((1,1797,2048),False,True),
                                   ((1,1797,2048),True,False)):
            width=shape[-1]
            source=torch.randn((*shape[:-1],width*2 if strided else width),device='cuda',dtype=torch.bfloat16)
            input=source[...,::2] if strided else source
            projections=[torch.nn.Linear(width,width,bias=bias,device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            packed=PackedQKV(*projections)
            expected=[module(input) for module in projections]
            actual=packed(input)
            errors=[]
            for left,right in zip(actual,expected):
                torch.testing.assert_close(left,right,rtol=0.01,atol=0.015625)
                error=float(torch.linalg.vector_norm(left.float()-right.float())/
                            torch.linalg.vector_norm(right.float()).clamp_min(1e-12))
                assert error<0.001
                errors.append(error)
            timings={}
            for name,function in (('separate',lambda:tuple(linear(input,m.weight,m.bias) for m in projections)),
                                  ('packed',lambda:packed(input))):
                for _ in range(2):function()
                samples=[]
                for _ in range(7):
                    torch.cuda.synchronize()
                    begin=time.perf_counter();function();torch.cuda.synchronize()
                    samples.append((time.perf_counter()-begin)*1000)
                timings[name]=statistics.median(samples)
            record=dict(shape=shape,strided=strided,bias=bias,relative_l2_errors=errors,milliseconds=timings)
            checks.append(record)
            print(json.dumps(record),flush=True)
    report=dict(passed=True,checks=checks,overlaps_reference_allocation=True,performance_claim=False,
                installed_in_inference=False)
    (ROOT/'artifacts/decoder-qkv-check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
