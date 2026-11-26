#!/usr/bin/env python3
"""Validate implicit-GEMM convolution, including causal padding and striding."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from songshan_h3.conv3d_kernel import conv3d


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/conv3d-kernel-check.json')
    args=parser.parse_args()
    torch.manual_seed(89)
    checks=[]
    with torch.inference_mode():
        for dtype in (torch.bfloat16,torch.float16):
            for shape,filter_shape,stride,padding,dilation,bias,strided in (
                ((1,3,3,9,11),(8,3,1,1,1),(1,1,1),((0,0),(0,0),(0,0)),(1,1,1),True,False),
                ((2,8,5,11,13),(16,8,3,3,3),(1,2,2),((2,0),(1,1),(1,1)),(1,1,1),True,True),
                ((1,8,7,11,13),(8,8,3,3,3),(2,1,1),((1,1),(2,2),(2,2)),(1,2,2),False,False)):
                n,c,t,h,w=shape
                storage=torch.randn(n,c,t,h,w*(2 if strided else 1),device='cuda',dtype=dtype)
                input=storage[...,::2] if strided else storage
                weight=torch.randn(filter_shape,device='cuda',dtype=dtype)*0.1
                bias_tensor=torch.randn(filter_shape[0],device='cuda',dtype=dtype) if bias else None
                actual=conv3d(input,weight,bias_tensor,stride,padding,dilation)
                torch_padding=tuple(value for pair in reversed(padding) for value in pair)
                expected=F.conv3d(F.pad(input,torch_padding),weight,bias_tensor,stride=stride,dilation=dilation)
                torch.testing.assert_close(actual,expected,rtol=0.04,atol=0.035)
                error=float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                assert error<0.02 and bool(torch.isfinite(actual).all())
                checks.append(dict(shape=shape,filter_shape=filter_shape,dtype=str(dtype),
                                   stride=stride,padding=padding,dilation=dilation,bias=bias,strided=strided,
                                   relative_l2_error=error,max_abs_error=float((actual.float()-expected.float()).abs().max())))
    report=dict(passed=True,checks=checks,installed_in_inference=False,
                limitations=['groups=1 only','zero padding only; reflected spatial padding not implemented'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
