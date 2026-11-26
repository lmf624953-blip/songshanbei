#!/usr/bin/env python3
"""Validate VAE projections and norm semantics against the released Torch stack."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from songshan_h3.vae_kernels import linear,norm_fp32


def main():
    torch.manual_seed(137)
    checks=[]
    with torch.inference_mode():
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            for rows,inputs,outputs,bias,strided in ((37,64,192,True,False),
                    (67,2048,2048,True,True),(17,2048,3072,False,False)):
                storage=torch.randn(2,rows,inputs*(2 if strided else 1),device='cuda',dtype=dtype)
                input=storage[...,::2] if strided else storage
                weight=torch.randn(outputs,inputs,device='cuda',dtype=dtype)*0.02
                b=torch.randn(outputs,device='cuda',dtype=dtype) if bias else None
                expected=F.linear(input,weight,b)
                actual=linear(input,weight,b)
                torch.testing.assert_close(actual,expected,rtol=3e-3 if dtype!=torch.float32 else 1e-4,
                                           atol=0.025 if dtype==torch.bfloat16 else 0.002 if dtype==torch.float16 else 1e-4)
                error=float(torch.linalg.vector_norm(actual.float()-expected.float())/torch.linalg.vector_norm(expected.float()))
                assert error<(0.004 if dtype==torch.bfloat16 else 5e-4 if dtype==torch.float16 else 3e-5)
                record=dict(operation='linear',shape=list(input.shape),outputs=outputs,dtype=str(dtype),
                    bias=bias,strided=strided,relative_l2_error=error,max_abs_error=float((actual.float()-expected.float()).abs().max()))
                checks.append(record)
                print(json.dumps(record),flush=True)
        for width,weight_dtype,strided in ((64,torch.float32,True),(2048,torch.float32,False),
                                          (64,torch.bfloat16,False)):
            storage=torch.randn(2,67,4,width*(2 if strided else 1),device='cuda')
            input=storage[...,::2] if strided else storage
            weight=torch.randn(width,device='cuda',dtype=weight_dtype)
            bias=torch.randn_like(weight)
            for layer_norm in (False,True):
                if layer_norm and weight_dtype!=torch.float32:
                    continue
                expected=(F.layer_norm(input,(width,),weight,bias,1e-5) if layer_norm
                          else F.rms_norm(input,(width,),weight,1e-5))
                actual=norm_fp32(input,weight,bias if layer_norm else None,1e-5,layer_norm=layer_norm)
                torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-6)
                record=dict(operation='layer_norm' if layer_norm else 'rms_norm',width=width,
                            weight_dtype=str(weight_dtype),strided=strided,
                            max_abs_error=float((actual-expected).abs().max()))
                checks.append(record)
                print(json.dumps(record),flush=True)
        input=torch.randn(2,67,4,64,device='cuda')
        actual=norm_fp32(input,None,epsilon=1e-5)
        expected=F.rms_norm(input,(64,),None,1e-5)
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=3e-6)
        checks.append(dict(operation='rms_norm_no_affine',max_abs_error=float((actual-expected).abs().max())))
    (ROOT/'artifacts/vae-kernels-check.json').write_text(json.dumps(
        dict(passed=True,checks=checks,installed_in_inference=False),indent=2)+'\n')


if __name__=='__main__':
    main()
