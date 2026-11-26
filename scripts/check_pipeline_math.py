#!/usr/bin/env python3
"""Check activation casts, pixel/latent affine operations and exact anchor noise."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from diffusers import MiniMaxH3Scheduler
from songshan_h3.pipeline_math import channel_affine,scale_noise
from songshan_h3.tensor_copy import cast


def main():
    torch.manual_seed(173)
    checks=[]
    with torch.inference_mode():
        for shape in ((2,3,5,7,11),(2,32,137)):
            for operation in (0,1,2,3):
                input=(torch.randint(0,256,shape,device='cuda',dtype=torch.uint8) if operation==0
                       else torch.randn(shape,device='cuda',dtype=torch.bfloat16 if operation==3 else torch.float32))
                mean=torch.randn(shape[1],device='cuda')
                std=torch.rand(shape[1],device='cuda')+0.5
                view=(1,shape[1],*((1,)*(len(shape)-2)))
                if operation==0:
                    expected=(input.float()/255.-mean.view(view))/std.view(view)
                elif operation==1:
                    expected=(input-mean.view(view))/std.view(view)
                else:
                    expected=input.float()*std.view(view)+mean.view(view)
                    if operation==3:
                        expected=expected.clamp(0,1)
                actual=channel_affine(input,mean,std,operation)
                torch.testing.assert_close(actual,expected,rtol=2e-6,atol=1e-6)
                checks.append(dict(operation='affine',mode=operation,shape=shape,
                                    max_abs_error=float((actual-expected).abs().max())))
        for source_dtype,target_dtype in ((torch.float32,torch.bfloat16),(torch.float32,torch.float16),
                                          (torch.bfloat16,torch.float32),(torch.float16,torch.float32)):
            source=torch.randn(2,3,5,7,22,device='cuda',dtype=source_dtype)[...,::2]
            actual=cast(source,target_dtype)
            torch.testing.assert_close(actual,source.to(target_dtype),rtol=0,atol=0)
            checks.append(dict(operation='cast',source=str(source_dtype),target=str(target_dtype),
                               strided=True,max_abs_error=0.))
        scheduler=MiniMaxH3Scheduler()
        for value in (0.,0.5,0.999,1.):
            source=torch.randn(1,24,1,7,11,device='cuda')
            noise=torch.randn_like(source)
            timestep=torch.tensor(value)
            expected=scheduler.scale_noise(source,timestep,noise)
            actual=scale_noise(source,timestep,noise)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            checks.append(dict(operation='anchor_noise',timestep=value,max_abs_error=0.))
    report=dict(passed=True,checks=checks,full_generation_verified=False)
    (ROOT/'artifacts/pipeline-math-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
