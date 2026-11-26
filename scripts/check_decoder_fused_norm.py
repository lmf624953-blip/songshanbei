#!/usr/bin/env python3
"""Check exact fusion against the validated RMS plus activation casts."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.decoder_fused_norm import rms_to
from songshan_h3.vae_kernels import norm_fp32
from songshan_h3.tensor_copy import cast


def main():
    torch.manual_seed(181)
    checks=[]
    with torch.inference_mode():
        for shape,source_dtype,affine in (((1,1797,2048),torch.float32,True),
                ((1,1797,32,64),torch.bfloat16,False),((2,37,64),torch.bfloat16,True)):
            input=torch.randn(shape,device='cuda',dtype=source_dtype)
            weight=torch.randn(shape[-1],device='cuda') if affine else None
            def original():
                return cast(norm_fp32(cast(input,torch.float32),weight,epsilon=1e-5),torch.bfloat16)
            def fused():
                return rms_to(input,weight,1e-5,torch.bfloat16)
            torch.testing.assert_close(fused(),original(),rtol=0,atol=0)
            times={}
            for label,function in (('separate',original),('fused',fused)):
                for _ in range(2):function()
                samples=[]
                for _ in range(7):
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record();function();end.record();end.synchronize()
                    samples.append(start.elapsed_time(end))
                times[label]=statistics.median(samples)
            record=dict(shape=shape,source_dtype=str(source_dtype),affine=affine,max_abs_error=0.,milliseconds=times)
            checks.append(record)
            print(json.dumps(record),flush=True)
    report=dict(passed=True,checks=checks,installed_in_inference=False,
        scope='Synthetic per-operator fusion on observed decoder shapes, concurrent with independent reference job')
    (ROOT/'artifacts/decoder-fused-norm-check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
