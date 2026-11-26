#!/usr/bin/env python3
"""Check fused table-reading RMS/AdaLN against the exact native Core sequence."""
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import infinicore as ic
from infinicore.nn import functional as core_f
from songshan_h3.adaln_kernel import rms_adaln


def wrap(tensor):
    dtype={torch.bfloat16:ic.bfloat16,torch.float16:ic.float16,torch.int64:ic.int64}[tensor.dtype]
    return ic.strided_from_blob(tensor.data_ptr(),list(tensor.shape),list(tensor.stride()),
                                dtype=dtype,device=ic.device('cuda',0))


def run_case(rows,width,component,dtype):
    input=torch.randn(rows,width,device='cuda',dtype=dtype)
    weight=torch.randn(width,device='cuda',dtype=dtype)
    palette=torch.randn(6,6*width,device='cuda',dtype=dtype)
    indices=torch.randint(0,6,(rows,),device='cuda')
    input_core,weight_core,palette_core,indices_core=map(wrap,(input,weight,palette,indices))
    def native():
        selected=core_f.embedding(indices_core,palette_core)
        shift=selected.narrow(1,component*width,width)
        scale=selected.narrow(1,(component+1)*width,width)
        normalized=core_f.rms_norm(input_core,[width],weight_core,1e-5)
        return ic.add(ic.add(normalized,ic.mul(normalized,scale)),shift)
    def fused():
        return rms_adaln(input,weight,palette,indices,1e-5,component)
    torch.cuda.synchronize()
    reference_core=native()
    torch.cuda.synchronize()
    expected=torch.empty_like(input)
    wrap(expected).copy_(reference_core)
    torch.cuda.synchronize()
    actual=fused()
    torch.testing.assert_close(actual,expected,rtol=0.03,atol=0.032)
    error=float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
    assert error < 0.005 and bool(torch.isfinite(actual).all())
    timings={}
    for name,function in (('native_materialized',native),('ninetoothed_fused',fused)):
        function()
        torch.cuda.synchronize()
        samples=[]
        for _ in range(7):
            torch.cuda.synchronize()
            started=time.perf_counter()
            result=function()
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-started)*1000)
            del result
        timings[name]=dict(median_ms=statistics.median(samples),samples_ms=samples)
    return dict(rows=rows,width=width,component=component,dtype=str(dtype),
                relative_l2_error=error,max_abs_error=float((actual.float()-expected.float()).abs().max()),
                materialized_modulation_bytes=rows*6*width*2,timing=timings,
                timing_method='Host dispatch and synchronized device completion; excludes final Core-to-Torch oracle copy')


torch.manual_seed(93)
ic.set_device(ic.device('cuda',0))
checks=[]
with torch.inference_mode():
    for arguments in ((67,128,0,torch.bfloat16),(67,128,3,torch.bfloat16),
                      (33,5376,0,torch.float16),(40653,5376,3,torch.bfloat16)):
        record=run_case(*arguments)
        checks.append(record)
        print(json.dumps(record),flush=True)
report=dict(passed=True,checks=checks,connected_to_native_inference=False,
            scope='Exploratory single-card synthetic operator checks alongside local reference generation')
(ROOT/'artifacts/adaln-kernel-check.json').write_text(json.dumps(report,indent=2)+'\n')
