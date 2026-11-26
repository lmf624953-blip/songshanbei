#!/usr/bin/env python3
"""Validate table-reading gated residuals against the unfused BF16 operations."""
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.gated_residual import gated_residual

torch.manual_seed(97)
checks=[]
with torch.inference_mode():
    for rows,width,component,dtype in ((67,128,2,torch.bfloat16),(67,128,5,torch.float16),
                                      (129,5376,2,torch.float16),(40653,5376,5,torch.bfloat16)):
        input,update=(torch.randn(rows,width,device='cuda',dtype=dtype) for _ in range(2))
        table=torch.randn(6,6*width,device='cuda',dtype=dtype)
        indices=torch.randint(0,6,(rows,),device='cuda')
        actual=gated_residual(input,update,table,indices,component)
        selected=table.index_select(0,indices)[:,component*width:(component+1)*width]
        expected=input+selected*update
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        samples=[]
        for _ in range(7):
            torch.cuda.synchronize()
            started=time.perf_counter()
            gated_residual(input,update,table,indices,component)
            torch.cuda.synchronize()
            samples.append((time.perf_counter()-started)*1000)
        record=dict(rows=rows,width=width,component=component,dtype=str(dtype),
                    max_abs_error=0.,median_ms=statistics.median(samples),samples_ms=samples)
        checks.append(record)
        print(json.dumps(record),flush=True)
(ROOT/'artifacts/gated-residual-check.json').write_text(json.dumps(
    dict(passed=True,checks=checks,connected_to_native_inference=False),indent=2)+'\n')
