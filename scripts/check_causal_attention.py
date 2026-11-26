#!/usr/bin/env python3
"""Compare bounded, independently scheduled GQA heads to restored attention."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.attention_kernel import kernel
from songshan_h3.attention_variants import make_variant

torch.manual_seed(103)
checks=[]
with torch.inference_mode():
    for batch,nq,nk,heads,strided in ((1,65,65,5,False),(2,67,129,5,True),
                                     (1,1,71,2,False),(1,129,260,4,True)):
        for dtype in (torch.bfloat16,torch.float16):
            def allocate(length,count):
                value=torch.randn(batch,length,count,256 if strided else 128,device='cuda',dtype=dtype)
                return (value[...,::2] if strided else value).permute(0,2,1,3)
            q,k,v=allocate(nq,heads),allocate(nk,1),allocate(nk,1)
            expected,actual=torch.empty_like(q),torch.empty_like(q)
            kernel()(q,k,v,True,128**-0.5,expected)
            candidate=make_variant(128,bounded_causal=True,ungroup_single_kv=True,query_heads=heads,kpack=2)
            candidate(q,k,v,True,128**-0.5,actual)
            torch.testing.assert_close(actual,expected,rtol=0.02,atol=0.016)
            error=float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                        torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
            assert error<0.005 and bool(torch.isfinite(actual).all())
            checks.append(dict(batch=batch,nq=nq,nk=nk,query_heads=heads,kv_heads=1,
                               dtype=str(dtype),strided=strided,relative_l2_error=error,
                               max_abs_error=float((actual.float()-expected.float()).abs().max())))
report=dict(passed=True,checks=checks,installed_in_default_inference=False,
            scope='Exact causal bounds and single-KV-head broadcasting; no model workload reduction')
(ROOT/'artifacts/causal-attention-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
