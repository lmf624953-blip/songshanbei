#!/usr/bin/env python3
"""Validate query splitting against full PyTorch MATH attention on a device."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from songshan_h3.reference_math import attention, ORIGINAL_SDPA

torch.manual_seed(42)
checks = []
with torch.inference_mode():
    for dtype in (torch.float32, torch.bfloat16):
        for case in ('dense', 'causal', 'additive_mask', 'broadcast_mask', 'gqa', 'batch_broadcast', 'value_dimension'):
            nq, nk, dim = 97, 113, 72
            hq, hk = (4, 2) if case == 'gqa' else (2, 2)
            bq, bk = (1, 2) if case == 'batch_broadcast' else (1, 1)
            vdim = 64 if case == 'value_dimension' else dim
            q = torch.randn(bq, hq, nq, dim * 2, device='cuda', dtype=dtype)[..., ::2]
            k = torch.randn(bk, hk, nk, dim, device='cuda', dtype=dtype)
            v = torch.randn(bk, hk, nk, vdim, device='cuda', dtype=dtype)
            mask = None
            if case == 'additive_mask':
                mask = torch.randn(nq, nk, device='cuda', dtype=dtype) * 0.1
                mask[:, -7:] = float('-inf')
            elif case == 'broadcast_mask':
                mask = torch.ones(1, 1, 1, nk, device='cuda', dtype=torch.bool)
                mask[..., -7:] = False
            kwargs = dict(attn_mask=mask, is_causal=case == 'causal',
                          enable_gqa=case == 'gqa', scale=0.17)
            with sdpa_kernel(SDPBackend.MATH):
                expected = ORIGINAL_SDPA(q, k, v, **kwargs)
            actual = attention(q, k, v, query_chunk=23, **kwargs)
            tolerance = 1e-5 if dtype == torch.float32 else 0.01
            torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)
            checks.append(dict(case=case, dtype=str(dtype),
                               max_abs_error=float((actual.float()-expected.float()).abs().max())))
report = dict(passed=True, checks=checks, attention_rows_dropped=False,
              full_generation_passed=False)
(ROOT / 'artifacts/reference-math-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
