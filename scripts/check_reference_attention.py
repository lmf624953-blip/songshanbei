#!/usr/bin/env python3
"""Check the independent PyTorch attention backend used by reference runs."""
import json
from pathlib import Path
import traceback

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ROOT = Path(__file__).resolve().parents[1]
report = dict(torch_flash_compiled=torch.backends.cuda.is_flash_attention_available(),
              checks=[], reference_generation_passed=False)
torch.manual_seed(42)
for dimension in (64, 72, 128):
    entry = dict(head_dimension=dimension, supported=False)
    try:
        tensors = [torch.randn(1, 2, 1024, dimension, device='cuda', dtype=torch.bfloat16)
                   for _ in range(3)]
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            actual = torch.nn.functional.scaled_dot_product_attention(*tensors)
        with sdpa_kernel(SDPBackend.MATH):
            expected = torch.nn.functional.scaled_dot_product_attention(*tensors)
        torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.03)
        if dimension == 128:
            large = [torch.randn(1, 2, 40653, dimension, device='cuda', dtype=torch.bfloat16)
                     for _ in range(3)]
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                output = torch.nn.functional.scaled_dot_product_attention(*large)
            torch.cuda.synchronize()
            assert bool(torch.isfinite(output).all())
            entry['long_sequence_finite'] = True
        entry['supported'] = True
    except Exception:
        entry['error'] = traceback.format_exc()
    report['checks'].append(entry)
report['all_supported'] = all(entry['supported'] for entry in report['checks'])
(ROOT / 'artifacts/reference-attention-backend.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2), flush=True)
