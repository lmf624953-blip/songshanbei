#!/usr/bin/env python3
"""Profile hot host dispatch after JIT warmup; it does not measure video speed."""
import cProfile
from pathlib import Path
import pstats
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.adaln_kernel import rms_adaln

input=torch.randn(67,128,device='cuda',dtype=torch.bfloat16)
weight=torch.randn(128,device='cuda',dtype=input.dtype)
palette=torch.randn(6,768,device='cuda',dtype=input.dtype)
indices=torch.zeros(67,device='cuda',dtype=torch.int64)
for _ in range(3):
    rms_adaln(input,weight,palette,indices)
torch.cuda.synchronize()
profiler=cProfile.Profile()
profiler.enable()
for _ in range(100):
    rms_adaln(input,weight,palette,indices)
torch.cuda.synchronize()
profiler.disable()
profiler.dump_stats(str(ROOT/'artifacts/ninetoothed-host.prof'))
pstats.Stats(profiler).sort_stats('cumulative').print_stats(30)
