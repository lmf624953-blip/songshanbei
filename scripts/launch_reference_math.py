#!/usr/bin/env python3
"""Run the untouched legacy entry with independent PyTorch MATH attention."""
import faulthandler
from functools import partial
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
faulthandler.enable(all_threads=True)
if len(sys.argv) < 2 or '--legacy' not in sys.argv[2:]:
    raise SystemExit('This launcher is restricted to the legacy reference path')
import torch
from songshan_h3.reference_math import attention

chunk = int(os.environ.get('H3_REFERENCE_QUERY_CHUNK', '256'))
torch.nn.functional.scaled_dot_product_attention = partial(attention, query_chunk=chunk)
print(f'[reference] Independent PyTorch MATH SDPA; query_chunk={chunk}; all key/value rows retained', flush=True)
print('[reference] Local numerical reference; not an organizer-supplied performance baseline', flush=True)
entry = Path(sys.argv[1]).resolve()
sys.argv = [str(entry), *sys.argv[2:]]
runpy.run_path(str(entry), run_name='__main__')
