#!/usr/bin/env python3
"""Compare the candidate NineToothed cache with the pinned Torch expression."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from songshan_h3.rotary_cache import rotary_cache


def reference(positions, dimension, theta, dtype):
    inv = 1.0 / (theta ** (torch.arange(0, 2*dimension, 2, dtype=torch.float32,
                                      device=positions.device) / (2*dimension)))
    frequencies = (positions.float().unsqueeze(-1) * inv.view(1,1,-1)).flatten(1)
    return torch.cat((frequencies.cos(), frequencies.sin()), dim=-1).to(dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/rotary-cache-check.json')
    args = parser.parse_args()
    torch.manual_seed(73)
    checks = []
    with torch.inference_mode():
        for length, dimension, theta, integer in ((1,16,10000.,False),
                (33,16,10000.,False), (40653,16,10000.,False),
                (127,8,10000.,True), (65,32,1000.,False)):
            # Negative, fractional, large positions and strided views are deliberate.
            storage = torch.randn((length,6),device='cuda') * 256
            if integer:
                storage = storage.to(torch.int64)
            positions = storage[:,::2]
            for dtype in (torch.float32, torch.bfloat16, torch.float16):
                actual = rotary_cache(positions,dimension,theta,dtype)
                expected = reference(positions,dimension,theta,dtype)
                error = float((actual.float()-expected.float()).abs().max())
                tolerance = {torch.float32:3e-4,torch.bfloat16:0.008,torch.float16:0.0015}[dtype]
                torch.testing.assert_close(actual,expected,rtol=0,atol=tolerance)
                assert bool(torch.isfinite(actual).all())
                checks.append(dict(length=length,dimension=dimension,theta=theta,
                                   integer_positions=integer,dtype=str(dtype),max_abs_error=error))
    report=dict(passed=True,checks=checks,installed_in_inference=False,
                oracle='Pinned InfiniLM minimax_h3_rotary_cache Torch expression')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
