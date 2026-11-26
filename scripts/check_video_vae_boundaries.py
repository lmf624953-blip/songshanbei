#!/usr/bin/env python3
"""Check overlap blending and posterior fields against pristine Diffusers."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from songshan_h3.video_vae_math import blend,posterior


def main():
    torch.manual_seed(163)
    checks=[]
    with torch.inference_mode():
        for dtype in (torch.bfloat16,torch.float32):
            for dimension,a_length,b_length,extent in ((2,7,11,3),(3,9,13,4),(4,11,7,7),(4,11,13,3)):
                shape=[2,3,5,7,11]
                shape[dimension]=a_length
                a=torch.randn(shape,device='cuda',dtype=dtype)
                shape[dimension]=b_length
                b=torch.randn(shape,device='cuda',dtype=dtype)
                expected=AutoencoderKLMiniMaxH3._blend(None,a,b,extent,dimension)
                actual=blend(a,b,extent,dimension)
                torch.testing.assert_close(actual,expected,rtol=0 if dtype==torch.bfloat16 else 1e-6,
                                           atol=0 if dtype==torch.bfloat16 else 5e-7)
                checks.append(dict(operation='blend',dtype=str(dtype),dimension=dimension,
                    a_length=a_length,b_length=b_length,extent=extent,max_abs_error=float((actual.float()-expected.float()).abs().max())))
        parameters=torch.randn(2,48,3,5,7,device='cuda')*20
        expected=DiagonalGaussianDistribution(parameters)
        actual=posterior(parameters)
        for field in ('mean','logvar','std','var'):
            torch.testing.assert_close(getattr(actual,field),getattr(expected,field),rtol=2e-6,atol=1e-6)
        torch.testing.assert_close(actual.mode(),expected.mode(),rtol=0,atol=0)
        sampled=actual.sample(generator=torch.Generator().manual_seed(42))
        wanted=expected.sample(generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(sampled,wanted,rtol=3e-6,atol=3e-6)
        checks.append(dict(operation='posterior',mode_exact=True,all_distribution_fields_checked=True,
                           sampled_relative_l2_error=float(torch.linalg.vector_norm(sampled-wanted)/torch.linalg.vector_norm(wanted))))
    report=dict(passed=True,checks=checks,full_generation_verified=False)
    (ROOT/'artifacts/video-vae-boundary-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
