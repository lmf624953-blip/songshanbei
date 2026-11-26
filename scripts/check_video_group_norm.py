#!/usr/bin/env python3
"""Check independent frame statistics, affine weights and long reduction tails."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoGroupNorm
from songshan_h3.video_group_norm import frame_group_norm


def main():
    torch.manual_seed(113)
    checks=[]
    with torch.inference_mode():
        for shape,groups,strided,offset,scale in (
                ((2,8,3,7,11),4,False,0.,1.),((1,128,1,64,96),32,True,0.,1.),
                ((1,1024,3,4,6),32,False,0.,1.),((1,32,5,7,11),1,True,100.,0.1),
                ((1,32,1,3,5),32,False,3.,0.)):
            source=torch.randn(*shape[:-1],shape[-1]*(2 if strided else 1),device='cuda')*scale+offset
            input=source[...,::2] if strided else source
            # Unequal frame statistics catch accidental normalization over time.
            input+=torch.arange(shape[2],device='cuda')[None,None,:,None,None]*2
            module=MiniMaxH3VideoGroupNorm(groups,shape[1],eps=1e-6).to('cuda')
            module.weight.copy_(torch.randn_like(module.weight))
            module.bias.copy_(torch.randn_like(module.bias))
            expected=module(input)
            actual=frame_group_norm(input,module.weight,module.bias,groups,module.eps)
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=5e-4)
            error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-12))
            assert bool(torch.isfinite(actual).all())
            if scale==0:
                # The exact result on a constant group is its affine bias.
                # The vendor reference has a small cancellation residual.
                torch.testing.assert_close(actual,module.bias[None,:,None,None,None].expand_as(actual),rtol=0,atol=0)
            else:
                assert error<1e-4
            record=dict(shape=shape,groups=groups,strided=strided,offset=offset,scale=scale,
                        max_abs_error=float((actual-expected).abs().max()),relative_l2_error=error)
            checks.append(record)
            print(json.dumps(record),flush=True)
    report=dict(passed=True,checks=checks,installed_in_inference=False)
    (ROOT/'artifacts/video-group-norm-check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
