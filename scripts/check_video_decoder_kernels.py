#!/usr/bin/env python3
"""Validate decoder coordinates, rotary rounding, SwiGLU and FP32 residuals."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoRotaryPosEmbed
from songshan_h3.video_decoder_kernels import rotary_cache,apply_rotary,scaled_residual,swiglu,zeros_like


def main():
    torch.manual_seed(139)
    checks=[]
    with torch.inference_mode():
        for batch,frames,height,width,registers in ((1,1,3,5,4),(2,3,7,11,4),(1,8,16,16,4)):
            grids=[2.0*(torch.arange(0.5,size,device='cuda')/size)-1.0 for size in (frames,height,width)]
            positions=torch.stack(torch.meshgrid(*grids,indexing='ij'),dim=-1).flatten(0,2)[None].expand(batch,-1,-1)
            positions=torch.cat((positions,torch.zeros(batch,registers+1,3,device='cuda')),dim=1)
            module=MiniMaxH3VideoRotaryPosEmbed(48,theta=100.).to('cuda')
            expected=torch.stack(module(positions))
            actual=rotary_cache(batch,frames,height,width,registers,48,100.,torch.device('cuda'))
            torch.testing.assert_close(actual,expected,rtol=2e-5,atol=2e-6)
            checks.append(dict(operation='rotary_cache',geometry=[batch,frames,height,width,registers],
                               max_abs_error=float((actual-expected).abs().max())))
            for dtype in (torch.bfloat16,torch.float16):
                length=actual.shape[2]
                query=torch.randn(batch,length,4,128,device='cuda',dtype=dtype)[...,::2]
                output=apply_rotary(query,expected)
                cos,sin=expected.to(dtype)
                direct,passed=query[...,:48],query[...,48:]
                first,second=direct.chunk(2,-1)
                wanted=torch.cat((direct*cos+torch.cat((-second,first),-1)*sin,passed),-1)
                torch.testing.assert_close(output,wanted,rtol=0,atol=0)
                checks.append(dict(operation='apply_rotary',dtype=str(dtype),strided=True,
                                   shape=list(query.shape),max_abs_error=0.))
        for dtype in (torch.bfloat16,torch.float16):
            update=torch.randn(2,67,2048,device='cuda',dtype=dtype)
            residual=torch.randn(2,67,2048,device='cuda')
            scale=torch.randn(2048,device='cuda')
            actual=scaled_residual(residual,update,scale)
            expected=residual+update*scale
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            pair=torch.randn(2,67,4096,device='cuda',dtype=dtype)
            up,gate=pair.chunk(2,-1)
            actual=swiglu(up,gate)
            expected=up*F.silu(gate)
            torch.testing.assert_close(actual,expected,rtol=0.002,atol=0.004 if dtype==torch.bfloat16 else 0.0005)
            zero=zeros_like(up)
            assert bool((zero==0).all())
            checks.append(dict(operation='residual_swiglu_zero',dtype=str(dtype),
                swiglu_max_abs_error=float((actual.float()-expected.float()).abs().max()),
                residual_exact=True,zero_exact=True))
    report=dict(passed=True,checks=checks,installed_in_inference=False)
    (ROOT/'artifacts/video-decoder-kernels-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
