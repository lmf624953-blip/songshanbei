#!/usr/bin/env python3
"""Check elimination of structural zero-frame products, including strided filters."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoCausalConv3d
from songshan_h3.video_encoder_convolutions import VideoEncoderConvolutions


def main():
    torch.manual_seed(127)
    checks=[]
    with torch.inference_mode():
        for channels,outputs,kernel,stride,frames in (
                (3,128,3,(1,1,1),1),(128,256,3,(2,2,2),1),
                (8,16,5,(1,1,1),1),(8,16,3,(2,1,1),3)):
            module=MiniMaxH3VideoCausalConv3d(channels,outputs,kernel,stride=stride,
                spatial_padding=kernel//2,temporal_padding=kernel-1).to('cuda')
            input=torch.randn(2,channels,frames,9,13,device='cuda')
            expected=module(input)
            with VideoEncoderConvolutions(module,prune_causal_zeros=True) as adapter:
                actual=module(input)
            torch.testing.assert_close(actual,expected,rtol=2e-4,atol=3e-5)
            assert adapter.calls.get('pruned_causal_zero_taps',0)==int(frames==1)
            record=dict(shape=list(input.shape),filter_shape=list(module.weight.shape),stride=stride,
                pruned=frames==1,max_abs_error=float((actual-expected).abs().max()),
                relative_l2_error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected)))
            checks.append(record)
            print(json.dumps(record),flush=True)
    (ROOT/'artifacts/causal-zero-pruning-check.json').write_text(json.dumps(
        dict(passed=True,checks=checks,installed_in_inference=False,generated_work_reduced=False,
             scope='Only products with known zero causal padding are omitted; all finite model filter values retained'),
        indent=2)+'\n')


if __name__=='__main__':
    main()
