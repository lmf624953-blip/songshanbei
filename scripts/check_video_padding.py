#!/usr/bin/env python3
"""Validate the VAE reflection/causal padding against unchanged Torch padding."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from songshan_h3.video_padding import pad_video

torch.manual_seed(91)
checks=[]
with torch.inference_mode():
    for shape,spatial,temporal,strided in (((1,3,1,7,11),1,2,False),
            ((2,8,5,9,13),2,0,True),((1,24,5,48,84),0,0,False),
            ((2,3,1,7,11),(0,1,0,1),2,True),((1,8,3,9,13),(1,2,2,0),0,False)):
        for dtype in (torch.bfloat16,torch.float16,torch.float32):
            storage=torch.randn(*shape[:-1],shape[-1]*(2 if strided else 1),device='cuda',dtype=dtype)
            input=storage[...,::2] if strided else storage
            actual=pad_video(input,spatial,temporal)
            spatial_padding=(spatial,)*4 if isinstance(spatial,int) else spatial
            expected=F.pad(F.pad(input,(*spatial_padding,0,0),mode='reflect'),
                           (0,0,0,0,temporal,0))
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)
            checks.append(dict(shape=shape,dtype=str(dtype),spatial=spatial,temporal=temporal,strided=strided))
report=dict(passed=True,checks=checks,installed_in_inference=False)
(ROOT/'artifacts/video-padding-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
