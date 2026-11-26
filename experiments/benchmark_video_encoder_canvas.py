#!/usr/bin/env python3
"""Separate actual-canvas first compile from warm NineToothed encoder timing."""
import argparse
from contextlib import contextmanager,nullcontext
import json
from pathlib import Path
import sys
import time
import traceback
from types import MethodType

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,results=[],scope='Actual public-canvas video encoder component only',
                end_to_end_speedup_verified=False,full_generation_verified=False)
    try:
        import torch
        import numpy as np
        import ninetoothed
        from PIL import Image
        from diffusers import AutoencoderKLMiniMaxH3
        from songshan_h3.video_encoder_convolutions import VideoEncoderConvolutions
        from songshan_h3.video_vae_math import blend
        from songshan_h3.pipeline_math import channel_affine
        torch.set_num_threads(4)
        torch.manual_seed(691)
        vae=AutoencoderKLMiniMaxH3.from_pretrained(args.model_path/'vae',torch_dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda').eval()
        vae.enable_tiling()
        image=Image.open(ROOT/'samples/minimax_h3_public/first_frame.png').convert('RGB')
        image=image.resize((1344,768),Image.Resampling.LANCZOS)
        input=torch.from_numpy(np.array(image)).permute(2,0,1).unsqueeze(0).unsqueeze(2).to('cuda')
        pixels=channel_affine(input,(0.485,0.456,0.406),(0.229,0.224,0.225),0)
        reference=None
        @contextmanager
        def candidate():
            original=vae.__dict__.get('_blend')
            vae._blend=MethodType(lambda self,a,b,extent,dim:blend(a,b,extent,dim),vae)
            try:
                with VideoEncoderConvolutions(vae.encoder,vae.quant_conv,full_math=True,prune_causal_zeros=True):
                    yield
            finally:
                if original is None:
                    del vae._blend
                else:
                    vae._blend=original
        with torch.inference_mode():
            for index,policy in enumerate(('restored','ninetoothed','restored','ninetoothed','restored','ninetoothed')):
                torch.cuda.synchronize()
                started=time.perf_counter()
                with candidate() if policy=='ninetoothed' else nullcontext():
                    actual=vae._encode_clip(pixels)
                torch.cuda.synchronize()
                elapsed=time.perf_counter()-started
                if reference is None:
                    reference=actual.clone()
                delta=actual-reference
                error=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(reference).clamp_min(1e-12))
                assert error<2e-5,(policy,error)
                record=dict(policy=policy,warmup=index<2,wall_seconds=elapsed,
                            relative_l2_error=error,output_shape=list(actual.shape))
                report['results'].append(record)
                print(json.dumps(record),flush=True)
                args.output.write_text(json.dumps(report,indent=2)+'\n')
        report.update(completed=True,ninetoothed_source=ninetoothed.__file__)
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
