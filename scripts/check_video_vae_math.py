#!/usr/bin/env python3
"""Check real video VAE encode/decode, overlapping tiles and temporal chunks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.diffusers_attention import install_video_attention
from songshan_h3.operator_trace import OperatorTrace
from songshan_h3.video_vae_math import VideoVAEMath


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/video-vae-math-check.json')
    args=parser.parse_args()
    files=('songshan_h3/video_vae_math.py','songshan_h3/video_decoder_math.py',
           'songshan_h3/video_decoder_kernels.py','songshan_h3/vae_kernels.py')
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report=dict(passed=False,checks=[],source_sha256=hashes,full_generation_verified=False,
                scope='Real VAE weights; small encode/decode with spatial and temporal overlaps',
                performance_claim=False)
    try:
        from diffusers import AutoencoderKLMiniMaxH3
        torch.manual_seed(167)
        install_video_attention()
        vae=AutoencoderKLMiniMaxH3.from_pretrained(args.model_path/'vae',torch_dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda').eval()
        # Small component geometry intentionally exercises both kinds of overlap.
        vae.enable_tiling(tile_sample_min_height=64,tile_sample_min_width=64,
                          tile_sample_min_overlap_height=16,tile_sample_min_overlap_width=16)
        with torch.inference_mode():
            for operation,input in (('encode',torch.randn(1,3,1,64,96,device='cuda')),
                                    ('decode',torch.randn(1,24,12,4,6,device='cuda',dtype=vae.post_quant_conv.weight.dtype))):
                def compute():
                    return vae.encode(input).latent_dist.mode() if operation=='encode' else vae.decode(input).sample
                expected=compute()
                methods={name:{key:module.__dict__.get(key) for key in ('forward','encode','_blend')}
                         for name,module in vae.named_modules()}
                trace=OperatorTrace()
                started=time.perf_counter()
                with VideoVAEMath(vae) as adapter,trace:
                    actual=compute()
                torch.cuda.synchronize()
                error=float(torch.linalg.vector_norm(actual.float()-expected.float())/
                            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                record=dict(operation=operation,shape=list(input.shape),output_shape=list(actual.shape),
                    relative_l2_error=error,max_abs_error=float((actual.float()-expected.float()).abs().max()),
                    candidate_including_jit_seconds=time.perf_counter()-started,
                    adapter_calls=dict(adapter.calls),encoder_calls=dict(adapter.encoder.calls),
                    decoder_calls=dict(adapter.decoder.calls),candidate_operator_calls=trace.report()['operator_calls'])
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
                assert all(module.__dict__.get(key) is methods[name][key]
                           for name,module in vae.named_modules() for key in ('forward','encode','_blend'))
                assert error<(2e-5 if operation=='encode' else 0.01)
                assert bool(torch.isfinite(actual).all())
                torch.testing.assert_close(actual,expected,rtol=0.06,atol=0.06 if operation=='decode' else 0.0003)
                prohibited=('aten.linear.','aten.addmm.','aten.matmul.','aten.mm.','aten.rms_norm.',
                    'aten.layer_norm.','aten.group_norm.','aten.mean.','aten.pow.','aten.rsqrt.',
                    'aten.cos.','aten.sin.','aten.silu.','aten.add.','aten.mul.','aten.div.',
                    'aten.arange.','aten.conv','aten.pad.','aten.exp.','aten.clamp.')
                assert not any(name.startswith(prohibited) for name in record['candidate_operator_calls']),record
        assert hashes=={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
        report['passed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
