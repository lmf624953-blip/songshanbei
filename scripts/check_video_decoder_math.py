#!/usr/bin/env python3
"""Compare the released 36-layer video decoder with a NineToothed candidate."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
import statistics
import cProfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import ninetoothed
from songshan_h3.diffusers_attention import install_video_attention
from songshan_h3.operator_trace import OperatorTrace
from songshan_h3.video_decoder_math import VideoDecoderMath


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/video-decoder-math-check.json')
    parser.add_argument('--optimized',action='store_true')
    parser.add_argument('--actual-shape',action='store_true',help='Also check observed 1797-token decoder geometry')
    parser.add_argument('--profile-directory',type=Path)
    parser.add_argument('--grouped-heads',action='store_true')
    args=parser.parse_args()
    files=('songshan_h3/video_decoder_math.py','songshan_h3/video_decoder_kernels.py','songshan_h3/vae_kernels.py',
           'songshan_h3/linear_variants.py','songshan_h3/decoder_fused_norm.py','songshan_h3/attention_variants.py',
           'songshan_h3/decoder_norm_rope.py','songshan_h3/decoder_qkv.py','songshan_h3/decoder_swiglu_linear.py',
           'songshan_h3/decoder_grouped_norm.py')
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report=dict(passed=False,checks=[],scope='Real mixed precision 36-layer video decoder; small component inputs',
                full_video_validated=False,performance_claim=False,source_sha256=hashes,optimized=args.optimized,
                ninetoothed_source=ninetoothed.__file__,grouped_heads=args.grouped_heads)
    try:
        from diffusers import AutoencoderKLMiniMaxH3
        torch.manual_seed(149)
        install_video_attention()
        started=time.perf_counter()
        vae=AutoencoderKLMiniMaxH3.from_pretrained(args.model_path/'vae',torch_dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda').eval()
        report['load_seconds']=time.perf_counter()-started
        report['parameter_dtypes']={name:str(value.dtype) for name,value in vae.decoder.named_parameters()
                                   if name in ('proj_in.weight','norm_out.weight','proj_out.weight',
                                               'transformer_blocks.0.norm1.weight','transformer_blocks.0.scale1')}
        print(json.dumps(dict(parameter_dtypes=report['parameter_dtypes'],load_seconds=report['load_seconds'])),flush=True)
        with torch.inference_mode():
            shapes=[(2,24,1,3,5),(1,24,3,4,6)]
            if args.actual_shape:
                shapes.append((1,24,7,16,16))
            for shape in shapes:
                input=torch.randn(shape,device='cuda',dtype=vae.decoder.proj_in.weight.dtype)
                original=OperatorTrace()
                with original:
                    expected=vae.decoder(input)
                original_methods={name:module.__dict__.get('forward') for name,module in vae.decoder.named_modules()}
                candidate=OperatorTrace()
                started=time.perf_counter()
                with VideoDecoderMath(vae.decoder,rope_theta=vae.config.decoder_rope_theta,
                                      optimized=args.optimized,grouped_heads=args.grouped_heads) as adapter,candidate:
                    actual=vae.decoder(input)
                torch.cuda.synchronize()
                error=float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                record=dict(shape=shape,output_shape=list(actual.shape),dtype=str(actual.dtype),
                    relative_l2_error=error,max_abs_error=float((actual.float()-expected.float()).abs().max()),
                    candidate_including_jit_seconds=time.perf_counter()-started,
                    candidate_operator_calls=candidate.report()['operator_calls'],adapter_calls=dict(adapter.calls))
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
                if args.optimized:
                    assert record['adapter_calls'].get('packed_qkv')==len(vae.decoder.transformer_blocks),record
                    key='grouped_head_norm_rotary' if args.grouped_heads else 'fused_norm_rotary'
                    assert record['adapter_calls'].get(key)==2*len(vae.decoder.transformer_blocks),record
                    assert record['adapter_calls'].get('fused_linear_swiglu')==len(vae.decoder.transformer_blocks),record
                assert all(module.__dict__.get('forward') is original_methods[name]
                           for name,module in vae.decoder.named_modules())
                assert error<0.01 and bool(torch.isfinite(actual).all())
                torch.testing.assert_close(actual,expected,rtol=0.06,atol=0.06)
                prohibited=('aten.linear.','aten.addmm.','aten.matmul.','aten.mm.','aten.rms_norm.',
                    'aten.layer_norm.','aten.mean.','aten.pow.','aten.rsqrt.','aten.cos.','aten.sin.',
                    'aten.silu.','aten.add.','aten.mul.','aten.div.','aten.arange.')
                assert not any(name.startswith(prohibited) for name in record['candidate_operator_calls']),record
                if shape==(1,24,7,16,16):
                    timings={}
                    def measure():
                        vae.decoder(input)
                        samples=[]
                        for _ in range(3):
                            torch.cuda.synchronize()
                            begin=time.perf_counter()
                            vae.decoder(input)
                            torch.cuda.synchronize()
                            samples.append(time.perf_counter()-begin)
                        return dict(median_seconds=statistics.median(samples),samples_seconds=samples)
                    timings['restored']=measure()
                    with VideoDecoderMath(vae.decoder,rope_theta=vae.config.decoder_rope_theta,
                                          optimized=args.optimized,grouped_heads=args.grouped_heads):
                        timings['candidate']=measure()
                    record['component_timings_overlapping_reference']=timings
                    print(json.dumps(dict(shape=shape,timings=timings)),flush=True)
                    if args.profile_directory is not None:
                        from songshan_h3.kernel_profile import FirstForwardProfile
                        with VideoDecoderMath(vae.decoder,rope_theta=vae.config.decoder_rope_theta,
                                              optimized=args.optimized,grouped_heads=args.grouped_heads):
                            tracer=FirstForwardProfile(vae.decoder,(0,),args.profile_directory)
                            host=cProfile.Profile()
                            try:
                                vae.decoder(input)
                                host.enable()
                                for _ in range(3):vae.decoder(input)
                                torch.cuda.synchronize()
                                host.disable()
                            finally:
                                tracer.close()
                            host.dump_stats(str(args.profile_directory/'host.prof'))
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
