#!/usr/bin/env python3
"""Exercise actual FL2VA visual conditioning and both output decoder blocks."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import ninetoothed
from songshan_h3.diffusers_attention import install_video_attention
from songshan_h3.full_vae_math import FullVaeMath
from songshan_h3.operator_trace import OperatorTrace


class Block:
    def get_block_state(self,state):
        return state

    def set_block_state(self,state,value):
        assert state is value


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/full-vae-math-check.json')
    parser.add_argument('--optimized-decoder',action='store_true')
    parser.add_argument('--resize-vision',action='store_true')
    parser.add_argument('--stream-video',action='store_true')
    parser.add_argument('--operations',nargs='+',choices=('visual_condition','video_decode','audio_decode','vision_condition'),
                        default=('visual_condition','video_decode','audio_decode','vision_condition'))
    args=parser.parse_args()
    files=('songshan_h3/full_vae_math.py','songshan_h3/pipeline_math.py','songshan_h3/tensor_copy.py',
           'songshan_h3/video_vae_math.py','songshan_h3/video_decoder_math.py','songshan_h3/posterior_sampling.py',
           'songshan_h3/audio_decoder_math.py','songshan_h3/audio_kernels.py',
           'songshan_h3/vision_processor_math.py','songshan_h3/decoder_qkv.py','songshan_h3/decoder_norm_rope.py',
           'songshan_h3/decoder_swiglu_linear.py','songshan_h3/vision_resize_math.py',
           'songshan_h3/streaming_video_decode.py')
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report=dict(passed=False,checks=[],source_sha256=hashes,full_generation_verified=False,
                scope='Real weights; actual visual encode helper and video/audio decoder blocks at small geometry',
                performance_claim=False,random_inputs='Unmodified reference generators, seeds and draw order',
                optimized_decoder=args.optimized_decoder,operations=args.operations,
                ninetoothed_source=ninetoothed.__file__)
    try:
        from diffusers import AutoencoderKLMiniMaxH3,AutoencoderKLMiniMaxH3Audio,MiniMaxH3Scheduler
        from diffusers.video_processor import VideoProcessor
        from diffusers.modular_pipelines.minimax_h3 import encoders,decoders
        from transformers import AutoImageProcessor
        from PIL import Image
        torch.manual_seed(179)
        install_video_attention()
        vae=AutoencoderKLMiniMaxH3.from_pretrained(args.model_path/'vae',torch_dtype=torch.bfloat16,
                                                 local_files_only=True).to('cuda').eval()
        audio=AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model_path/'audio_vae',torch_dtype=torch.bfloat16,
                                                        local_files_only=True).to('cuda').eval()
        components=SimpleNamespace(vae=vae,audio_vae=audio,scheduler=MiniMaxH3Scheduler(),
            video_processor=VideoProcessor(vae_scale_factor=16,do_normalize=False),_execution_device=torch.device('cuda'),
            pixel_mean=(0.485,0.456,0.406),pixel_std=(0.229,0.224,0.225),audio_sampling_rate=32000)
        components.processor=SimpleNamespace(image_processor=AutoImageProcessor.from_pretrained(
            args.model_path/'processor',local_files_only=True))
        first_frame=Image.open(ROOT/'samples/minimax_h3_public/first_frame.png').convert('RGB')
        pixels=torch.randint(0,256,(1,3,1,64,96),device='cuda',dtype=torch.uint8)
        video_latents=torch.randn(1,24,7,4,6,device='cuda')
        audio_latents=torch.randn(2,32,2,device='cuda')
        def encode():
            return encoders.encode_vae_condition(vae,pixels,components.pixel_mean,components.pixel_std,42)
        def video_decode():
            state=SimpleNamespace(latents=video_latents,output_type='pt')
            decoders.MiniMaxH3VideoDecodeStep.__call__(Block(),components,state)
            return state.videos
        def audio_decode():
            state=SimpleNamespace(audio_latents=audio_latents)
            decoders.MiniMaxH3AudioDecodeStep.__call__(Block(),components,state)
            return state.audio
        def vision_condition():
            return components.processor.image_processor(images=[first_frame],return_tensors='pt')['pixel_values']
        with torch.inference_mode():
            for name,function,limit in (('visual_condition',encode,0.002),('video_decode',video_decode,0.01),
                                        ('audio_decode',audio_decode,0.002),('vision_condition',vision_condition,1e-6)):
                if name not in args.operations:
                    continue
                expected=function()
                original_helper=encoders.encode_vae_condition
                original_video_call=decoders.MiniMaxH3VideoDecodeStep.__call__
                original_audio_call=decoders.MiniMaxH3AudioDecodeStep.__call__
                trace=OperatorTrace()
                started=time.perf_counter()
                with FullVaeMath(components,optimized_decoder=args.optimized_decoder,
                                 resize_vision=args.resize_vision,stream_video=args.stream_video) as adapter,trace:
                    actual=function()
                torch.cuda.synchronize()
                comparable=actual.to(expected.device)
                delta=comparable.float()-expected.float()
                error=float(torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                record=dict(operation=name,output_shape=list(actual.shape),relative_l2_error=error,
                    max_abs_error=float(delta.abs().max()),candidate_including_jit_seconds=time.perf_counter()-started,
                    adapters=adapter.report(),candidate_operator_calls=trace.report()['operator_calls'])
                if args.stream_video and name=='video_decode':
                    with FullVaeMath(components,optimized_decoder=args.optimized_decoder):
                        same_math_original_storage=function().cpu()
                    assert torch.equal(actual.cpu(),same_math_original_storage)
                    record['streaming_matches_same_math_original_storage']=True
                    assert adapter.report()['pipeline']['video_decode_streaming']==1
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
                assert encoders.encode_vae_condition is original_helper
                assert decoders.MiniMaxH3VideoDecodeStep.__call__ is original_video_call
                assert decoders.MiniMaxH3AudioDecodeStep.__call__ is original_audio_call
                assert error<limit and bool(torch.isfinite(actual).all())
                if name=='vision_condition':
                    assert adapter.report()['vision_processor']['vision_pixel_affine']>0
                    assert torch.equal(actual,expected)
                torch.testing.assert_close(comparable,expected,rtol=0.06,atol=0.02)
                prohibited=('aten.linear.','aten.addmm.','aten.matmul.','aten.mm.','aten.rms_norm.',
                    'aten.layer_norm.','aten.group_norm.','aten.mean.','aten.pow.','aten.rsqrt.',
                    'aten.cos.','aten.sin.','aten.silu.','aten.add.','aten.mul.','aten.div.',
                    'aten.arange.','aten.conv','aten.pad.','aten.exp.','aten.clamp.','aten._weight_norm')
                assert not any(op.startswith(prohibited) for op in record['candidate_operator_calls']),record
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
