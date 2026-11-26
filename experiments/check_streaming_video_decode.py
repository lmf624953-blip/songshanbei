#!/usr/bin/env python3
"""Check temporal storage against upstream _decode and measure real VAE memory."""
import argparse
import ast
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(Path(__file__).resolve().parent))


def upstream_decode(torch):
    source=Path(os.environ['SONGSHAN_STORAGE'])/'sources/diffusers/src/diffusers/models/autoencoders/autoencoder_kl_minimax_h3.py'
    tree=ast.parse(source.read_text())
    cls=next(item for item in tree.body if isinstance(item,ast.ClassDef) and item.name=='AutoencoderKLMiniMaxH3')
    nodes=[item for item in cls.body if isinstance(item,ast.FunctionDef) and item.name in ('_decode','_blend')]
    assert len(nodes)==2
    module=ast.Module(body=nodes,type_ignores=[])
    namespace=dict(torch=torch)
    exec(compile(module,str(source),'exec'),namespace)
    return namespace,dict(path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--full-canvas',action='store_true')
    args=parser.parse_args()
    report=dict(passed=False,checks=[],registered_in_inference=False,full_generation_verified=False,
                source_sha256=hashlib.sha256((ROOT/'songshan_h3/streaming_video_decode.py').read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        import torch
        from streaming_video_decode import decode_to_cpu
        from songshan_h3.pipeline_math import channel_affine
        from songshan_h3.video_vae_math import VideoVAEMath,blend
        from songshan_h3.operator_trace import OperatorTrace
        torch.set_num_threads(4)
        torch.manual_seed(631)
        functions,report['upstream_reference']=upstream_decode(torch)
        class ToyVae:
            _decode=functions['_decode']
            _blend=functions['_blend']
            def __init__(self,drop):
                self.config=SimpleNamespace(token_drop=drop,clip_length=17)
                self.tokens_chunk_size=5
                self.temporal_compression_ratio=4
                self.token_overlap=2 if drop else 0
                self.frame_pre_padding=3 if drop else 0
                self.frame_overlap=5 if drop else 0
            def _decode_clip(self,z):
                result=z[:,:3].repeat_interleave(4,dim=2)
                # Nonlinear data dependence makes shifted/incorrect overlaps visible.
                return torch.sin(result.float()+z.float().mean()).to(z.dtype)
        with torch.inference_mode():
            for dtype in (torch.float32,torch.bfloat16):
                for drop in (0,3):
                    for tokens in (5,7,8,9,12,17,37,38):
                        vae=ToyVae(drop)
                        z=torch.randn(1,4,tokens,3,10,device='cuda',dtype=dtype)[...,::2]
                        expected=channel_affine(vae._decode(z),(0.1,0.2,0.3),(0.5,0.6,0.7),3).cpu()
                        actual=decode_to_cpu(vae,z,lambda pixels:channel_affine(pixels,(0.1,0.2,0.3),(0.5,0.6,0.7),3))
                        assert torch.equal(actual,expected),(dtype,drop,tokens)
                        report['checks'].append(dict(kind='temporal_geometry',dtype=str(dtype),token_drop=drop,
                                                     latent_tokens=tokens,frames=actual.shape[2],bit_exact=True))
            print(f'Upstream temporal geometry: {len(report["checks"])} exact checks',flush=True)
            from diffusers import AutoencoderKLMiniMaxH3
            from songshan_h3.diffusers_attention import install_video_attention
            install_video_attention()
            vae=AutoencoderKLMiniMaxH3.from_pretrained(args.model_path/'vae',torch_dtype=torch.bfloat16,
                                                       local_files_only=True).to('cuda').eval()
            if not args.full_canvas:
                vae.enable_tiling(tile_sample_min_height=64,tile_sample_min_width=64,
                                 tile_sample_min_overlap_height=16,tile_sample_min_overlap_width=16)
            else:
                vae.enable_tiling()
            latent_shape=(1,24,37,48,84) if args.full_canvas else (1,24,12,4,6)
            latent=torch.randn(latent_shape,device='cuda',dtype=vae.post_quant_conv.weight.dtype)
            transform=lambda pixels:channel_affine(pixels,(0.485,0.456,0.406),(0.229,0.224,0.225),3)
            measurements=[]
            reference=None
            with VideoVAEMath(vae,optimized_decoder=True):
                for iteration,policy in enumerate(('restored_storage','cpu_chunks','restored_storage','cpu_chunks')):
                    torch.cuda.synchronize()
                    allocated_before_gc=torch.cuda.memory_allocated()
                    gc.collect()
                    torch.cuda.reset_peak_memory_stats()
                    baseline=torch.cuda.memory_allocated()
                    started=time.perf_counter()
                    trace=OperatorTrace() if iteration==3 else None
                    from contextlib import nullcontext
                    with trace if trace is not None else nullcontext():
                        actual=(transform(vae._decode(latent)).cpu() if policy=='restored_storage' else
                                decode_to_cpu(vae,latent,transform))
                    torch.cuda.synchronize()
                    record=dict(policy=policy,iteration=iteration,warmup=iteration<2,
                        wall_seconds=time.perf_counter()-started,
                        operator_trace_overhead_included=trace is not None,
                        gc_outside_measurement=True,torch_allocated_before_gc_bytes=allocated_before_gc,
                        torch_allocated_baseline_bytes=baseline,
                        torch_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                        torch_peak_increment_bytes=torch.cuda.max_memory_allocated()-baseline,
                        output_shape=list(actual.shape))
                    if reference is None:
                        reference=actual
                    else:
                        assert torch.equal(actual,reference),record
                    record['bit_exact']=True
                    if trace is not None:
                        record['operator_calls']=trace.report()['operator_calls']
                    measurements.append(record)
                    print(json.dumps(record),flush=True)
                    report.update(real_vae=measurements,decoder_storage_only=True,latent_shape=list(latent_shape))
                    args.output.write_text(json.dumps(report,indent=2)+'\n')
            report['passed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
