#!/usr/bin/env python3
"""Compare a complete FP32 encoder using real weights with adapted convolutions."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from safetensors import safe_open
from songshan_h3.operator_trace import OperatorTrace
from songshan_h3.video_encoder_convolutions import VideoEncoderConvolutions


def load_encoder(model):
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import MiniMaxH3VideoEncoder3d
    config=json.loads((model/'vae/config.json').read_text())
    fields=inspect.signature(MiniMaxH3VideoEncoder3d).parameters
    parameters={key:value for key,value in config.items() if key in fields}
    parameters['out_channels']=2*config['latent_channels']
    with torch.device('meta'):
        encoder=MiniMaxH3VideoEncoder3d(**parameters)
        quant=torch.nn.Conv3d(parameters['out_channels'],parameters['out_channels'],1)
    modules=torch.nn.ModuleDict(dict(encoder=encoder,quant_conv=quant))
    index=json.loads((model/'vae/diffusion_pytorch_model.safetensors.index.json').read_text())
    needed={name:file for name,file in index['weight_map'].items()
            if name.startswith(('encoder.','quant_conv.'))}
    assert set(needed)==set(modules.state_dict())
    state={}
    for file in sorted(set(needed.values())):
        with safe_open(model/'vae'/file,framework='pt',device='cpu') as checkpoint:
            for name in needed:
                if needed[name]==file:
                    state[name]=checkpoint.get_tensor(name)
    modules.load_state_dict(state,strict=True,assign=True)
    modules.eval().to(device='cuda',dtype=torch.float32)
    return modules


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/video-encoder-convolution-check.json')
    parser.add_argument('--full-math',action='store_true')
    parser.add_argument('--prune-causal-zeros',action='store_true')
    args=parser.parse_args()
    source_files=('songshan_h3/video_encoder_convolutions.py','songshan_h3/video_padding.py',
                  'songshan_h3/conv3d_kernel.py','songshan_h3/video_group_norm.py',
                  'songshan_h3/encoder_pointwise.py','patches/ninetoothed/0003-reduction-scalar-store-mask.patch')
    identity={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files}
    report=dict(passed=False,checks=[],full_generation_verified=False,
                full_encoder_math=args.full_math,prune_causal_zeros=args.prune_causal_zeros,
                scope='Real FP32 VAE encoder and quant_conv only; no decoder or whole-model performance claim',
                competing_reference_running=True)
    try:
        torch.manual_seed(109)
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.deterministic=True
        modules=load_encoder(args.model_path)
        def encode(input):
            return modules.quant_conv(modules.encoder(input))
        from PIL import Image
        import numpy as np
        image=Image.open(ROOT/'samples/minimax_h3_public/first_frame.png').convert('RGB').resize((96,64))
        pixels=torch.from_numpy(np.array(image)).permute(2,0,1).float().div(255).to('cuda')
        mean=torch.tensor((0.485,0.456,0.406),device='cuda')[:,None,None]
        std=torch.tensor((0.229,0.224,0.225),device='cuda')[:,None,None]
        first=((pixels-mean)/std)[None,:,None]
        with torch.inference_mode():
            for label,input in (('public_image_resized_component_check',first),
                                ('three_temporal_frames',torch.randn(1,3,3,64,96,device='cuda'))):
                original_trace=OperatorTrace()
                with original_trace:
                    expected=encode(input)
                    repeated=encode(input)
                torch.testing.assert_close(repeated,expected,rtol=3e-5,atol=1e-5)
                torch.cuda.synchronize()
                original_output=expected.clone()
                candidate_trace=OperatorTrace()
                original_methods={name:module.__dict__.get('forward') for name,module in modules.named_modules()}
                started=time.perf_counter()
                with VideoEncoderConvolutions(modules.encoder,modules.quant_conv,
                        full_math=args.full_math,prune_causal_zeros=args.prune_causal_zeros) as adapter, candidate_trace:
                    actual=encode(input)
                torch.cuda.synchronize()
                candidate_including_jit_seconds=time.perf_counter()-started
                torch.testing.assert_close(actual,expected,rtol=4e-4,atol=3e-4)
                error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected))
                assert error<2e-5 and bool(torch.isfinite(actual).all())
                restored=encode(input)
                assert all(module.__dict__.get('forward') is original_methods[name]
                           for name,module in modules.named_modules())
                torch.testing.assert_close(restored,original_output,rtol=3e-5,atol=1e-5)
                calls=candidate_trace.report()['operator_calls']
                assert not any('conv3d' in name or 'convolution' in name or 'pad' in name for name in calls),calls
                if args.full_math:
                    assert not any('group_norm' in name or 'silu' in name or name.startswith('aten.add.')
                                   for name in calls),calls
                record=dict(label=label,shape=list(input.shape),dtype=str(input.dtype),
                    relative_l2_error=error,max_abs_error=float((actual-expected).abs().max()),
                    adapter_calls=dict(adapter.calls),original_methods_restored=True,
                    baseline_repeat_max_abs_error=float((repeated-expected).abs().max()),
                    restored_output_max_abs_error=float((restored-original_output).abs().max()),
                    candidate_including_jit_seconds=candidate_including_jit_seconds,
                    original_operator_calls=original_trace.report()['operator_calls'],candidate_operator_calls=calls)
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
        assert identity=={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files},'Sources changed during the test'
        report['passed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        report['source_sha256']=identity
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
