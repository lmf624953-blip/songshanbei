#!/usr/bin/env python3
"""Check real audio decoder weights, waveform math and reversible hooks."""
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
from songshan_h3.audio_decoder_math import AudioDecoderMath
from songshan_h3.operator_trace import OperatorTrace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/audio-decoder-math-check.json')
    args=parser.parse_args()
    files=('songshan_h3/audio_decoder_math.py','songshan_h3/audio_kernels.py','songshan_h3/conv3d_kernel.py')
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files}
    report=dict(passed=False,checks=[],source_sha256=hashes,
                scope='Real FP32 audio decoder weights; short component inputs',
                full_generation_verified=False,performance_claim=False)
    try:
        from diffusers import AutoencoderKLMiniMaxH3Audio
        torch.manual_seed(157)
        vae=AutoencoderKLMiniMaxH3Audio.from_pretrained(args.model_path/'audio_vae',
            torch_dtype=torch.bfloat16,local_files_only=True).to('cuda').eval()
        with torch.inference_mode():
            for length in (2,7):
                input=torch.randn(2,32,length,device='cuda')
                expected=vae.decode(input).sample
                originals={name:module.__dict__.get('forward') for name,module in vae.named_modules()}
                hooks={name:dict(module._forward_pre_hooks) for name,module in vae.named_modules()}
                trace=OperatorTrace()
                started=time.perf_counter()
                with AudioDecoderMath(vae) as adapter,trace:
                    actual=vae.decode(input).sample
                torch.cuda.synchronize()
                error=float(torch.linalg.vector_norm(actual-expected)/torch.linalg.vector_norm(expected).clamp_min(1e-12))
                record=dict(shape=list(input.shape),waveform_shape=list(actual.shape),relative_l2_error=error,
                    max_abs_error=float((actual-expected).abs().max()),candidate_including_jit_seconds=time.perf_counter()-started,
                    candidate_operator_calls=trace.report()['operator_calls'],adapter_calls=dict(adapter.calls))
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
                assert all(module.__dict__.get('forward') is originals[name] and dict(module._forward_pre_hooks)==hooks[name]
                           for name,module in vae.named_modules())
                assert error<0.002 and bool(torch.isfinite(actual).all())
                torch.testing.assert_close(actual,expected,rtol=0.02,atol=0.002)
                prohibited=('aten.conv','aten.convolution.','aten._weight_norm','aten.pad.','aten.sin.',
                            'aten.exp.','aten.pow.','aten.reciprocal.','aten.add.','aten.mul.','aten.div.','aten.clamp.')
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
