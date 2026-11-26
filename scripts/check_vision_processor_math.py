#!/usr/bin/env python3
"""Check the real image processor's pixel affine and unchanged patch ordering."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.vision_processor_math import VisionProcessorMath
from songshan_h3.operator_trace import OperatorTrace


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/vision-processor-math-check.json')
    parser.add_argument('--resize-math',action='store_true')
    args=parser.parse_args()
    source=ROOT/'songshan_h3/vision_processor_math.py'
    fingerprint=hashlib.sha256(source.read_bytes()).hexdigest()
    report=dict(passed=False,checks=[],source_sha256=fingerprint,full_generation_verified=False)
    try:
        from transformers import AutoImageProcessor
        from PIL import Image
        import numpy as np
        processor=AutoImageProcessor.from_pretrained(args.model_path/'processor',local_files_only=True)
        images=[Image.open(ROOT/'samples/minimax_h3_public/first_frame.png').convert('RGB'),
                Image.fromarray(np.random.default_rng(223).integers(0,256,(96,160,3),dtype=np.uint8))]
        with torch.inference_mode():
            for batch in ([images[0]],[images[1]],images):
                expected=processor(images=batch,return_tensors='pt')
                original=processor.__dict__.get('rescale_and_normalize')
                trace=OperatorTrace()
                with VisionProcessorMath(processor,device=torch.device('cuda:0'),resize_math=args.resize_math) as adapter,trace:
                    actual=processor(images=batch,return_tensors='pt')
                assert processor.__dict__.get('rescale_and_normalize') is original
                assert torch.equal(actual['image_grid_thw'],expected['image_grid_thw'])
                left,right=actual['pixel_values'],expected['pixel_values']
                torch.testing.assert_close(left,right,rtol=1e-6,atol=3e-7)
                error=float(torch.linalg.vector_norm(left-right)/torch.linalg.vector_norm(right).clamp_min(1e-12))
                bf16_exact=torch.equal(left.bfloat16(),right.bfloat16())
                assert bf16_exact and adapter.calls['vision_pixel_affine']>0
                if args.resize_math:
                    assert adapter.calls['vision_resize']>0
                operators=trace.report()['operator_calls']
                assert not any(name.startswith(('aten.add.','aten.sub.','aten.mul.','aten.div.','aten.div_.'))
                               for name in operators),operators
                if args.resize_math:
                    assert not any('upsample' in name for name in operators),operators
                record=dict(image_sizes=[image.size for image in batch],relative_l2_error=error,
                    max_abs_error=float((left-right).abs().max()),bf16_conditioner_input_exact=bf16_exact,
                    adapter_calls=dict(adapter.calls),operator_calls=operators)
                report['checks'].append(record)
                print(json.dumps(record),flush=True)
        assert fingerprint==hashlib.sha256(source.read_bytes()).hexdigest()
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
