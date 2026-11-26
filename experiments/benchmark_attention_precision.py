#!/usr/bin/env python3
"""Measure an optional probability precision variant against the same MATH oracle."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import torch
from benchmark_attention import run_case
from songshan_h3.attention_variants import make_variant
from attention_compensated_precision import kernel,scaled_fp16_kernel


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--fp16-scaled',action='store_true')
    args=parser.parse_args()
    report=dict(completed=False,results=[],registered_in_inference=False,full_generation_verified=False,
        end_to_end_speedup_verified=False,scope='Operator precision/performance tradeoff; unchanged Q/K/V and weights')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    shapes=((2,13,17,4,4,128,False),(2,13,17,4,1,128,True),
            (1,40653,40653,7,7,128,False),(1,1797,1797,32,32,64,False))
    try:
        with torch.inference_mode():
            for index,shape in enumerate(shapes):
                for label in (('score_fp32_kpack2','probability_compensated','probability_fp16_scaled')
                              if args.fp16_scaled else ('score_fp32_kpack2','probability_compensated')):
                    record=dict(variant=label,shape=shape,passed=False)
                    try:
                        torch.manual_seed(231+index)
                        function=(make_variant(shape[-2],score_scaling=True,kpack=2,compact_head=True)
                                  if label=='score_fp32_kpack2' else scaled_fp16_kernel(shape[-2])
                                  if label=='probability_fp16_scaled' else kernel(shape[-2]))
                        result=run_case(function,shape,7)
                        record.update(result,passed=True)
                    except Exception:
                        record['error']=traceback.format_exc()
                    report['results'].append(record)
                    print(json.dumps(record),flush=True)
                    args.output.write_text(json.dumps(report,indent=2)+'\n')
        report['completed']=True
        return 0 if all(item['passed'] for item in report['results']) else 1
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
