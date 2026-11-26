#!/usr/bin/env python3
"""Measure the full-key materialized attention tradeoff without model inference."""
import argparse
from functools import partial
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import torch
from benchmark_attention import run_case
from experiments.materialized_attention import attention
from songshan_h3.attention_variants import make_variant


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,performance_claim=False,results=[])
    try:
        with torch.inference_mode():
            for shape in ((1,127,63,2,2,128,False),(1,257,129,2,2,128,False),
                          (1,40653,40653,7,7,128,False)):
                variants=[('online',make_variant(128,score_scaling=True,kpack=2))]
                variants.extend((f'materialized_c{chunk}_w{warps}',partial(attention,chunk=chunk,warps=warps))
                                for chunk,warps in ((2048,4),(4096,4),(2048,8)))
                for label,fn in variants:
                    try:
                        torch.cuda.reset_peak_memory_stats()
                        result=run_case(fn,shape,5)
                        result.update(variant=label,passed=True,peak_allocated_bytes=torch.cuda.max_memory_allocated())
                    except Exception:
                        result=dict(variant=label,shape=list(shape),passed=False,error=traceback.format_exc())
                    report['results'].append(result)
                    args.output.write_text(json.dumps(report,indent=2)+'\n')
                    print(json.dumps(result),flush=True)
            report['completed']=True
        return 0
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
