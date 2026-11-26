#!/usr/bin/env python3
"""Check full KV coverage and timing for the last-tile-only mask experiment."""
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
from experiments.attention_tail_mask import kernel
from songshan_h3.attention_variants import make_variant


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    report=dict(completed=False,results=[],performance_claim=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with torch.inference_mode():
            for shape in ((1,65,1,2,2,128,False),(1,127,63,2,2,128,False),
                          (1,128,64,2,2,128,False),(1,255,65,2,2,128,False),
                          (1,257,129,5,1,128,False),(1,40653,40653,7,7,128,False)):
                for label,function in (('score_fp32_kpack2',make_variant(128,score_scaling=True,kpack=2)),
                                       ('last_tile_mask',kernel())):
                    result=run_case(function,shape,7)
                    result['variant']=label
                    report['results'].append(result)
                    args.output.write_text(json.dumps(report,indent=2)+'\n')
                    print(label,shape,result['milliseconds'],result['sampled_relative_l2_error'],flush=True)
        report['completed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
