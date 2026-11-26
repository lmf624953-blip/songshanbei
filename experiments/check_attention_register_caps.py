#!/usr/bin/env python3
"""Test occupancy hints on the measured 130-register 64x16 attention tile."""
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
from experiments.check_small_attention_tiles import resources
from songshan_h3.attention_variants import make_variant


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,performance_claim=False,inference_registered=False,results=[])
    configurations=[dict(block_m=64,block_n=64,kpack=2)]
    for waves,hint in ((None,None),(2,None),(3,None),(4,None),(2,'attention')):
        configurations.append(dict(block_m=64,block_n=16,kpack=2,matrix_instr_nonkdim=16,
            **({'waves_per_eu':waves} if waves else {}),**({'schedule_hint':hint} if hint else {})))
    configurations.append(dict(block_m=64,block_n=64,kpack=2))
    with torch.inference_mode():
        for options in configurations:
            result=dict(configuration=options,passed=False)
            try:
                function=make_variant(128,score_scaling=True,**options)
                result.update(run_case(function,(1,40653,40653,7,7,128,False),9),
                              resources=resources(function),passed=True)
                print(options,result['milliseconds'],result['resources'],flush=True)
            except Exception:
                result['error']=traceback.format_exc()
                print(result['error'],flush=True)
            report['results'].append(result)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
        report['completed']=True
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
