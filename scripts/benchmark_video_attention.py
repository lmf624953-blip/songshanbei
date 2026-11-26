#!/usr/bin/env python3
"""Explore compact 64-wide attention on actual video decoder dimensions."""
import json
import argparse
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from benchmark_attention import run_case
from songshan_h3.attention_kernel import kernel
from songshan_h3.attention_variants import make_variant


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--length',type=int,default=1797)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/video-attention-1797-experiment.json')
    args=parser.parse_args()
    output=args.output
    report=dict(results=[],scope='Single-card operator experiment overlapping reference generation',
                end_to_end_speedup_verified=False,sequence_length=args.length,
                observed_in_full_run=args.length==1797)
    configurations=[dict(name='restored'),dict(compact_head=True),
        dict(compact_head=True,kpack=2),dict(compact_head=True,kpack=2,score_scaling=True),
        dict(compact_head=True,kpack=2,block_m=128,block_n=64),
        dict(compact_head=True,kpack=2,block_m=64,block_n=128),
        dict(compact_head=True,kpack=2,block_m=128,block_n=128)]
    try:
        with torch.inference_mode():
            for configuration in configurations:
                record=dict(configuration=configuration,passed=False)
                try:
                    function=kernel() if configuration.get('name') else make_variant(64,**configuration)
                    # Full small outputs plus strided model-size query sampling.
                    small=run_case(function,(2,13,17,4,4,64,False),3)
                    actual=run_case(function,(1,args.length,args.length,32,32,64,False),7)
                    record.update(actual,small_full_output_check=small,passed=True)
                    print(configuration,actual['milliseconds'],'ms',flush=True)
                except Exception:
                    record['error']=traceback.format_exc()
                    print(record['error'],flush=True)
                report['results'].append(record)
                output.write_text(json.dumps(report,indent=2)+'\n')
    finally:
        output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
