#!/usr/bin/env python3
"""Bounded synthetic experiment: convert V once before FP16 probability products.

Inputs are the bounded random tensors from benchmark_attention, never model
activations. There is no inference hook; arbitrary BF16 values require an
overflow-safe dispatch before this could become a model candidate.
"""
import argparse
from functools import cache
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import ninetoothed as nt
import torch
from benchmark_attention import run_case
from songshan_h3.attention_variants import make_variant


def arrangement(input,output):
    return input.flatten().tile((1024,)),output.flatten().tile((1024,))


def application(input,output):
    output=input


@cache
def conversion():
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,(nt.Tensor(4),nt.Tensor(4)),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,registered_in_inference=False,
        scope='Bounded synthetic V; includes conversion and temporary allocation; not arbitrary BF16 inference',results=[])
    for shape in ((2,13,17,4,4,128,False),(1,40653,40653,7,7,128,False)):
        baseline=make_variant(128,score_scaling=True,kpack=2)
        def candidate(q,k,v,causal,scale,out):
            half=torch.empty(v.shape,device=v.device,dtype=torch.float16)
            conversion()(v,half)
            baseline(q,k,half,causal,scale,out)
        with torch.inference_mode():
            for label,function in (('baseline',baseline),('preconverted_fp16_values',candidate),('baseline_after',baseline)):
                result=dict(label=label,passed=False)
                try:result.update(run_case(function,shape,9),passed=True)
                except Exception:result['error']=traceback.format_exc()
                report['results'].append(result)
                print(result,flush=True)
                args.output.write_text(json.dumps(report,indent=2)+'\n')
    report['completed']=True
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
