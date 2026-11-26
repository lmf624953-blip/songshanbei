#!/usr/bin/env python3
"""Diagnostic attention layout comparison including every device copy.

Torch contiguous is only a diagnostic transfer here. Any adopted inference
implementation would first need a NineToothed transfer kernel and regression.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
import torch
from benchmark_attention import run_case
from songshan_h3.attention_variants import make_variant


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,performance_claim=False,inference_registered=False,
                purpose='Diagnostic transfer + complete-KV attention latency',results=[])
    kernel=make_variant(128,score_scaling=True,kpack=2)
    def kv(q,k,v,causal,scale,out):return kernel(q,k.contiguous(),v.contiguous(),causal,scale,out)
    def qkv(q,k,v,causal,scale,out):return kernel(q.contiguous(),k.contiguous(),v.contiguous(),causal,scale,out)
    with torch.inference_mode():
        for heads in (7,14):
            for name,function in (('restored_layout',kernel),('copy_kv',kv),('copy_qkv',qkv),('restored_layout_repeat',kernel)):
                result=run_case(function,(1,40653,40653,heads,heads,128,False),9)
                result['variant']=name
                report['results'].append(result)
                args.output.write_text(json.dumps(report,indent=2)+'\n')
                print(heads,name,result['milliseconds'],flush=True)
        report['completed']=True
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
