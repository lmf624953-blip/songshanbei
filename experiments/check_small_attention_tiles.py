#!/usr/bin/env python3
"""Probe smaller attention tiles to trade loop overhead for CU occupancy."""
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


def resources(function):
    records=[]
    for cache in getattr(function._kernel,'device_caches',{}).values():
        if not isinstance(cache,tuple) or not isinstance(cache[0],dict):continue
        for kernel in cache[0].values():
            if not hasattr(kernel,'metadata'):continue
            records.append(dict(registers=getattr(kernel,'n_regs',None),spills=getattr(kernel,'n_spills',None),
                                shared_bytes=getattr(kernel.metadata,'shared',None)))
    return records


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,performance_claim=False,results=[])
    configurations=[dict(block_m=64,block_n=64,kpack=2)]
    for warps,stages,kpack,nonk in (
        (4,1,1,None),(4,1,2,None),(4,1,4,None),(2,1,2,None),(8,1,2,None),
        (4,2,2,None),(4,3,2,None),(4,1,2,16),(4,1,2,32),(2,1,2,16),
        (4,2,2,16),(4,1,2,16)):
        configurations.append(dict(block_m=32,block_n=32,num_warps=warps,num_stages=stages,
                                   kpack=kpack,**({'matrix_instr_nonkdim':nonk} if nonk else {})))
    for m,n,warps in ((16,32,4),(16,32,2),(32,16,4),(64,16,4)):
        configurations.append(dict(block_m=m,block_n=n,num_warps=warps,kpack=2,matrix_instr_nonkdim=16))
    configurations.append(dict(block_m=64,block_n=64,kpack=2))
    with torch.inference_mode():
        for options in configurations:
            record=dict(configuration=options,passed=False)
            try:
                function=make_variant(128,score_scaling=True,**options)
                record.update(run_case(function,(1,40653,40653,7,7,128,False),7),
                              resources=resources(function),passed=True)
                print(options,record['milliseconds'],record['resources'],flush=True)
            except Exception:
                record['error']=traceback.format_exc()
                print(options,record['error'],flush=True)
            report['results'].append(record)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
        report['completed']=True
        args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
