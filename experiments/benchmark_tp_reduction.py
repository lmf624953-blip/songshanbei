#!/usr/bin/env python3
"""Diagnostic only: compare BF16/FP32 collectives at the real H3 hidden size.

Torch distributed is a measurement harness, not a model inference operator.
This does not change the native model or claim an end-to-end benefit.
"""
import argparse
import json
import os
from pathlib import Path
import statistics

import torch
import torch.distributed as dist


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rank=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    dist.init_process_group('nccl')
    report=dict(completed=False,scope='Collective diagnostic only; no model execution',
        world_size=dist.get_world_size(),shape=[40653,5376],measurements=[])
    for dtype in (torch.bfloat16,torch.float32,torch.bfloat16,torch.float32):
        tensor=torch.empty(40653,5376,device=f'cuda:{rank}',dtype=dtype)
        samples=[]
        for index in range(10):
            tensor.fill_(rank+1)
            dist.barrier();torch.cuda.synchronize()
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            dist.all_reduce(tensor)
            end.record();end.synchronize()
            assert float(tensor[0,0])==sum(range(1,dist.get_world_size()+1))
            if index>=3:samples.append(start.elapsed_time(end))
        all_samples=[None for _ in range(dist.get_world_size())]
        dist.all_gather_object(all_samples,samples)
        if rank==0:
            report['measurements'].append(dict(dtype=str(dtype),bytes_per_rank=tensor.numel()*tensor.element_size(),
                rank_samples_ms=all_samples,median_slowest_rank_ms=statistics.median(max(x[i] for x in all_samples)
                    for i in range(len(samples)))))
            print(report['measurements'][-1],flush=True)
        del tensor
    if rank==0:
        report['completed']=True
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    dist.destroy_process_group()


if __name__=='__main__':main()
