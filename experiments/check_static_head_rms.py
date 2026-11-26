#!/usr/bin/env python3
"""Probe static head-count metadata while preserving the validated RMS math."""
import argparse
from functools import cache
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import ninetoothed as nt
from narrow_rms_runtime import arrangement,application,kernel as dynamic_kernel
from check_narrow_rms import measure


@cache
def fixed_kernel(heads):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,
        (nt.Tensor(shape=(None,heads,128),other=0),nt.Tensor(shape=(128,)),
         nt.Tensor(0,dtype=nt.float32),nt.Tensor(shape=(None,heads,128))),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
        max_num_configs=1,enable_fp_fusion=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,registered_in_inference=False,cases=[])
    with torch.inference_mode():
        for sequence,heads,weight_dtype in ((40653,7,torch.bfloat16),(40653,14,torch.bfloat16),
                                           (1193,7,torch.float32),(4097,5,torch.bfloat16)):
            source=torch.randn(sequence,3*heads,128,device='cuda',dtype=torch.bfloat16)[:,heads:2*heads]
            weight=torch.randn(128,device='cuda',dtype=weight_dtype)
            expected=torch.empty(source.shape,device='cuda',dtype=source.dtype)
            output=torch.empty_like(expected)
            dynamic_kernel()(source,weight,1e-5,expected)
            fixed_kernel(heads)(source,weight,1e-5,output)
            torch.testing.assert_close(output,expected,atol=0,rtol=0)
            base=measure(lambda:dynamic_kernel()(source,weight,1e-5,expected))
            candidate=measure(lambda:fixed_kernel(heads)(source,weight,1e-5,output))
            after=measure(lambda:dynamic_kernel()(source,weight,1e-5,expected))
            record=dict(shape=list(source.shape),stride=list(source.stride()),weight_dtype=str(weight_dtype),
                bit_exact=True,dynamic=base,static=candidate,dynamic_after=after)
            report['cases'].append(record)
            print(record,flush=True)
            args.output.write_text(json.dumps(report,indent=2)+'\n')
        wrong=torch.empty((2,8,128),device='cuda',dtype=torch.bfloat16)
        try:fixed_kernel(7)(wrong,weight,1e-5,torch.empty_like(wrong))
        except TypeError as error:
            assert 'expected dimension 1 to be 7' in str(error),str(error)
            report['wrong_head_binding_rejected']=True
        else:raise AssertionError('A static seven-head kernel accepted eight-head tensors')
    report['completed']=True
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
