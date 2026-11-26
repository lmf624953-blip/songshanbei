#!/usr/bin/env python3
"""Validate isolated Core RMS dispatch, packed QKV strides and restored policy."""
import argparse
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
import torch
import infinicore as ic
from infinicore.nn import functional as core_f
from songshan_h3.narrow_rms import install


def wrap(tensor):
    dtype={torch.bfloat16:ic.bfloat16,torch.float32:ic.float32}[tensor.dtype]
    return ic.strided_from_blob(tensor.data_ptr(),list(tensor.shape),list(tensor.stride()),
        dtype=dtype,device=ic.device('cuda',tensor.device.index))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    bridge=install()
    report=dict(completed=False,full_generation_verified=False,devices={})
    torch.manual_seed(910)
    with torch.inference_mode():
        for device in map(int,args.devices.split(',')):
            torch.cuda.set_device(device);ic.set_device(ic.device('cuda',device))
            cases=[]
            for sequence,heads,width,packed,weight_dtype in (
                (40653,7,128,True,torch.bfloat16),(40653,14,128,True,torch.bfloat16),
                (1193,7,128,False,torch.bfloat16),(1193,7,128,True,torch.float32),
                (31,7,128,True,torch.bfloat16),(31,7,64,True,torch.bfloat16)):
                base=torch.randn(sequence,heads*(3 if packed else 1),width,
                                 device=f'cuda:{device}',dtype=torch.bfloat16)
                source=base[:,heads:heads*2] if packed else base
                weight=torch.randn(width,device=source.device,dtype=weight_dtype)
                expected=torch.empty(source.shape,device=source.device,dtype=source.dtype)
                output=torch.empty_like(expected)
                x,w,reference,y=map(wrap,(source,weight,expected,output))
                bridge.enable(False)
                core_f.rms_norm(x,[width],w,1e-5,out=reference);ic.sync_device()
                mathematical=(source.float()*torch.rsqrt(source.float().square().mean(-1,keepdim=True)+1e-5)
                              *weight.float()).to(source.dtype)
                torch.testing.assert_close(expected,mathematical,atol=.016,rtol=.016)
                before=bridge.counts()
                bridge.enable(True)
                core_f.rms_norm(x,[width],w,1e-5,out=y);ic.sync_device()
                after=bridge.counts()
                eligible=width==128 and sequence*heads>=8192
                assert after[0]-before[0]==int(eligible),(before,after,eligible)
                torch.testing.assert_close(output,expected,atol=.016,rtol=.016)
                error=float(torch.linalg.vector_norm(output.float()-expected.float()) /
                            torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                assert error<.0001
                bridge.enable(False)
                restored_before=bridge.counts()
                core_f.rms_norm(x,[width],w,1e-5,out=y);ic.sync_device()
                assert bridge.counts()==restored_before, 'Restored policy must restore the original dispatchers'
                torch.testing.assert_close(output,expected,atol=0,rtol=0)
                cases.append(dict(shape=list(source.shape),stride=list(source.stride()),
                    weight_dtype=str(weight_dtype),relative_l2_error=error,
                    experimental_dispatch=eligible,restored_policy_bit_exact=True))
                print(device,cases[-1],flush=True)
            report['devices'][str(device)]=cases
    report['completed']=True
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
