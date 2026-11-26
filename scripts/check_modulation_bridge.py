#!/usr/bin/env python3
"""Exercise new native dispatch on real device streams against Core operations."""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import infinicore as ic
from infinicore.nn import functional as core_f
from songshan_h3.modulation_bridge import install


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/modulation-bridge-check.json')
    args=parser.parse_args()
    torch.manual_seed(101)
    install()
    from songshan_h3 import _modulation_bridge
    report=dict(passed=False,devices={},full_generation_verified=False)
    with torch.inference_mode():
        for device in map(int,args.devices.split(',')):
            ic.set_device(ic.device('cuda',device))
            def wrap(tensor):
                dtype={torch.bfloat16:ic.bfloat16,torch.float16:ic.float16,torch.int64:ic.int64}[tensor.dtype]
                return ic.strided_from_blob(tensor.data_ptr(),list(tensor.shape),list(tensor.stride()),
                                            dtype=dtype,device=ic.device('cuda',device))
            records=[]
            for rows,width,dtype in ((67,128,torch.bfloat16),(4097,5376,torch.bfloat16),
                                     (67,128,torch.float16)):
                input,update=(torch.randn(1,rows,width,device=f'cuda:{device}',dtype=dtype) for _ in range(2))
                weight=torch.randn(width,device=input.device,dtype=dtype)
                table=torch.randn(6,6*width,device=input.device,dtype=dtype)
                indices=torch.randint(0,6,(rows,),device=input.device)
                tensors=list(map(wrap,(input,weight,table,indices,update)))
                input_core,weight_core,table_core,index_core,update_core=tensors
                torch.cuda.synchronize(device)
                selected=core_f.embedding(index_core,table_core)
                normalized=core_f.rms_norm(input_core,[width],weight_core,1e-5)
                for component in (0,3):
                    scale=selected.narrow(1,(component+1)*width,width).unsqueeze(0)
                    shift=selected.narrow(1,component*width,width).unsqueeze(0)
                    reference=ic.add(ic.add(normalized,ic.mul(normalized,scale)),shift)
                    expected=torch.empty_like(input)
                    wrap(expected).copy_(reference)
                    output=torch.empty_like(input)
                    _modulation_bridge.rms(wrap(output)._underlying,input_core._underlying,
                        weight_core._underlying,table_core._underlying,index_core._underlying,1e-5,component)
                    ic.sync_device()
                    torch.testing.assert_close(output,expected,rtol=0.03,atol=0.032)
                    error=float(torch.linalg.vector_norm(output.float()-expected.float()) /
                                torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
                    assert error<0.005
                    records.append(dict(kind='rms_adaln',rows=rows,width=width,component=component,
                                        dtype=str(dtype),relative_l2_error=error))
                for component in (2,5):
                    gate=selected.narrow(1,component*width,width).unsqueeze(0)
                    reference=ic.add(input_core,ic.mul(gate,update_core))
                    expected=torch.empty_like(input)
                    wrap(expected).copy_(reference)
                    output=torch.empty_like(input)
                    _modulation_bridge.gate(wrap(output)._underlying,input_core._underlying,
                        update_core._underlying,table_core._underlying,index_core._underlying,component)
                    ic.sync_device()
                    torch.testing.assert_close(output,expected,rtol=0,atol=0)
                    records.append(dict(kind='gated_residual',rows=rows,width=width,component=component,
                                        dtype=str(dtype),max_abs_error=0.))
            report['devices'][str(device)]=records
            print(f'Device {device}: fused modulation host/stream dispatch passed',flush=True)
    report['passed']=True
    args.output.parent.mkdir(exist_ok=True,parents=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
