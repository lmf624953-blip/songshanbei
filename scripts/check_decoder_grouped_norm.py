#!/usr/bin/env python3
"""Validate independent-row scheduling on actual decoder RMS domains."""
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.decoder_grouped_norm import rms_to,kernel
from songshan_h3.decoder_fused_norm import rms_to as original
from songshan_h3.decoder_norm_rope import norm_rotary
from songshan_h3.video_decoder_kernels import rotary_cache,apply_rotary


def main():
    torch.manual_seed(229)
    destination=ROOT/'artifacts/decoder-grouped-norm-check.json'
    report=dict(results=[],end_to_end_speedup_verified=False,overlaps_reference_allocation=True)
    with torch.inference_mode():
        for shape,affine,strided in (((2,13,7,64),False,False),((1,1797,32,64),False,False),
                                    ((1,1797,32,64),False,True)):
            source=torch.randn((*shape[:2],shape[2]*(3 if strided else 1),shape[3]),device='cuda',dtype=torch.bfloat16)
            x=source[:,:,shape[2]:2*shape[2]] if strided else source
            weight=torch.randn(shape[-1],device='cuda') if affine else None
            expected=original(x,weight,1e-5,torch.bfloat16)
            for rows in (4,8,16,32):
                record=dict(shape=shape,rows=rows,strided=strided,passed=False)
                try:
                    actual=rms_to(x,weight,1e-5,torch.bfloat16,rows=rows)
                    torch.testing.assert_close(actual,expected,rtol=0.01,atol=0.015625)
                    schedule=dict(kernel(shape[-1],affine,rows,x.numel()//shape[-1])._artifact.metadata['ssa_schedule']['row_group'])
                    assert schedule['enabled'],schedule
                    times={}
                    for name,function in (('original',lambda:original(x,weight,1e-5,torch.bfloat16)),
                                          ('grouped',lambda:rms_to(x,weight,1e-5,torch.bfloat16,rows=rows))):
                        function();torch.cuda.synchronize()
                        samples=[]
                        for _ in range(7):
                            begin=time.perf_counter();function();torch.cuda.synchronize()
                            samples.append((time.perf_counter()-begin)*1000)
                        times[name]=statistics.median(samples)
                    record.update(passed=True,schedule=schedule,milliseconds=times)
                    if shape==(1,1797,32,64) and rows==16:
                        trig=rotary_cache(1,7,16,16,4,48,10000.,x.device)
                        combined=apply_rotary(rms_to(x,None,1e-5,torch.bfloat16,rows=16),trig)
                        fused=norm_rotary(x,trig,1e-5)
                        torch.testing.assert_close(combined,fused,rtol=0.01,atol=0.03125)
                        combined_times={}
                        for label,function in (('fused_norm_rotary',lambda:norm_rotary(x,trig,1e-5)),
                            ('grouped_then_rotary',lambda:apply_rotary(rms_to(x,None,1e-5,torch.bfloat16,rows=16),trig))):
                            function();torch.cuda.synchronize();samples=[]
                            for _ in range(7):
                                begin=time.perf_counter();function();torch.cuda.synchronize()
                                samples.append((time.perf_counter()-begin)*1000)
                            combined_times[label]=statistics.median(samples)
                        record['norm_rotary_milliseconds']=combined_times
                except Exception:
                    record['error']=traceback.format_exc()
                print(json.dumps(record),flush=True)
                report['results'].append(record)
                destination.write_text(json.dumps(report,indent=2)+'\n')
    return 0 if all(item['passed'] for item in report['results']) else 1


if __name__=='__main__':
    raise SystemExit(main())
