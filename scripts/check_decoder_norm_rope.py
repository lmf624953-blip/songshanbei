#!/usr/bin/env python3
"""Validate fused head normalization and RoPE on contiguous and QKV views."""
import json
from pathlib import Path
import statistics
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from songshan_h3.decoder_norm_rope import norm_rotary,kernel
from songshan_h3.decoder_fused_norm import rms_to
from songshan_h3.video_decoder_kernels import rotary_cache,apply_rotary


def main():
    torch.manual_seed(199)
    checks=[]
    with torch.inference_mode():
        for frames,height,width,batch,heads,strided in ((1,3,5,2,4,False),(7,16,16,1,32,False),
                                                       (7,16,16,1,32,True)):
            trig=rotary_cache(batch,frames,height,width,4,48,10000.,'cuda')
            sequence=trig.shape[2]
            source=torch.randn(batch,sequence,heads*(3 if strided else 1),64,
                               device='cuda',dtype=torch.bfloat16)
            input=source[:,:,heads:2*heads] if strided else source
            def original():
                return apply_rotary(rms_to(input,None,1e-6,torch.bfloat16),trig)
            def fused():
                return norm_rotary(input,trig,1e-6)
            actual,expected=fused(),original()
            relative=float(torch.linalg.vector_norm(actual.float()-expected.float())/
                           torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
            torch.testing.assert_close(actual,expected,rtol=0.02,atol=0.03125)
            assert relative<0.0005
            times={}
            for name,function in (('separate',original),('fused',fused)):
                for _ in range(2):function()
                samples=[]
                for _ in range(7):
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record();function();end.record();end.synchronize()
                    samples.append(begin.elapsed_time(end))
                times[name]=statistics.median(samples)
            record=dict(shape=list(input.shape),strided=strided,relative_l2_error=relative,milliseconds=times)
            checks.append(record)
            print(json.dumps(record),flush=True)
        assert 'tl.sum(' in kernel()._artifact.primary_source
    report=dict(passed=True,checks=checks,performance_claim=False,installed_in_inference=False,
                overlaps_reference_allocation=True)
    (ROOT/'artifacts/decoder-norm-rope-check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
