#!/usr/bin/env python3
"""Measure repeated launches with fresh activation objects and validate rebinding."""
import argparse
import cProfile
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import ninetoothed
from songshan_h3.decoder_fused_norm import rms_to


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    torch.manual_seed(197)
    checks=[]
    with torch.inference_mode():
        for rows,width in ((1797,2048),(1797*32,64)):
            inputs=[torch.randn((rows,width),device='cuda',dtype=torch.bfloat16) for _ in range(3)]
            weight=torch.randn(width,device='cuda')
            for index,epsilon in enumerate((1e-5,0.1,1e-4)):
                input=inputs[index]
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    actual=rms_to(input,weight,epsilon,torch.bfloat16)
                    expected=(input.float()*torch.rsqrt(input.float().square().mean(-1,keepdim=True)+epsilon)*weight).bfloat16()
                stream.synchronize()
                torch.testing.assert_close(actual,expected,rtol=0.01,atol=0.015)
            def launches(count):
                for index in range(count):
                    # view creates a new Python tensor identity on each launch.
                    rms_to(inputs[index%3].view(rows,width),weight,1e-5,torch.bfloat16)
            launches(5)
            torch.cuda.synchronize()
            samples=[]
            for _ in range(5):
                begin=time.perf_counter()
                launches(100)
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-begin)/100*1000)
            profile=cProfile.Profile()
            profile.enable()
            launches(100)
            torch.cuda.synchronize()
            profile.disable()
            profile.dump_stats(str(args.output.with_suffix(f'.{width}.prof')))
            record=dict(shape=[rows,width],median_wall_ms=statistics.median(samples),wall_ms=samples,
                        fresh_activation_objects=True,changed_scalars_and_streams_verified=True)
            checks.append(record)
            print(json.dumps(record),flush=True)
    report=dict(passed=True,ninetoothed_source=ninetoothed.__file__,checks=checks,
                end_to_end_speedup_verified=False,overlaps_reference_allocation=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
