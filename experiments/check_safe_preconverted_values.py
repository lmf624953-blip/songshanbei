#!/usr/bin/env python3
"""Validate device overflow flags, mixed safe/unsafe tiles and real-shape timing."""
import argparse
import json
from pathlib import Path
import sys
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
import torch
from benchmark_attention import run_case
from songshan_h3.attention_variants import make_variant
from preconverted_attention_values import launch,prepare_values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report=dict(completed=False,registered_in_inference=False,results=[],overflow_cases=[])
    try:
        with torch.inference_mode():
            probe=torch.randn(2,17,4,128,device='cuda',dtype=torch.bfloat16).permute(0,2,1,3)
            probe_half,probe_flags=prepare_values(probe)
            torch.testing.assert_close(probe_half,probe.to(torch.float16),atol=0,rtol=0)
            torch.testing.assert_close(probe_flags,torch.zeros_like(probe_flags),atol=0,rtol=0)
            print('Conversion and device flags passed',flush=True)
            for shape in ((2,13,17,4,4,128,False),(1,127,129,7,7,128,False),
                          (1,40653,40653,7,7,128,False)):
                baseline=make_variant(128,score_scaling=True,kpack=2)
                for label,function in (('baseline',baseline),('safe_preconverted_values',launch),('baseline_after',baseline)):
                    result=dict(label=label,passed=False)
                    result.update(run_case(function,shape,9),passed=True)
                    report['results'].append(result)
                    print(result,flush=True)
                    args.output.write_text(json.dumps(report,indent=2)+'\n')
            for large in (False,True):
                q=torch.randn(1,2,127,128,device='cuda',dtype=torch.bfloat16)
                k=torch.randn(1,2,129,128,device='cuda',dtype=torch.bfloat16)
                v=torch.randn_like(k)
                if large:v[:,:,64:128]*=1e6
                half,flags=prepare_values(v)
                expected_flags=torch.full_like(flags,int(large))
                torch.testing.assert_close(flags,expected_flags,atol=0,rtol=0)
                output=torch.empty_like(q)
                launch(q,k,v,False,128**-.5,output)
                if large:
                    original=torch.empty_like(output)
                    make_variant(128,score_scaling=True,kpack=2)(q,k,v,False,128**-.5,original)
                    torch.testing.assert_close(output,original,atol=0,rtol=0)
                expected=torch.nn.functional.scaled_dot_product_attention(q.float(),k.float(),v.float())
                error=float(torch.linalg.vector_norm(output.float()-expected) /
                            torch.linalg.vector_norm(expected).clamp_min(1e-12))
                assert bool(torch.isfinite(output).all()) and error<.005,error
                record=dict(unsafe_middle_tile=large,relative_l2_error=error,flags=flags.cpu().tolist())
                report['overflow_cases'].append(record)
                print(record,flush=True)
            for value,unsafe in ((0.0,False),(1e-30,True),(65280.0,False),(65536.0,True),
                                 (float('inf'),True),(float('nan'),True)):
                probe=torch.full((1,1,65,128),value,device='cuda',dtype=torch.bfloat16)
                _,flags=prepare_values(probe)
                assert any(flags.cpu().tolist())==unsafe,(value,flags)
            print('Zero, tiny, boundary, Inf and NaN flags passed; overflow fallback is bit exact',flush=True)
        report['completed']=True
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        raise
    finally:args.output.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':main()
