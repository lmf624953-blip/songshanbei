#!/usr/bin/env python3
"""Compare Euler blend candidates against every step of the pinned scheduler."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from songshan_h3.scheduler_kernel import euler_step


def check_pipeline_block():
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep
    from songshan_h3.auxiliary_adapters import loop_scheduler_step
    original = MiniMaxH3LoopSchedulerStep()
    components = []
    states = []
    video = torch.randn(67,96,device='cuda')
    audio = torch.randn(129,32,device='cuda')
    for _ in range(2):
        scheduler,audio_scheduler=(MiniMaxH3Scheduler(shift=shift) for shift in (12.,3.))
        for item in (scheduler,audio_scheduler):
            item.set_timesteps(50,device='cuda')
        components.append(SimpleNamespace(scheduler=scheduler,audio_scheduler=audio_scheduler))
        states.append(SimpleNamespace(latents=video.clone(),audio_latents=audio.clone(),
                                      num_condition_video_rows=3,num_condition_audio_rows=5,
                                      audio_timesteps=audio_scheduler.timesteps))
    maximum = 0.
    for i,t in enumerate(components[0].scheduler.timesteps):
        prediction=torch.randn(1,67,96,device='cuda',dtype=torch.bfloat16)
        audio_prediction=torch.randn(1,129,32,device='cuda',dtype=torch.bfloat16)
        for state in states:
            state.noise_pred=prediction
            state.audio_noise_pred=audio_prediction
        original(components[0],states[0],i,t)
        loop_scheduler_step(original,components[1],states[1],i,t)
        for field in ('latents','audio_latents'):
            expected=getattr(states[0],field);actual=getattr(states[1],field)
            torch.testing.assert_close(actual,expected,rtol=0,atol=1e-5)
            maximum=max(maximum,float((actual-expected).abs().max()))
        torch.testing.assert_close(states[1].latents[:3],video[:3],rtol=0,atol=0)
        torch.testing.assert_close(states[1].audio_latents[:5],audio[:5],rtol=0,atol=0)
    return dict(steps=49,max_abs_error=maximum,conditioning_rows_preserved=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/scheduler-kernel-check.json')
    args=parser.parse_args()
    torch.manual_seed(61)
    checks=[]
    with torch.inference_mode():
        for dtype,velocity_dtype in ((torch.float32,torch.float32),(torch.bfloat16,torch.float32),
                                    (torch.bfloat16,torch.bfloat16),(torch.float16,torch.float32),
                                    (torch.float16,torch.float16),(torch.float32,torch.bfloat16),
                                    (torch.float32,torch.float16)):
            for shift,shape,strided in ((12.,(67,96),True),(3.,(129,32),False)):
                scheduler=MiniMaxH3Scheduler(shift=shift)
                scheduler.set_timesteps(50,device='cuda')
                base=torch.randn(shape[0],shape[1]*2,device='cuda',dtype=dtype)
                sample=base[:,::2] if strided else base[:,:shape[1]].contiguous()
                max_error=0.
                for i,timestep in enumerate(scheduler.timesteps):
                    velocity=torch.randn_like(sample,dtype=velocity_dtype)
                    actual=euler_step(velocity,timestep,sample,scheduler.sigmas[i],scheduler.sigmas[i+1])
                    # The H3 block casts predictions to float32 before calling
                    # the scheduler; the fused path can perform this conversion.
                    expected=scheduler.step(velocity.float() if dtype==torch.float32 else velocity,
                                            timestep,sample,return_dict=False)[0]
                    tolerance={torch.float32:2e-6,torch.bfloat16:0.016,torch.float16:0.002}[dtype]
                    torch.testing.assert_close(actual,expected,rtol=0,atol=tolerance)
                    max_error=max(max_error,float((actual.float()-expected.float()).abs().max()))
                    # Every step uses the upstream sample, isolating local error.
                    sample=expected
                checks.append(dict(dtype=str(dtype),velocity_dtype=str(velocity_dtype),shift=shift,
                                   steps=len(scheduler.timesteps),strided=strided,max_abs_error=max_error))
        block_check = check_pipeline_block()
    report=dict(passed=True,checks=checks,pipeline_block=block_check,installed_in_inference=False,
                oracle='Unmodified pinned MiniMaxH3Scheduler.step, stochastic_sampling=False')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
