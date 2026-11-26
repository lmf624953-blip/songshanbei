"""NineToothed candidate for H3's deterministic Euler blend, without FMA fusion.

The timestep-derived sigma and the sigma-grid ratio deliberately remain
separate. This module is not installed into the production scheduler yet.
"""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(velocity, timestep, sample, sigma, sigma_next, output):
    return (velocity.flatten().tile((512,)),timestep,sample.flatten().tile((512,)),
            sigma,sigma_next,output.flatten().tile((512,)))


def application(velocity, timestep, sample, sigma, sigma_next, output):
    factor = (1.0 - timestep.to(sample.dtype)).to(sample.dtype)
    denoised = sample.to(ntl.float32)
    if velocity.dtype == sample.dtype:
        product = (factor * velocity).to(sample.dtype)
        denoised = (sample + product).to(sample.dtype)
    else:
        denoised = sample.to(ntl.float32) + factor.to(ntl.float32) * velocity.to(ntl.float32)
    ratio = sigma_next.to(ntl.float32) / sigma.to(ntl.float32)
    output = ratio * sample.to(ntl.float32) + (1.0 - ratio) * denoised.to(ntl.float32)


@cache
def kernel():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,
                   (nt.Tensor(2),nt.Tensor(0),nt.Tensor(2),nt.Tensor(0),nt.Tensor(0),nt.Tensor(2)),
                   backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                   max_num_configs=1,enable_fp_fusion=False,kernel_name='h3_euler_blend')


def euler_step(velocity, timestep, sample, sigma, sigma_next):
    import torch
    supported = (torch.float32,torch.bfloat16,torch.float16)
    if sample.ndim != 2 or tuple(velocity.shape) != tuple(sample.shape):
        raise ValueError('Euler blend expects matching rank-two H3 tensors')
    if not sample.is_cuda or velocity.device != sample.device:
        raise ValueError('Euler blend inputs must share a device')
    if sample.dtype not in supported or velocity.dtype not in supported:
        raise ValueError('Unsupported Euler blend dtype')
    if velocity.dtype != sample.dtype and torch.float32 not in (velocity.dtype,sample.dtype):
        raise ValueError('Mixed precision requires a float32 sample or velocity')
    def scalar(value):
        result = torch.as_tensor(value,device=sample.device,dtype=torch.float32)
        if result.ndim != 0:
            raise ValueError('Euler blend requires scalar schedule entries')
        return result
    output=torch.empty_like(sample)
    with torch.cuda.device(sample.device):
        kernel()(velocity,scalar(timestep),sample,scalar(sigma),scalar(sigma_next),output)
    return output
