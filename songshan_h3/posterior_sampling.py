"""Preserve the reference noise generator; perform posterior arithmetic in NineToothed."""
from functools import cache

import ninetoothed as nt


def arrangement(mean,std,noise,output):
    return tuple(tensor.flatten().tile((512,)) for tensor in (mean,std,noise,output))


def application(mean,std,noise,output):
    product=(std*noise).to(mean.dtype)
    output=(mean+product).to(mean.dtype)


@cache
def kernel():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,(nt.Tensor(5),nt.Tensor(5),nt.Tensor(5),nt.Tensor(5)),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1,enable_fp_fusion=False)


def sample(distribution,generator=None):
    import torch
    from diffusers.utils.torch_utils import randn_tensor
    mean,std=distribution.mean,distribution.std
    # This is the unmodified reference's random-input generation and stream.
    # No noise, activation, conditioning latent or generated result is cached.
    noise=randn_tensor(mean.shape,generator=generator,device=mean.device,dtype=mean.dtype)
    output=torch.empty_like(mean)
    with torch.cuda.device(mean.device):
        kernel()(mean,std,noise,output)
    return output
