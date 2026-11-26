"""NineToothed activation dtype conversion; Torch only allocates and views."""
from functools import cache

import ninetoothed as nt


def arrangement(input,output):
    return input.tile((1024,)),output.tile((1024,))


def application(input,output):
    output=input


@cache
def kernel():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,(nt.Tensor(1),nt.Tensor(1)),backend='triton',
        platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)


def cast(input,dtype):
    import torch
    if input.dtype==dtype:
        return input
    if not input.is_cuda:
        raise ValueError('NineToothed activation cast requires device input')
    output=torch.empty(input.shape,dtype=dtype,device=input.device)
    with torch.cuda.device(input.device):
        kernel()(input.reshape(-1),output.view(-1))
    return output
