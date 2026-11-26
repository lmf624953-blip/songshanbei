"""NineToothed FP32 SiLU and residual addition for the video encoder."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def unary_arrangement(input,output):
    return input.flatten().tile((512,)),output.flatten().tile((512,))


def silu_application(input,output):
    output=input/(1.0+ntl.exp(-input))


def binary_arrangement(left,right,output):
    return left.flatten().tile((512,)),right.flatten().tile((512,)),output.flatten().tile((512,))


def add_application(left,right,output):
    output=left+right


@cache
def kernels():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    options=dict(backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)
    return (nt.make(unary_arrangement,silu_application,(nt.Tensor(5),nt.Tensor(5)),**options),
            nt.make(binary_arrangement,add_application,(nt.Tensor(5),nt.Tensor(5),nt.Tensor(5)),**options))


def silu(input):
    import torch
    if not input.is_cuda or input.dtype!=torch.float32 or input.ndim!=5:
        raise ValueError('Video encoder SiLU requires FP32 NCTHW device input')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        kernels()[0](input,output)
    return output


def add(left,right):
    import torch
    if (left.shape!=right.shape or left.dtype!=torch.float32 or right.dtype!=left.dtype
            or not left.is_cuda or right.device!=left.device or left.ndim!=5):
        raise ValueError('Video encoder residual requires matching FP32 NCTHW device inputs')
    output=torch.empty_like(left)
    with torch.cuda.device(left.device):
        kernels()[1](left,right,output)
    return output
