"""NineToothed VAE projection layouts for measured matrix configurations."""
import copy
from functools import cache,partial

import ninetoothed as nt
from ntops.kernels import mm
from .vae_kernels import linear_application


def arrangement(input,weight,bias,has_bias,separate_bias,output,*,block_m,block_n,block_k):
    layout=partial(mm.arrangement,block_size_m=block_m,block_size_n=block_n,block_size_k=block_k)
    matrix=weight.permute((1,0))
    expanded=bias[None,:].expand((output.shape[0],-1))
    precision=nt.Tensor(0,constexpr=True,value=2)
    _,_,bias_tile,_=layout(copy.deepcopy(input),copy.deepcopy(matrix),expanded,copy.deepcopy(precision))
    source,matrix,result,_=layout(input,matrix,output,precision)
    return source,matrix,bias_tile,has_bias,separate_bias,result


@cache
def kernel(inputs,outputs,has_bias,separate_bias,block_m,block_n,block_k,warps,stages):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(arrangement,block_m=block_m,block_n=block_n,block_k=block_k),linear_application,
        (nt.Tensor(shape=(None,inputs)),nt.Tensor(shape=(outputs,inputs)),nt.Tensor(shape=(outputs,)),
         nt.Tensor(0,constexpr=True,value=has_bias),nt.Tensor(0,constexpr=True,value=separate_bias),
         nt.Tensor(shape=(None,outputs))),backend='triton',platform='hygon-bw1000',num_warps=warps,
         num_stages=stages,max_num_configs=1,kpack=2)


def linear(input,weight,bias=None):
    """Use measured layouts for large decoder BF16 projections; retain small cases."""
    import torch
    from .vae_kernels import linear as original
    rows=input.numel()//input.shape[-1]
    inputs,outputs=weight.shape[1],weight.shape[0]
    if (input.dtype!=torch.bfloat16 or rows<1024
            or (inputs,outputs) not in ((2048,2048),(2048,16384),(8192,2048))):
        return original(input,weight,bias)
    if not input.is_cuda or weight.device!=input.device or weight.dtype!=input.dtype:
        raise ValueError('Tuned decoder projection tensors differ in device or dtype')
    has_bias=bias is not None
    if bias is None:
        bias=torch.empty(outputs,device=input.device,dtype=input.dtype)
    if bias.shape!=(outputs,) or bias.device!=input.device or bias.dtype!=input.dtype:
        raise ValueError('Tuned decoder projection bias differs')
    separate_bias=input.ndim!=2 and not input.is_contiguous()
    layout=(64,128,64,4,2) if inputs==8192 else (128,128,32,8,2)
    output=torch.empty((*input.shape[:-1],outputs),device=input.device,dtype=input.dtype)
    with torch.cuda.device(input.device):
        kernel(inputs,outputs,has_bias,separate_bias,*layout)(
            input.reshape(-1,inputs),weight,bias,has_bias,separate_bias,output.view(-1,outputs))
    return output
