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
