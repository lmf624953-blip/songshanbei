"""NineToothed gated projection with the released BF16 rounding boundaries."""
import copy
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl
from ntops.kernels import mm


def arrangement(input,up,gate,bias_up,bias_gate,has_bias,separate_bias,output,*,m,n,k):
    layout=partial(mm.arrangement,block_size_m=m,block_size_n=n,block_size_k=k)
    precision=nt.Tensor(0,constexpr=True,value=2)
    _,gate_tile,_,_=layout(copy.deepcopy(input),gate.permute((1,0)),copy.deepcopy(output),copy.deepcopy(precision))
    _,_,bu,_=layout(copy.deepcopy(input),copy.deepcopy(up.permute((1,0))),
        bias_up[None,:].expand((output.shape[0],-1)),copy.deepcopy(precision))
    _,_,bg,_=layout(copy.deepcopy(input),copy.deepcopy(up.permute((1,0))),
        bias_gate[None,:].expand((output.shape[0],-1)),copy.deepcopy(precision))
    source,up_tile,result,_=layout(input,up.permute((1,0)),output,precision)
    return source,up_tile,gate_tile,bu,bg,has_bias,separate_bias,result


def application(input,up,gate,bias_up,bias_gate,has_bias,separate_bias,output):
    value=ntl.zeros(output.shape,dtype=ntl.float32)
    gated=ntl.zeros(output.shape,dtype=ntl.float32)
    for k in range(input.shape[0]):
        value+=ntl.dot(input[k],up[k],input_precision='ieee')
        gated+=ntl.dot(input[k],gate[k],input_precision='ieee')
    if has_bias:
        if separate_bias:
            value=value.to(input.dtype).to(ntl.float32)
            gated=gated.to(input.dtype).to(ntl.float32)
        value+=bias_up.to(ntl.float32)
        gated+=bias_gate.to(ntl.float32)
    value=value.to(input.dtype)
    gated=gated.to(input.dtype).to(ntl.float32)
    activated=(gated/(1.0+ntl.exp(-gated))).to(input.dtype)
    output=(value*activated).to(input.dtype)


@cache
def kernel(inputs,outputs,has_bias,separate_bias,layout=(64,128,32,4,2)):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    m,n,k,warps,stages=layout
    return nt.make(partial(arrangement,m=m,n=n,k=k),application,
        (nt.Tensor(shape=(None,inputs)),nt.Tensor(shape=(outputs,inputs)),nt.Tensor(shape=(outputs,inputs)),
         nt.Tensor(shape=(outputs,)),nt.Tensor(shape=(outputs,)),nt.Tensor(0,constexpr=True,value=has_bias),
         nt.Tensor(0,constexpr=True,value=separate_bias),nt.Tensor(shape=(None,outputs))),
        backend='triton',platform='hygon-bw1000',num_warps=warps,num_stages=stages,max_num_configs=1,kpack=2,
        enable_fp_fusion=False)


def linear_swiglu(input,weight,bias=None,*,layout=(64,128,32,4,2)):
    import torch
    if (input.dtype!=torch.bfloat16 or not input.is_cuda or input.ndim<2 or weight.ndim!=2
            or weight.shape[1]!=input.shape[-1] or weight.shape[0]%2
            or weight.dtype!=input.dtype or weight.device!=input.device):
        raise ValueError('Fused SwiGLU projection expects compatible BF16 device tensors')
    outputs=weight.shape[0]//2
    has_bias=bias is not None
    if bias is None:
        bias=torch.empty(weight.shape[0],device=input.device,dtype=input.dtype)
    if bias.shape!=(2*outputs,) or bias.dtype!=input.dtype or bias.device!=input.device:
        raise ValueError('Fused SwiGLU bias differs')
    up,gate=weight.chunk(2,dim=0)
    bu,bg=bias.chunk(2)
    separate_bias=input.ndim!=2 and not input.is_contiguous()
    output=torch.empty((*input.shape[:-1],outputs),device=input.device,dtype=input.dtype)
    with torch.cuda.device(input.device):
        kernel(input.shape[-1],outputs,has_bias,separate_bias,layout)(input.reshape(-1,input.shape[-1]),
            up,gate,bu,bg,has_bias,separate_bias,output.view(-1,outputs))
    return output
