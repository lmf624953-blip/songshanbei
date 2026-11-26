"""NineToothed projection and FP32 normalization primitives for VAE migration."""
import copy
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl
from ntops.kernels import mm


def linear_arrangement(input,weight,bias,has_bias,separate_bias,output):
    layout=partial(mm.arrangement,block_size_m=32,block_size_n=64,block_size_k=32)
    transposed=weight.permute((1,0))
    expanded=bias[None,:].expand((output.shape[0],-1))
    precision=nt.Tensor(0,constexpr=True,value=2)
    _,_,bias_tile,_=layout(copy.deepcopy(input),copy.deepcopy(transposed),expanded,copy.deepcopy(precision))
    source,matrix,result,_=layout(input,transposed,output,precision)
    return source,matrix,bias_tile,has_bias,separate_bias,result


def linear_application(input,weight,bias,has_bias,separate_bias,output):
    accumulator=ntl.zeros(output.shape,dtype=ntl.float32)
    for k in range(input.shape[0]):
        accumulator+=ntl.dot(input[k],weight[k],input_precision='ieee')
    if has_bias:
        if separate_bias:
            # Torch's noncontiguous batched linear uses matmul followed by
            # bias addition, with a compute-dtype rounding boundary between.
            accumulator=accumulator.to(input.dtype).to(ntl.float32)
        accumulator+=bias.to(ntl.float32)
    output=accumulator


@cache
def linear_kernel(in_features,out_features,has_bias,separate_bias):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(linear_arrangement,linear_application,
        (nt.Tensor(shape=(None,in_features)),nt.Tensor(shape=(out_features,in_features)),
         nt.Tensor(shape=(out_features,)),nt.Tensor(0,constexpr=True,value=has_bias),
         nt.Tensor(0,constexpr=True,value=separate_bias),
         nt.Tensor(shape=(None,out_features))),backend='triton',platform='hygon-bw1000',
        num_warps=4,num_stages=1,max_num_configs=1,kpack=2)


def linear(input,weight,bias=None):
    import torch
    if (input.ndim<2 or weight.ndim!=2 or input.shape[-1]!=weight.shape[1]
            or input.dtype not in (torch.float32,torch.bfloat16,torch.float16)
            or not input.is_cuda or weight.device!=input.device or weight.dtype!=input.dtype):
        raise ValueError('VAE linear expects compatible FP32/BF16/FP16 device tensors')
    has_bias=bias is not None
    if bias is None:
        bias=torch.empty(weight.shape[0],device=input.device,dtype=input.dtype)
    if bias.shape!=(weight.shape[0],) or bias.device!=input.device or bias.dtype!=input.dtype:
        raise ValueError('VAE linear bias shape, dtype or device differs')
    output=torch.empty((*input.shape[:-1],weight.shape[0]),device=input.device,dtype=input.dtype)
    separate_bias=input.ndim!=2 and not input.is_contiguous()
    with torch.cuda.device(input.device):
        linear_kernel(weight.shape[1],weight.shape[0],has_bias,separate_bias)(
            input.reshape(-1,input.shape[-1]),weight,bias,has_bias,separate_bias,output.view(-1,weight.shape[0]))
    return output


def norm_arrangement(input,weight,bias,epsilon,layer_norm,has_bias,has_weight,output,*,block):
    source=input.tile((1,block))
    result=output.tile((1,block))
    weights=weight[None,:].expand((input.shape[0],-1)).tile((1,block))
    biases=bias[None,:].expand((input.shape[0],-1)).tile((1,block))
    for tensor in (source,result,weights,biases):
        tensor.dtype=tensor.dtype.squeeze(0)
    return source,weights,biases,epsilon,layer_norm,has_bias,has_weight,result


def norm_application(input,weight,bias,epsilon,layer_norm,has_bias,has_weight,output):
    values=input.to(ntl.float32)
    width=input.source.shape[-1]
    if layer_norm:
        mean=ntl.sum(values,0)/width
        values=ntl.where(input.offsets(-1)<width,values-mean,0)
    inverse=ntl.rsqrt(ntl.sum(values*values,0)/width+epsilon)
    normalized=values*inverse
    if has_weight:
        normalized=normalized*weight.to(ntl.float32)
    if has_bias:
        normalized+=bias.to(ntl.float32)
    output=normalized


@cache
def norm_kernel(width,layer_norm,has_bias,has_weight):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(norm_arrangement,block=1 << (width-1).bit_length()),norm_application,
        (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(width,)),nt.Tensor(shape=(width,)),
         nt.Tensor(0,dtype=nt.float32),nt.Tensor(0,constexpr=True,value=layer_norm),
         nt.Tensor(0,constexpr=True,value=has_bias),nt.Tensor(0,constexpr=True,value=has_weight),
         nt.Tensor(shape=(None,width))),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)


def norm_fp32(input,weight=None,bias=None,epsilon=1e-5,*,layer_norm=False):
    import torch
    has_weight=weight is not None
    if weight is None:
        weight=torch.empty(input.shape[-1],device=input.device,dtype=torch.float32)
    if (input.ndim<2 or input.dtype!=torch.float32 or not input.is_cuda
            or weight.shape!=(input.shape[-1],) or weight.device!=input.device
            or weight.dtype not in (torch.float32,torch.bfloat16,torch.float16)):
        raise ValueError('VAE norm expects FP32 activations and compatible affine weights')
    has_bias=bias is not None
    if bias is None:
        bias=torch.empty_like(weight)
    if bias.shape!=weight.shape or bias.device!=input.device or bias.dtype!=weight.dtype:
        raise ValueError('VAE normalization bias shape, dtype or device differs')
    output=torch.empty_like(input,memory_format=torch.contiguous_format)
    with torch.cuda.device(input.device):
        norm_kernel(input.shape[-1],layer_norm,has_bias,has_weight)(input.reshape(-1,input.shape[-1]),
            weight,bias,float(epsilon),layer_norm,has_bias,has_weight,output.view(-1,input.shape[-1]))
    return output
