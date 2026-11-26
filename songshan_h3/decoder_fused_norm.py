"""Branch-free vector decoder normalization with fused activation conversion."""
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input,weight,epsilon,output,*,block):
    source=input.tile((4,block))
    result=output.tile((4,block))
    weights=weight[None,:].expand((input.shape[0],-1)).tile((4,block))
    return source,weights,epsilon,result


def affine_application(input,weight,epsilon,output):
    values=input.to(ntl.float32)
    inverse=ntl.rsqrt(ntl.sum(values*values,1)/input.source.shape[-1]+epsilon)
    output=values*inverse[:,None]*weight.to(ntl.float32)


def plain_application(input,weight,epsilon,output):
    values=input.to(ntl.float32)
    inverse=ntl.rsqrt(ntl.sum(values*values,1)/input.source.shape[-1]+epsilon)
    output=values*inverse[:,None]


@cache
def kernel(width,affine):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(arrangement,block=1 << (width-1).bit_length()),
        affine_application if affine else plain_application,
        (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(width,)),nt.Tensor(0,dtype=nt.float32),
         nt.Tensor(shape=(None,width))),backend='triton',platform='hygon-bw1000',num_warps=4,
        num_stages=1,max_num_configs=1)


def rms_to(input,weight,epsilon,dtype):
    import torch
    if (not input.is_cuda or input.ndim<2 or input.dtype not in (torch.bfloat16,torch.float32)
            or dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('Decoder fused RMS supports BF16/FP32 activation input/output')
    width=input.shape[-1]
    affine=weight is not None
    if weight is None:
        weight=torch.empty(width,device=input.device,dtype=torch.float32)
    if weight.shape!=(width,) or weight.device!=input.device or weight.dtype!=torch.float32:
        raise ValueError('Decoder fused RMS affine parameters must stay FP32')
    output=torch.empty(input.shape,device=input.device,dtype=dtype)
    with torch.cuda.device(input.device):
        kernel(width,affine)(input.reshape(-1,width),weight,float(epsilon),output.view(-1,width))
    return output


def layer_arrangement(input,weight,bias,epsilon,output,*,block):
    source,weights,epsilon,result=arrangement(input,weight,epsilon,output,block=block)
    biases=bias[None,:].expand((input.shape[0],-1)).tile((4,block))
    return source,weights,biases,epsilon,result


def layer_affine_application(input,weight,bias,epsilon,output):
    values=input.to(ntl.float32)
    width=input.source.shape[-1]
    mean=ntl.sum(values,1)/width
    centered=values-mean[:,None]
    inverse=ntl.rsqrt(ntl.sum(centered*centered,1)/width+epsilon)
    output=centered*inverse[:,None]*weight.to(ntl.float32)+bias.to(ntl.float32)


def layer_plain_application(input,weight,bias,epsilon,output):
    values=input.to(ntl.float32)
    width=input.source.shape[-1]
    mean=ntl.sum(values,1)/width
    centered=values-mean[:,None]
    inverse=ntl.rsqrt(ntl.sum(centered*centered,1)/width+epsilon)
    output=centered*inverse[:,None]


@cache
def layer_kernel(width,affine):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(layer_arrangement,block=1 << (width-1).bit_length()),
        layer_affine_application if affine else layer_plain_application,
        (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(width,)),nt.Tensor(shape=(width,)),
         nt.Tensor(0,dtype=nt.float32),nt.Tensor(shape=(None,width))),backend='triton',
        platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1,enable_fp_fusion=False)


def layer_to(input,weight,bias,epsilon,dtype):
    import torch
    if (not input.is_cuda or input.ndim<2 or input.dtype not in (torch.bfloat16,torch.float32)
            or dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('Decoder fused layer norm supports BF16/FP32 activation input/output')
    width=input.shape[-1]
    if width & (width-1):
        # This adapter is used by the 2048-wide released decoder. Padded layer
        # norm needs a separate centered-statistics layout, not padded zeros.
        raise ValueError('Fused decoder layer norm requires a power-of-two width')
    affine=weight is not None
    if affine!=(bias is not None):
        raise ValueError('Decoder affine layer norm requires both weight and bias')
    if not affine:
        weight=torch.empty(width,device=input.device,dtype=torch.float32)
        bias=torch.empty_like(weight)
    if any(t.shape!=(width,) or t.device!=input.device or t.dtype!=torch.float32 for t in (weight,bias)):
        raise ValueError('Decoder fused layer norm affine parameters must stay FP32')
    output=torch.empty(input.shape,device=input.device,dtype=dtype)
    with torch.cuda.device(input.device):
        layer_kernel(width,affine)(input.reshape(-1,width),weight,bias,float(epsilon),output.view(-1,width))
    return output
