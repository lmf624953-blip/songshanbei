"""NineToothed RMS/AdaLN candidate reading the small modulation table directly.

The original BF16 rounding boundaries are retained. This avoids materializing
the sequence-by-six-hidden-width modulation tensor in the H3 denoiser.
The candidate is not connected to native inference yet.
"""
from functools import cache, partial

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input, weight, modulation, indices, epsilon, component, output, *, block):
    arranged=input.tile((1,block))
    result=output.tile((1,block))
    weights=weight[None,:].expand((input.shape[0],-1)).tile((1,block))
    index=indices[:,None].tile((1,1))
    index.dtype=index.dtype.squeeze((0,1))
    table=modulation.tile(modulation.shape).expand(arranged.shape)
    for tensor in (arranged,weights,result):
        tensor.dtype=tensor.dtype.squeeze(0)
    return arranged,weights,table,index,epsilon,component,result


def application(input, weight, modulation, indices, epsilon, component, output):
    values=input.to(ntl.float32)
    width=input.source.shape[-1]
    inverse=ntl.rsqrt(ntl.sum(values*values,0)/width+epsilon)
    normalized=(values*inverse*weight.to(ntl.float32)).to(input.dtype)
    channels=ntl.minimum(input.offsets(-1),width-1)
    base=indices.to(ntl.int32)*modulation.source.stride(0)
    shift=ntl.load(modulation.data_ptr()+base+(component*width+channels)*modulation.source.stride(1))
    scale=ntl.load(modulation.data_ptr()+base+((component+1)*width+channels)*modulation.source.stride(1))
    scaled=(normalized*scale).to(input.dtype)
    unshifted=(normalized+scaled).to(input.dtype)
    output=(unshifted+shift).to(input.dtype)


@cache
def kernel(width,table_rows,table_width,component):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    block=1 << (width-1).bit_length()
    return nt.make(partial(arrangement,block=block),application,
                   (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(width,)),
                    nt.Tensor(shape=(table_rows,table_width)),nt.Tensor(1),
                    nt.Tensor(0,dtype=nt.float32),nt.Tensor(0,constexpr=True,value=component),
                    nt.Tensor(shape=(None,width))),backend='triton',platform='hygon-bw1000',
                   num_warps=4,num_stages=1,max_num_configs=1,enable_fp_fusion=False)


def rms_adaln(input,weight,modulation,indices,epsilon=1e-5,component=0):
    import torch
    if input.ndim!=2 or weight.shape!=(input.shape[1],) or indices.shape!=(input.shape[0],):
        raise ValueError('RMS/AdaLN input shapes differ')
    if modulation.ndim!=2 or modulation.shape[1]!=6*input.shape[1] or component not in (0,3):
        raise ValueError('RMS/AdaLN requires a six-way modulation table and attention/MLP component')
    if (input.dtype not in (torch.bfloat16,torch.float16) or not input.is_cuda
            or any(t.device!=input.device for t in (weight,modulation,indices))
            or weight.dtype!=input.dtype or modulation.dtype!=input.dtype
            or indices.dtype not in (torch.int32,torch.int64)):
        raise ValueError('RMS/AdaLN dtypes or devices differ')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        kernel(input.shape[1],*modulation.shape,component)(
            input,weight,modulation,indices,float(epsilon),component,output)
    return output
