"""Fuse the decoder's non-affine head RMS and rotary with BF16 boundaries."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input,trig,epsilon,output):
    source=input.flatten().tile((64,))
    palette=trig.tile(trig.shape).flatten().expand(source.shape)
    return source,palette,epsilon,output.flatten().tile((64,))


def application(input,trig,epsilon,output):
    values=input.to(ntl.float32)
    inverse=ntl.rsqrt(ntl.sum(values*values,0)/64.0+epsilon)
    normalized=(values*inverse).to(input.dtype)
    batch=ntl.minimum(input.offsets(-4),input.source.shape[0]-1)
    sequence=input.offsets(-3)
    head=input.offsets(-2)
    channel=input.offsets(-1)
    rotary=trig.source.shape[-1]
    half=rotary//2
    other_channel=ntl.where(channel<half,channel+half,channel-half)
    offset=(batch*input.source.stride(0)+sequence*input.source.stride(1)
            +head*input.source.stride(2)+other_channel*input.source.stride(3))
    other=(ntl.load(input.data_ptr()+offset).to(ntl.float32)*inverse).to(input.dtype)
    rotated=ntl.where(channel<half,-other,other).to(input.dtype)
    coord=ntl.minimum(channel,rotary-1)
    angle_offset=batch*trig.source.stride(1)+sequence*trig.source.stride(2)+coord*trig.source.stride(4)
    cosine=ntl.load(trig.data_ptr()+angle_offset).to(input.dtype)
    sine=ntl.load(trig.data_ptr()+trig.source.stride(0)+angle_offset).to(input.dtype)
    direct=(normalized*cosine).to(input.dtype)
    shifted=(rotated*sine).to(input.dtype)
    output=ntl.where(channel<rotary,(direct+shifted).to(input.dtype),normalized)


@cache
def kernel():
    from .video_decoder_kernels import options
    return nt.make(arrangement,application,
        (nt.Tensor(shape=(None,None,None,64)),nt.Tensor(5),nt.Tensor(0,dtype=nt.float32),
         nt.Tensor(shape=(None,None,None,64))),**options())


def norm_rotary(input,trig,epsilon):
    import torch
    if (not input.is_cuda or input.ndim!=4 or input.shape[-1]!=64 or input.dtype!=torch.bfloat16
            or trig.shape[:3]!=(2,*input.shape[:2]) or trig.shape[3]!=1
            or trig.shape[-1]%2 or not 0<trig.shape[-1]<=64 or trig.device!=input.device
            or trig.dtype!=torch.float32):
        raise ValueError('Fused decoder norm/RoPE requires BF16 64-wide heads and FP32 cache')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        kernel()(input,trig,float(epsilon),output)
    return output
