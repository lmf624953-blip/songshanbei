"""NineToothed positional and pointwise calculations in the video decoder."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def rotary_arrangement(theta,frames,height,width,output):
    return theta,frames,height,width,output.flatten().tile((512,))


def rotary_application(theta,frames,height,width,output):
    sequence=output.offsets(-3)
    half=output.source.shape[-1]//2
    frequencies=half//3
    channel=output.offsets(-1)%half
    axis=channel//frequencies
    frequency=channel%frequencies
    t=sequence//(height*width)
    h=(sequence//width)%height
    w=sequence%width
    position=ntl.where(axis==0,2.0*((t.to(ntl.float32)+0.5)/frames)-1.0,
        ntl.where(axis==1,2.0*((h.to(ntl.float32)+0.5)/height)-1.0,
                  2.0*((w.to(ntl.float32)+0.5)/width)-1.0))
    position=ntl.where(sequence<frames*height*width,position,0)
    inverse=1.0/(theta**(frequency.to(ntl.float32)/frequencies))
    angle=(6.283185307179586*position)*inverse
    output=ntl.where(output.offsets(-5)==0,ntl.cos(angle),ntl.sin(angle))


def rope_arrangement(input,trig,output):
    source=input.flatten().tile((512,))
    palette=trig.tile(trig.shape).flatten().expand(source.shape)
    return source,palette,output.flatten().tile((512,))


def rope_application(input,trig,output):
    batch=ntl.minimum(input.offsets(-4),input.source.shape[0]-1)
    sequence=input.offsets(-3)
    head=input.offsets(-2)
    channel=input.offsets(-1)
    rotary=trig.source.shape[-1]
    half=rotary//2
    other_channel=ntl.where(channel<half,channel+half,channel-half)
    offset=(batch*input.source.stride(0)+sequence*input.source.stride(1)
            +head*input.source.stride(2)+other_channel*input.source.stride(3))
    other=ntl.load(input.data_ptr()+offset)
    rotated=ntl.where(channel<half,-other,other).to(input.dtype)
    coord=ntl.minimum(channel,rotary-1)
    angle_offset=batch*trig.source.stride(1)+sequence*trig.source.stride(2)+coord*trig.source.stride(4)
    cosine=ntl.load(trig.data_ptr()+angle_offset).to(input.dtype)
    sine=ntl.load(trig.data_ptr()+trig.source.stride(0)+angle_offset).to(input.dtype)
    direct=(input*cosine).to(input.dtype)
    shifted=(rotated*sine).to(input.dtype)
    output=ntl.where(channel<rotary,(direct+shifted).to(input.dtype),input)


def residual_arrangement(input,update,scale,output):
    source=input.flatten().tile((512,))
    palette=scale.tile(scale.shape).expand(source.shape)
    return source,update.flatten().tile((512,)),palette,output.flatten().tile((512,))


def residual_application(input,update,scale,output):
    channel=ntl.minimum(input.offsets(-1),input.source.shape[-1]-1)
    coefficient=ntl.load(scale.data_ptr()+channel*scale.source.stride(0))
    product=(update.to(ntl.float32)*coefficient).to(ntl.float32)
    output=input.to(ntl.float32)+product


def swiglu_arrangement(up,gate,output):
    return tuple(tensor.flatten().tile((512,)) for tensor in (up,gate,output))


def swiglu_application(up,gate,output):
    value=gate.to(ntl.float32)
    activated=(value/(1.0+ntl.exp(-value))).to(gate.dtype)
    output=(up*activated).to(up.dtype)


def zero_arrangement(output):
    return (output.flatten().tile((512,)),)


def zero_application(output):
    output=0


def options():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return dict(backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                max_num_configs=1,enable_fp_fusion=False)


@cache
def rotary_kernel(frames,height,width,registers,rotary_dim):
    return nt.make(rotary_arrangement,rotary_application,
        (nt.Tensor(0,dtype=nt.float32),nt.Tensor(0,constexpr=True,value=frames),
         nt.Tensor(0,constexpr=True,value=height),nt.Tensor(0,constexpr=True,value=width),
         nt.Tensor(shape=(2,None,frames*height*width+registers+1,1,rotary_dim))),**options())


@cache
def pointwise_kernels():
    return dict(
        rope=nt.make(rope_arrangement,rope_application,(nt.Tensor(4),nt.Tensor(5),nt.Tensor(4)),**options()),
        residual=nt.make(residual_arrangement,residual_application,
                        (nt.Tensor(3),nt.Tensor(3),nt.Tensor(1),nt.Tensor(3)),**options()),
        swiglu=nt.make(swiglu_arrangement,swiglu_application,(nt.Tensor(3),nt.Tensor(3),nt.Tensor(3)),**options()),
        zero=nt.make(zero_arrangement,zero_application,(nt.Tensor(3),),**options()))


def rotary_cache(batch,frames,height,width,registers,rotary_dim,theta,device):
    import torch
    if min(batch,frames,height,width,rotary_dim)<1 or rotary_dim%6:
        raise ValueError('Invalid video decoder rotary geometry')
    output=torch.empty((2,batch,frames*height*width+registers+1,1,rotary_dim),device=device,dtype=torch.float32)
    with torch.cuda.device(device):
        rotary_kernel(frames,height,width,registers,rotary_dim)(float(theta),frames,height,width,output)
    return output


def apply_rotary(input,trig):
    import torch
    if (input.ndim!=4 or trig.ndim!=5 or input.dtype not in (torch.bfloat16,torch.float16)
            or input.device!=trig.device or not input.is_cuda or trig.shape[:3]!=(2,*input.shape[:2])
            or trig.shape[3]!=1 or trig.shape[-1]%2 or trig.shape[-1]>input.shape[-1]):
        raise ValueError('Video rotary input/cache shapes or dtypes differ')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        pointwise_kernels()['rope'](input,trig,output)
    return output


def scaled_residual(input,update,scale):
    import torch
    if (input.ndim!=3 or input.shape!=update.shape or scale.shape!=(input.shape[-1],)
            or input.dtype not in (torch.float32,torch.bfloat16,torch.float16)
            or scale.dtype!=torch.float32 or not input.is_cuda
            or input.device!=update.device or input.device!=scale.device):
        raise ValueError('Video residual requires FP32 stream/scale and matching update')
    output=torch.empty_like(input,dtype=torch.float32)
    with torch.cuda.device(input.device):
        pointwise_kernels()['residual'](input,update,scale,output)
    return output


def swiglu(up,gate):
    import torch
    if (up.ndim!=3 or up.shape!=gate.shape or up.dtype!=gate.dtype or up.device!=gate.device
            or not up.is_cuda or up.dtype not in (torch.bfloat16,torch.float16)):
        raise ValueError('Video SwiGLU requires matching BF16/FP16 tensors')
    output=torch.empty_like(up)
    with torch.cuda.device(up.device):
        pointwise_kernels()['swiglu'](up,gate,output)
    return output


def zeros_like(input):
    import torch
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        pointwise_kernels()['zero'](output)
    return output
