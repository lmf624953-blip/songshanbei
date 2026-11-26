"""NineToothed uint8 antialiased bicubic image resize.

Match Torch's CPU separable integer path: double coefficients, adaptive
fixed-point precision, horizontal then vertical uint8 rounding/clamping.
Coefficient construction and pixel arithmetic both run through NineToothed.
Adapted from PyTorch v2.9.0 aten/src/ATen/native/cpu/UpSampleKernel.cpp
and UpSample.h (BSD license; see THIRD_PARTY_NOTICES.txt).
"""
from functools import cache,partial
import math

import ninetoothed as nt
import ninetoothed.language as ntl


def weight_arrangement(source_size,output):
    return source_size,output.flatten().tile((256,))


def weight_application(source_size,output):
    scale=ntl.full(output.shape,source_size,dtype=ntl.float64)/output.source.shape[0]
    center=scale*(output.offsets(-2).to(ntl.float64)+0.5)
    support=2.0*ntl.maximum(scale,1.0)
    inverse=1.0/ntl.maximum(scale,1.0)
    first=ntl.maximum((center-support+0.5).to(ntl.int32),0)
    count=ntl.minimum((center+support+0.5).to(ntl.int32),source_size)-first
    count=ntl.minimum(ntl.maximum(count,0),output.source.shape[1])
    total=ntl.zeros(output.shape,dtype=ntl.float64)
    for tap in range(output.source.shape[1]):
        x=ntl.abs((tap+first-center+0.5)*inverse)
        inner=((1.5*x-2.5)*x)*x+1.0
        outer=((-0.5*x+2.5)*x-4.0)*x+2.0
        coefficient=ntl.where(x<1.0,inner,ntl.where(x<2.0,outer,0.0))
        total+=ntl.where(tap<count,coefficient,0.0)
    x=ntl.abs((output.offsets(-1)+first-center+0.5)*inverse)
    inner=((1.5*x-2.5)*x)*x+1.0
    outer=((-0.5*x+2.5)*x-4.0)*x+2.0
    coefficient=ntl.where(x<1.0,inner,ntl.where(x<2.0,outer,0.0))
    output=ntl.where(output.offsets(-1)<count,coefficient/total,0.0)


def max_arrangement(input,output):
    source=input.flatten().tile((1024,))
    result=output.tile((1,))
    result.dtype=result.dtype.squeeze(0)
    return source,result


def max_application(input,output):
    output=ntl.max(input,0)


def quant_arrangement(input,maxima,output,precision):
    source=input.flatten().tile((256,))
    maximum=maxima.tile((1 << (maxima.shape[0]-1).bit_length(),)).expand(source.shape)
    return source,maximum,output.flatten().tile((256,)),precision.flatten().tile((256,))


def quant_application(input,maxima,output,precision):
    maximum=ntl.max(maxima,0)
    bits=ntl.full((),22,dtype=ntl.int32)
    for index in range(22):
        next_value=(0.5+maximum*(1 << (index+1))).to(ntl.int32)
        bits=ntl.minimum(bits,ntl.where(next_value>=32768,index,22))
    value=input*(1 << bits)
    output=ntl.where(value<0.0,value-0.5,value+0.5).to(ntl.int16)
    precision=bits


def resize_arrangement(input,weights,precision,output,*,dimension):
    result=output.flatten().tile((256,))
    source=input.tile(input.shape).flatten().expand(result.shape)
    table=weights.tile(weights.shape).flatten().expand(result.shape)
    bits=precision.tile(precision.shape).flatten().expand(result.shape)
    return source,table,bits,result


def horizontal_application(input,weights,precision,output):
    n=ntl.minimum(output.offsets(-4),input.source.shape[0]-1)
    c=ntl.minimum(output.offsets(-3),input.source.shape[1]-1)
    h=ntl.minimum(output.offsets(-2),input.source.shape[2]-1)
    position=ntl.minimum(output.offsets(-1),output.source.shape[3]-1)
    scale=ntl.full(output.shape,input.source.shape[3],dtype=ntl.float64)/output.source.shape[3]
    center=scale*(position.to(ntl.float64)+0.5)
    first=ntl.maximum((center-2.0*ntl.maximum(scale,1.0)+0.5).to(ntl.int32),0)
    base=position*weights.source.stride(0)
    bits=ntl.load(precision.data_ptr()+base)
    acc=1 << (bits-1)
    for tap in range(weights.source.shape[1]):
        source_position=ntl.minimum(first+tap,input.source.shape[3]-1)
        value=ntl.load(input.data_ptr()+n*input.source.stride(0)+c*input.source.stride(1)
                       +h*input.source.stride(2)+source_position*input.source.stride(3)).to(ntl.int32)
        coefficient=ntl.load(weights.data_ptr()+base+tap).to(ntl.int32)
        acc+=value*coefficient
    output=ntl.minimum(ntl.maximum(acc >> bits,0),255)


def vertical_application(input,weights,precision,output):
    n=ntl.minimum(output.offsets(-4),input.source.shape[0]-1)
    c=ntl.minimum(output.offsets(-3),input.source.shape[1]-1)
    position=ntl.minimum(output.offsets(-2),output.source.shape[2]-1)
    w=ntl.minimum(output.offsets(-1),input.source.shape[3]-1)
    scale=ntl.full(output.shape,input.source.shape[2],dtype=ntl.float64)/output.source.shape[2]
    center=scale*(position.to(ntl.float64)+0.5)
    first=ntl.maximum((center-2.0*ntl.maximum(scale,1.0)+0.5).to(ntl.int32),0)
    base=position*weights.source.stride(0)
    bits=ntl.load(precision.data_ptr()+base)
    acc=1 << (bits-1)
    for tap in range(weights.source.shape[1]):
        source_position=ntl.minimum(first+tap,input.source.shape[2]-1)
        value=ntl.load(input.data_ptr()+n*input.source.stride(0)+c*input.source.stride(1)
                       +source_position*input.source.stride(2)+w*input.source.stride(3)).to(ntl.int32)
        coefficient=ntl.load(weights.data_ptr()+base+tap).to(ntl.int32)
        acc+=value*coefficient
    output=ntl.minimum(ntl.maximum(acc >> bits,0),255)


@cache
def kernels(dimension,source_size,target,span):
    from songshan_h3.pipeline_math import options
    shape=(target,span)
    maximum_shape=((target*span+1023)//1024,)
    return (
        nt.make(weight_arrangement,weight_application,
                (nt.Tensor(0,constexpr=True,value=source_size),nt.Tensor(shape=shape)),**options()),
        nt.make(max_arrangement,max_application,
                (nt.Tensor(shape=shape,other=0),nt.Tensor(shape=maximum_shape)),**options()),
        nt.make(quant_arrangement,quant_application,
                (nt.Tensor(shape=shape),nt.Tensor(shape=maximum_shape,other=0),
                 nt.Tensor(shape=shape),nt.Tensor(shape=shape)),**options()),
        nt.make(partial(resize_arrangement,dimension=dimension),
                horizontal_application if dimension==3 else vertical_application,
                (nt.Tensor(4),nt.Tensor(2),nt.Tensor(2),nt.Tensor(4)),**options()))


def resize_uint8(input,size):
    import torch
    if input.ndim!=4 or not input.is_cuda or input.dtype!=torch.uint8:
        raise ValueError('Expected uint8 NCHW device pixels')
    if len(size)!=2 or any(not isinstance(x,int) or x<1 for x in size):
        raise ValueError('Expected positive integer height/width')
    with torch.cuda.device(input.device):
        for dimension,target in ((3,size[1]),(2,size[0])):
            source_size=input.shape[dimension]
            if source_size==target:
                continue
            span=2*math.ceil(2*max(source_size/target,1.0))+1
            shape=(target,span)
            weights=torch.empty(shape,device=input.device,dtype=torch.float64)
            maxima=torch.empty((weights.numel()+1023)//1024,device=input.device,dtype=torch.float64)
            quantized=torch.empty(shape,device=input.device,dtype=torch.int16)
            precision=torch.empty(shape,device=input.device,dtype=torch.int32)
            build,reduce,quantize,resize=kernels(dimension,source_size,target,span)
            build(source_size,weights)
            reduce(weights,maxima)
            quantize(weights,maxima,quantized,precision)
            output_shape=list(input.shape)
            output_shape[dimension]=target
            output=torch.empty(output_shape,device=input.device,dtype=torch.uint8)
            resize(input,quantized,precision,output)
            input=output
    return input
