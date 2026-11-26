"""NineToothed FP32 frame group norm with parallel, anchored statistics."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def scalar_tiles(tensor):
    result=tensor.tile((1,)*tensor.ndim)
    result.dtype=result.dtype.squeeze(tuple(range(tensor.ndim)))
    return result


def partial_arrangement(input,statistics):
    source=input.tile((1,1024))
    source.dtype=source.dtype.squeeze(0)
    source=source.unsqueeze(0).expand((2,-1,-1))
    return source,scalar_tiles(statistics)


def partial_application(input,statistics):
    row=input.offsets(-2)
    anchor=ntl.load(input.data_ptr()+row*input.source.stride(0))
    delta=ntl.where(input.offsets(-1)<input.source.shape[-1],input.to(ntl.float32)-anchor,0)
    value=ntl.where(statistics.offsets(-3)==0,delta,delta*delta)
    statistics=ntl.sum(value,0)


def merge_arrangement(sums,squares,width,epsilon,output):
    block=1 << (sums.shape[-1]-1).bit_length()
    def arrange(source):
        result=source.tile((1,block))
        result.dtype=result.dtype.squeeze(0)
        return result.unsqueeze(0).expand((2,-1,-1))
    return arrange(sums),arrange(squares),width,epsilon,scalar_tiles(output)


def merge_application(sums,squares,width,epsilon,output):
    average=ntl.sum(sums,0)/width
    variance=ntl.maximum(ntl.sum(squares,0)/width-average*average,0)
    output=ntl.where(output.offsets(-3)==0,average,ntl.rsqrt(variance+epsilon))


def normalize_arrangement(input,mean,inverse,weight,bias,groups,spatial,output):
    source=input.tile((1,1024))
    result=output.tile((1,1024))
    means=mean.tile(mean.shape).expand(source.shape)
    inverses=inverse.tile(inverse.shape).expand(source.shape)
    for tensor in (source,result):
        tensor.dtype=tensor.dtype.squeeze(0)
    weights=weight.tile(weight.shape).expand(source.shape)
    biases=bias.tile(bias.shape).expand(source.shape)
    return source,means,inverses,weights,biases,groups,spatial,result


def normalize_application(input,mean,inverse,weight,bias,groups,spatial,output):
    width=input.source.shape[-1]
    group=input.offsets(-2)%groups
    within=ntl.minimum(input.offsets(-1)//spatial,width//spatial-1)
    channel=group*(width//spatial)+within
    scale=ntl.load(weight.data_ptr()+channel*weight.source.stride(0))
    shift=ntl.load(bias.data_ptr()+channel*bias.source.stride(0))
    anchor=ntl.load(input.data_ptr()+input.offsets(-2)*input.source.stride(0))
    row=input.offsets(-2)
    average=ntl.load(mean.data_ptr()+row*mean.source.stride(0))
    inv=ntl.load(inverse.data_ptr()+row*inverse.source.stride(0))
    output=(input.to(ntl.float32)-anchor-average)*inv*scale+shift


@cache
def kernels(groups,channels_per_group,spatial):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    width=channels_per_group*spatial
    chunks=(width+1023)//1024
    options=dict(backend='triton',platform='hygon-bw1000',num_warps=4,
                 num_stages=1,max_num_configs=1)
    partial=nt.make(partial_arrangement,partial_application,
        (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(2,None,chunks))),**options)
    merge=nt.make(merge_arrangement,merge_application,
        (nt.Tensor(shape=(None,chunks),other=0),nt.Tensor(shape=(None,chunks),other=0),
         nt.Tensor(0,constexpr=True,value=width),nt.Tensor(0,dtype=nt.float32),
         nt.Tensor(shape=(2,None,1))),**options)
    normalize=nt.make(normalize_arrangement,normalize_application,
        (nt.Tensor(shape=(None,width)),nt.Tensor(shape=(None,1)),nt.Tensor(shape=(None,1)),
         nt.Tensor(shape=(groups*channels_per_group,)),nt.Tensor(shape=(groups*channels_per_group,)),
         nt.Tensor(0,constexpr=True,value=groups),nt.Tensor(0,constexpr=True,value=spatial),
         nt.Tensor(shape=(None,width))),**options)
    return partial,merge,normalize


def frame_group_norm(input,weight,bias,groups,epsilon=1e-6):
    import torch
    if (input.ndim!=5 or not input.is_cuda or input.dtype!=torch.float32
            or groups<1 or input.shape[1]%groups or min(input.shape)<1
            or any(value.shape!=(input.shape[1],) or value.device!=input.device
                   or value.dtype!=torch.float32 for value in (weight,bias))):
        raise ValueError('Frame group norm requires compatible FP32 NCTHW and affine tensors')
    n,c,t,h,w=input.shape
    source=input.permute(0,2,1,3,4).reshape(n*t*groups,-1)
    output=torch.empty_like(source)
    chunks=(source.shape[1]+1023)//1024
    statistics=torch.empty((2,source.shape[0],chunks),device=input.device)
    merged=torch.empty((2,source.shape[0],1),device=input.device)
    with torch.cuda.device(input.device):
        partial,merge,normalize=kernels(groups,c//groups,h*w)
        partial(source,statistics)
        merge(statistics[0],statistics[1],source.shape[1],float(epsilon),merged)
        normalize(source,merged[0],merged[1],weight,bias,groups,h*w,output)
    return output.reshape(n,t,c,h,w).permute(0,2,1,3,4).contiguous()
