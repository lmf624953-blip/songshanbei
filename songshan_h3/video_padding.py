"""NineToothed causal temporal zero-pad and spatial reflection-pad candidate."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input, spatial, temporal, output):
    arranged=output.flatten().tile((512,))
    source=input.tile(input.shape).flatten().expand(arranged.shape)
    return source,spatial,temporal,arranged


def application(input, spatial, temporal, output):
    n=output.offsets(-5)
    c=output.offsets(-4)
    t=output.offsets(-3)-temporal
    h=output.offsets(-2)-spatial
    w=output.offsets(-1)-spatial
    height=input.source.shape[-2]
    width=input.source.shape[-1]
    reflected_h=ntl.where(h<0,-h,ntl.where(h>=height,2*height-2-h,h))
    reflected_w=ntl.where(w<0,-w,ntl.where(w>=width,2*width-2-w,w))
    # Clamps also make every masked tile-tail pointer a valid source address.
    reflected_h=ntl.minimum(ntl.maximum(reflected_h,0),height-1)
    reflected_w=ntl.minimum(ntl.maximum(reflected_w,0),width-1)
    source_t=ntl.minimum(ntl.maximum(t,0),input.source.shape[-3]-1)
    offset=(n*input.source.stride(0)+c*input.source.stride(1)+source_t*input.source.stride(2)
            +reflected_h*input.source.stride(3)+reflected_w*input.source.stride(4))
    loaded=ntl.load(input.data_ptr()+offset)
    output=ntl.where(t>=0,loaded,0)


@cache
def kernel(shape,spatial,temporal):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    output_shape=(*shape[:2],shape[2]+temporal,shape[3]+2*spatial,shape[4]+2*spatial)
    return nt.make(arrangement,application,
                   (nt.Tensor(shape=shape),nt.Tensor(0,constexpr=True,value=spatial),
                    nt.Tensor(0,constexpr=True,value=temporal),nt.Tensor(shape=output_shape)),
                   backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)


def pad_video(input,spatial=0,temporal=0):
    import torch
    if input.ndim!=5 or not input.is_cuda:
        raise ValueError('Video padding expects NCTHW device data')
    if spatial<0 or temporal<0 or spatial>=min(input.shape[-2:]):
        raise ValueError('Reflection pad must be smaller than the source height/width')
    shape=tuple(input.shape)
    output=torch.empty((*shape[:2],shape[2]+temporal,shape[3]+2*spatial,shape[4]+2*spatial),
                       dtype=input.dtype,device=input.device)
    with torch.cuda.device(input.device):
        kernel(shape,spatial,temporal)(input,spatial,temporal,output)
    return output
