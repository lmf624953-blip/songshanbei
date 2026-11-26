"""Rejected device-branch prototype: combined output layout failed numeric checks.

This file preserves the unsuccessful expression for inspection. It is never
imported by normal inference or by the accepted host-flag experiment.

All input/output activation and weight dtypes remain unchanged. One NineToothed
pass converts V and marks each KV tile; tiles outside FP16 range keep the
original BF16 P@V computation. This module is not a default inference policy.
"""
from functools import cache,partial
import ninetoothed as nt
import ninetoothed.language as ntl
from songshan_h3.attention_kernel import definition
from songshan_h3.attention_variants import arrangement as attention_arrangement


def conversion_arrangement(input,half,unsafe):
    source=input.tile((1,1,64,128))
    converted=half.tile((1,1,64,128))
    flags=unsafe.tile((1,1,1,1))
    for tensor in (source,converted):tensor.dtype=tensor.dtype.squeeze((0,1))
    flags.dtype=flags.dtype.squeeze((0,1,2,3))
    return source,converted,flags


def conversion_application(input,half,unsafe):
    peak=ntl.max(ntl.max(ntl.abs(input.to(ntl.float32)),0),0)
    unsafe=ntl.where(peak<=65504.0,0,1)
    half=input


def arrangement(query,key,value,is_causal,scale,output,half,unsafe):
    q,k,v,causal,factor,out=attention_arrangement(query,key,value,is_causal,scale,output,
        block_m=64,block_n=64,head_tile=128)
    converted=(half.tile((1,1,64,128)).tile((1,1,-1,-1))
               .expand((-1,-1,q.shape[-2],-1)))
    converted.dtype=converted.dtype.squeeze((0,1,3))
    converted.dtype.dtype=converted.dtype.dtype.squeeze((0,1))
    flags=(unsafe.tile((1,1,1,1)).tile((1,1,-1,-1))
           .expand((-1,-1,q.shape[-2],-1)))
    flags.dtype=flags.dtype.squeeze((0,1,3))
    flags.dtype.dtype=flags.dtype.dtype.squeeze((0,1,2,3))
    return q,k,v,causal,factor,out,converted,flags


def application(query,key,value,is_causal,scale,output,half,unsafe):
    for i in range(query.shape[0]):
        query_i=query[i]
        factor=(1.4426950408889634*scale).to(ntl.float32)
        accumulator=ntl.zeros((query_i.shape[-2],query_i.shape[-1]),dtype=ntl.float32)
        denominator=ntl.full((query_i.shape[-2],),1,dtype=ntl.float32)
        maximum=ntl.full((query_i.shape[-2],),float('-inf'),dtype=ntl.float32)
        for j in range(key.shape[0]):
            scores=ntl.dot(query_i,ntl.trans(key[j]))*factor
            scores=ntl.where(key[j].offsets(-2)<key.source.shape[-2],scores,float('-inf'))
            if is_causal:
                scores=ntl.where(query[i].offsets(-2)[:,None]+key.source.shape[-2]
                    -query.source.shape[-2]>=key[j].offsets(-2)[None,:],scores,float('-inf'))
            next_maximum=ntl.maximum(maximum,ntl.max(scores,1))
            probabilities=ntl.exp2(scores-next_maximum[:,None])
            alpha=ntl.exp2(maximum-next_maximum)
            product=ntl.zeros((query_i.shape[-2],query_i.shape[-1]),dtype=ntl.float32)
            if unsafe[j]!=0:
                product=ntl.dot(probabilities.to(value[j].dtype),value[j])
            else:
                product=ntl.dot(probabilities.to(half[j].dtype),half[j])
            accumulator=accumulator*alpha[:,None]+product
            maximum=next_maximum
            denominator=denominator*alpha+ntl.sum(probabilities,1)
        output[i]=accumulator/denominator[:,None]


@cache
def conversion_kernel():
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(conversion_arrangement,conversion_application,
        (nt.Tensor(shape=(None,None,None,128),other=0),
         nt.Tensor(shape=(None,None,None,128)),nt.Tensor(shape=(None,None,None,1),dtype=nt.int32)),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)


@cache
def kernel():
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    tensors=(*definition(head_dim=128)[2],nt.Tensor(shape=(None,None,None,128),dtype=nt.float16),
             nt.Tensor(shape=(None,None,None,1),dtype=nt.int32))
    return nt.make(arrangement,application,tensors,backend='triton',platform='hygon-bw1000',
        num_warps=4,num_stages=1,max_num_configs=1,kpack=2)


def launch(query,key,value,is_causal,scale,output):
    import torch
    if (query.shape[-1]!=128 or value.dtype!=torch.bfloat16 or key.dtype!=query.dtype
            or query.dtype!=value.dtype or query.shape[:2]!=key.shape[:2]
            or key.shape!=value.shape or output.shape!=query.shape or output.dtype!=query.dtype
            or not query.is_cuda or any(t.device!=query.device for t in (key,value,output))):
        raise ValueError('Preconverted attention experiment requires equal-head BF16 128-wide tensors')
    half=torch.empty(value.shape,device=value.device,dtype=torch.float16)
    flags=torch.empty((*value.shape[:2],(value.shape[-2]+63)//64,1),device=value.device,dtype=torch.int32)
    with torch.cuda.device(query.device):
        conversion_kernel()(value,half,flags)
        kernel()(query,key,value,is_causal,scale,output,half,flags)
