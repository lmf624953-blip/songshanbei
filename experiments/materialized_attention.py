"""Bounded-query exact attention experiment; all numerical kernels use NineToothed.

Unlike the production online kernel, this writes FP32 scores and BF16
probabilities for one query chunk. All keys remain visible in every chunk.
The batched GEMM layout extends the pinned Apache-2.0 ntops mm arrangement.
"""
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl


def mm_arrangement(input,other,scale,output,*,bm,bn,bk):
    result=output.tile((1,bm,bn))
    left=input.tile((1,bm,bk)).tile((1,1,-1)).expand((-1,-1,result.shape[2]))
    right=other.tile((1,bk,bn)).tile((1,-1,1)).expand((-1,result.shape[1],-1))
    left.dtype=left.dtype.squeeze((0,1))
    right.dtype=right.dtype.squeeze((0,2))
    left.dtype.dtype=left.dtype.dtype.squeeze(0)
    right.dtype.dtype=right.dtype.dtype.squeeze(0)
    result.dtype=result.dtype.squeeze(0)
    return left,right,scale,result


def mm_application(input,other,scale,output):
    acc=ntl.zeros(output.shape,dtype=ntl.float32)
    for k in range(input.shape[0]):
        acc+=ntl.dot(input[k],other[k])
    output=acc*scale


@cache
def mm_kernel(bm,bn,bk,warps):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(mm_arrangement,bm=bm,bn=bn,bk=bk),mm_application,
        (nt.Tensor(3,other=0),nt.Tensor(3,other=0),nt.Tensor(0,dtype=nt.float32),nt.Tensor(3)),
        backend='triton',platform='hygon-bw1000',num_warps=warps,num_stages=1,
        kpack=2,max_num_configs=1,kernel_name=f'h3_materialized_mm_{bm}_{bn}_{bk}_w{warps}')


def softmax_arrangement(input,output,*,block):
    source=input.tile((1,block))
    result=output.tile((1,block))
    source.dtype=source.dtype.squeeze(0)
    result.dtype=result.dtype.squeeze(0)
    return source,result


def softmax_application(input,output):
    values=ntl.where(input.offsets(-1)<input.source.shape[-1],input,float('-inf'))
    weights=ntl.exp2((values-ntl.max(values,0))*1.4426950408889634)
    output=weights/ntl.sum(weights,0)


@cache
def softmax_kernel(width):
    block=1 << (width-1).bit_length()
    return nt.make(partial(softmax_arrangement,block=block),softmax_application,
        (nt.Tensor(shape=(None,width)),nt.Tensor(shape=(None,width))),
        backend='triton',platform='hygon-bw1000',num_warps=16 if block>=32768 else 4,
        num_stages=1,max_num_configs=1,kernel_name=f'h3_materialized_softmax_{width}')


def attention(query,key,value,causal,scale,output,*,chunk=2048,warps=4):
    import torch
    if causal or query.ndim!=4 or key.shape!=value.shape or query.shape[:2]!=key.shape[:2]:
        raise ValueError('Materialized experiment requires noncausal equal-head attention')
    if query.shape[-1]!=key.shape[-1] or query.dtype!=key.dtype or value.dtype!=key.dtype:
        raise ValueError('Materialized attention dimensions/dtypes differ')
    with torch.cuda.device(query.device):
        for batch in range(query.shape[0]):
            for start in range(0,query.shape[-2],chunk):
                q=query[batch,:,start:start+chunk,:]
                k=key[batch].transpose(1,2)
                scores=torch.empty((q.shape[0],q.shape[1],key.shape[-2]),device=query.device,dtype=torch.float32)
                probabilities=torch.empty_like(scores,dtype=query.dtype)
                mm_kernel(128,128,32,warps)(q,k,float(scale),scores)
                softmax_kernel(scores.shape[-1])(scores.view(-1,scores.shape[-1]),
                    probabilities.view(-1,probabilities.shape[-1]))
                mm_kernel(64,128,64,warps)(probabilities,value[batch],1.,output[batch,:,start:start+chunk,:])
