"""Optional NineToothed attention with two BF16 probability contributions.

The released Q/K/V and model weights retain their dtype. A high and residual
part approximate the FP32 softmax probabilities more accurately in P @ V.
This experiment is not registered in the inference dispatcher.
"""
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl
from songshan_h3.attention_variants import arrangement
from songshan_h3.attention_kernel import definition


def application(query,key,value,is_causal,scale,output):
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
            high=probabilities.to(value[j].dtype)
            residual=(probabilities-high.to(ntl.float32)).to(value[j].dtype)
            accumulator=(accumulator*alpha[:,None]+ntl.dot(high,value[j])
                         +ntl.dot(residual,value[j]))
            maximum=next_maximum
            denominator=denominator*alpha+ntl.sum(probabilities,1)
        output[i]=accumulator/denominator[:,None]


@cache
def kernel(dimension):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(arrangement,block_m=64,block_n=64,head_tile=1 << (dimension-1).bit_length()),
        application,definition(head_dim=dimension)[2],backend='triton',platform='hygon-bw1000',
        kernel_name=f'h3_probability_compensated_d{dimension}',num_warps=4,num_stages=1,max_num_configs=1,kpack=2)


def scaled_fp16_application(query,key,value,is_causal,scale,output):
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
            # Only the internal P@V operands change. Keep public Q/K/V and all
            # model weights BF16. A device-derived power-of-two scale keeps
            # FP16 values below 32768, including BF16 values outside FP16 range.
            values=value[j].to(ntl.float32)
            peak=ntl.max(ntl.max(ntl.abs(values),0),0)
            exponent=ntl.floor(ntl.log2(ntl.maximum(peak,1e-30)))-14.0
            normalizer=ntl.exp2(exponent)
            product=ntl.dot(probabilities.to(ntl.float16),(values/normalizer).to(ntl.float16))
            accumulator=accumulator*alpha[:,None]+product*normalizer
            maximum=next_maximum
            denominator=denominator*alpha+ntl.sum(probabilities,1)
        output[i]=accumulator/denominator[:,None]


@cache
def scaled_fp16_kernel(dimension):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(partial(arrangement,block_m=64,block_n=64,head_tile=1 << (dimension-1).bit_length()),
        scaled_fp16_application,definition(head_dim=dimension)[2],backend='triton',platform='hygon-bw1000',
        kernel_name=f'h3_probability_fp16_scaled_d{dimension}',num_warps=4,num_stages=1,max_num_configs=1,kpack=2)
