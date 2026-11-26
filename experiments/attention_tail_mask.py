"""NineToothed exact noncausal attention with masking only on the last KV tile."""
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl

from songshan_h3.attention_kernel import definition
from songshan_h3.attention_variants import arrangement


def application(query,key,value,is_causal,scale,output):
    for i in range(query.shape[0]):
        q=query[i]
        multiplier=(1.4426950408889634*scale).to(ntl.float32)
        acc=ntl.zeros((q.shape[-2],q.shape[-1]),dtype=ntl.float32)
        lse=ntl.full((q.shape[-2],),1,dtype=ntl.float32)
        maximum=ntl.full((q.shape[-2],),float('-inf'),dtype=ntl.float32)
        for j in range(key.shape[0]-1):
            scores=ntl.dot(q,ntl.trans(key[j]))*multiplier
            next_max=ntl.maximum(maximum,ntl.max(scores,1))
            probabilities=ntl.exp2(scores-next_max[:,None])
            alpha=ntl.exp2(maximum-next_max)
            acc=acc*alpha[:,None]+ntl.dot(probabilities.to(value[j].dtype),value[j])
            lse=lse*alpha+ntl.sum(probabilities,1)
            maximum=next_max
        j=key.shape[0]-1
        scores=ntl.dot(q,ntl.trans(key[j]))*multiplier
        scores=ntl.where(key[j].offsets(-2)<key.source.shape[-2],scores,float('-inf'))
        next_max=ntl.maximum(maximum,ntl.max(scores,1))
        probabilities=ntl.exp2(scores-next_max[:,None])
        alpha=ntl.exp2(maximum-next_max)
        acc=acc*alpha[:,None]+ntl.dot(probabilities.to(value[j].dtype),value[j])
        lse=lse*alpha+ntl.sum(probabilities,1)
        output[i]=acc/lse[:,None]


@cache
def kernel(head_dim=128,block_m=64,block_n=64,kpack=2):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    tensors=definition(head_dim=head_dim,causal=False)[2]
    return nt.make(partial(arrangement,block_m=block_m,block_n=block_n,head_tile=128),
        application,tensors,backend='triton',platform='hygon-bw1000',
        kernel_name=f'h3_tail_mask_d{head_dim}_m{block_m}_n{block_n}_kp{kpack}',
        num_warps=4,num_stages=1,max_num_configs=1,kpack=kpack)
