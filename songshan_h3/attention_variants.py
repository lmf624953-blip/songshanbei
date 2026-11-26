"""NineToothed attention configurations used by the optimization experiments."""
from functools import cache, partial

import ninetoothed
import ninetoothed.language as ntl

from .attention_kernel import application as original_application, definition


def arrangement(query, key, value, is_causal, scale, output, *, block_m, block_n, head_tile,
                ungroup_single_kv=False):
    if ungroup_single_kv:
        key=key.expand((-1,query.shape[-3],-1,-1))
        value=value.expand((-1,query.shape[-3],-1,-1))
    def query_or_output(tensor):
        arranged = tensor.tile((1, 1, block_m, head_tile)).tile(
            (1, query.shape[-3] // key.shape[-3], 1, 1))
        arranged.dtype = arranged.dtype.squeeze((0, 2, 3))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze((0, 1))
        return arranged

    query_arranged = query_or_output(query)

    def key_or_value(tensor):
        arranged = (tensor.tile((1, 1, block_n, head_tile)).tile((1, 1, -1, -1))
                    .expand((-1, -1, query_arranged.shape[-2], -1)))
        arranged.dtype = arranged.dtype.squeeze((0, 1, 3))
        arranged.dtype.dtype = arranged.dtype.dtype.squeeze((0, 1))
        return arranged

    return (query_arranged, key_or_value(key), key_or_value(value),
            is_causal, scale, query_or_output(output))


def score_scaled_application(query, key, value, is_causal, scale, output):
    for i in range(query.shape[0]):
        query_i = query[i]
        score_scale = (1.4426950408889634 * scale).to(ntl.float32)
        acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
        lse = ntl.full((query_i.shape[-2],), 1, dtype=ntl.float32)
        maximum = ntl.full((query_i.shape[-2],), float('-inf'), dtype=ntl.float32)
        for j in range(key.shape[0]):
            qk = ntl.dot(query_i, ntl.trans(key[j])) * score_scale
            qk = ntl.where(key[j].offsets(-2) < key.source.shape[-2], qk, float('-inf'))
            if is_causal:
                qk = ntl.where(
                    query[i].offsets(-2)[:, None] + key.source.shape[-2]
                    - query.source.shape[-2] >= key[j].offsets(-2)[None, :],
                    qk, float('-inf'))
            next_max = ntl.maximum(maximum, ntl.max(qk, 1))
            probabilities = ntl.exp2(qk - next_max[:, None])
            alpha = ntl.exp2(maximum - next_max)
            acc = acc * alpha[:, None] + ntl.dot(probabilities.to(value[j].dtype), value[j])
            maximum = next_max
            lse = lse * alpha + ntl.sum(probabilities, 1)
        output[i] = acc / lse[:, None]


def bounded_causal_application(query, key, value, is_causal, scale, output):
    for i in range(query.shape[0]):
        query_i = (1.4426950408889634 * scale * query[i]).to(query[i].dtype)
        acc = ntl.zeros((query_i.shape[-2], query_i.shape[-1]), dtype=ntl.float32)
        lse = ntl.full((query_i.shape[-2],), 1, dtype=ntl.float32)
        maximum = ntl.full((query_i.shape[-2],), float("-inf"), dtype=ntl.float32)
        blocks = key.shape[0]
        if is_causal:
            blocks = ntl.minimum(blocks, (
                ntl.max(query[i].offsets(-2), 0) + key.source.shape[-2]
                - query.source.shape[-2] + key[0].shape[-2]) // key[0].shape[-2])
        for j in range(blocks):
            qk = ntl.dot(query_i, ntl.trans(key[j]))
            qk = ntl.where(key[j].offsets(-2) < key.source.shape[-2], qk, float("-inf"))
            if is_causal:
                # InfiniCore's causal varlen ABI uses lower-right alignment.
                qk = ntl.where(
                    query[i].offsets(-2)[:, None] + key.source.shape[-2]
                    - query.source.shape[-2] >= key[j].offsets(-2)[None, :],
                    qk, float("-inf"))
            next_max = ntl.maximum(maximum, ntl.max(qk, 1))
            probabilities = ntl.exp2(qk - next_max[:, None])
            alpha = ntl.exp2(maximum - next_max)
            acc = acc * alpha[:, None] + ntl.dot(probabilities.to(value[j].dtype), value[j])
            maximum = next_max
            lse = lse * alpha + ntl.sum(probabilities, 1)
        acc /= lse[:, None]
        output[i] = acc


@cache
def make_variant(head_dim, block_m=64, block_n=64, num_warps=4,
                 num_stages=1, compact_head=False, score_scaling=False,
                 waves_per_eu=None, matrix_instr_nonkdim=None, kpack=None,
                 schedule_hint=None, specialize_shape=None,bounded_causal=False,
                 ungroup_single_kv=False,query_heads=None):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    tile = (1 << (head_dim - 1).bit_length()) if compact_head else 128
    layout = partial(arrangement, block_m=block_m, block_n=block_n, head_tile=tile,
                     ungroup_single_kv=ungroup_single_kv)
    application = score_scaled_application if score_scaling else original_application
    if bounded_causal:
        if score_scaling:
            raise ValueError('The causal candidate preserves the original query scaling')
        application=bounded_causal_application
    tensors = definition(head_dim=head_dim)[2]
    name = (f'h3_attention_d{head_dim}_m{block_m}_n{block_n}_w{num_warps}'
            f'_s{num_stages}_dpad{tile}_score{int(score_scaling)}')
    if ungroup_single_kv:
        if query_heads is None:
            raise ValueError('Single-KV ungrouping requires a concrete query head count')
        for tensor in (tensors[0],tensors[5]):
            tensor.shape=tensor.shape[:1]+(query_heads,)+tensor.shape[2:]
        for tensor in (tensors[1],tensors[2]):
            tensor.shape=tensor.shape[:1]+(1,)+tensor.shape[2:]
    if bounded_causal or ungroup_single_kv:
        name+=f'_cbound{int(bounded_causal)}_ungroup{int(ungroup_single_kv)}_hq{query_heads}'
    if specialize_shape is not None:
        batch,nq,nk,hq,hk,dimension,causal = specialize_shape
        if dimension != head_dim:
            raise ValueError('Specialized shape head dimension differs')
        for tensor, shape in zip((tensors[0],tensors[1],tensors[2],tensors[5]),
                                 ((batch,hq,nq,dimension),(batch,hk,nk,dimension),
                                  (batch,hk,nk,dimension),(batch,hq,nq,dimension))):
            tensor.shape = shape
        name += '_shape' + 'x'.join(map(str,specialize_shape[:6]))
    options = {key:value for key,value in dict(waves_per_eu=waves_per_eu,
               matrix_instr_nonkdim=matrix_instr_nonkdim,kpack=kpack,
               schedule_hint=schedule_hint).items() if value is not None}
    if options:
        name += '_' + '_'.join(f'{key}{value}' for key,value in sorted(options.items()))
    return ninetoothed.make(
        layout, application, tensors, backend='triton', platform='hygon-bw1000',
        kernel_name=name, num_warps=num_warps, num_stages=num_stages,
        max_num_configs=1, **options)
