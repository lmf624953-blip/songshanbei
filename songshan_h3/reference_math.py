"""Independent, memory-bounded PyTorch MATH attention for local validation.

This module is used only by the reference launcher. Every query attends to all
prescribed keys; splitting query rows does not approximate the attention matrix.
"""
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

ORIGINAL_SDPA = torch.nn.functional.scaled_dot_product_attention


def attention(query, key, value, attn_mask=None, dropout_p=0.0,
              is_causal=False, *, scale=None, enable_gqa=False, query_chunk=256):
    if dropout_p:
        raise ValueError('The local reference supports inference with zero dropout')
    if query_chunk < 1:
        raise ValueError('query_chunk must be positive')
    if attn_mask is not None and is_causal:
        raise ValueError('Explicit mask and is_causal cannot be combined')
    length = query.shape[-2]
    with sdpa_kernel(SDPBackend.MATH):
        if length <= query_chunk:
            return ORIGINAL_SDPA(query, key, value, attn_mask=attn_mask,
                                 dropout_p=0.0, is_causal=is_causal,
                                 scale=scale, enable_gqa=enable_gqa)
        output = None
        for start in range(0, length, query_chunk):
            end = min(start + query_chunk, length)
            mask = attn_mask
            if mask is not None and mask.ndim >= 2 and mask.shape[-2] == length:
                mask = mask[..., start:end, :]
            if is_causal:
                mask = (torch.arange(start, end, device=query.device)[:, None]
                        >= torch.arange(key.shape[-2], device=query.device)[None, :])
            result = ORIGINAL_SDPA(
                query[..., start:end, :], key, value, attn_mask=mask,
                dropout_p=0.0, is_causal=False, scale=scale, enable_gqa=enable_gqa)
            if output is None:
                output = result.new_empty((*result.shape[:-2], length, result.shape[-1]))
            output[..., start:end, :] = result
        return output
