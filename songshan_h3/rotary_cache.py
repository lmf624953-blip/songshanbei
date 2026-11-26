"""NineToothed implementation of the native H3 continuous 3-axis RoPE cache.

Only metadata views and output allocation use Torch. Frequencies and the
trigonometric functions are generated through the NineToothed compiler.
This candidate is not installed into the inference path until GPU validation.
"""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(positions, theta, dimension, cosine, sine):
    positions = positions.tile((32, 1, 1))
    positions.dtype = positions.dtype.squeeze(1)
    cosine = cosine.tile((32, 1, cosine.shape[-1]))
    sine = sine.tile((32, 1, sine.shape[-1]))
    cosine.dtype = cosine.dtype.squeeze(1)
    sine.dtype = sine.dtype.squeeze(1)
    return positions, theta, dimension, cosine, sine


def application(positions, theta, dimension, cosine, sine):
    indices = cosine.offsets(-1).to(ntl.float32)
    inverse_frequency = 1.0 / (theta ** (indices / dimension))
    angles = positions.to(ntl.float32) * inverse_frequency[None, :]
    cosine = ntl.cos(angles)
    sine = ntl.sin(angles)


@cache
def kernel(dimension=16, theta=10000.0):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    positions = nt.Tensor(shape=(None, 3, 1))
    outputs = [nt.Tensor(shape=(None, 3, dimension)) for _ in range(2)]
    return nt.make(
        arrangement, application,
        (positions, nt.Tensor(0, dtype=nt.float32, constexpr=True, value=theta),
         nt.Tensor(0, dtype=nt.int32, constexpr=True, value=dimension), *outputs),
        backend='triton', platform='hygon-bw1000', num_warps=4,
        num_stages=1, max_num_configs=1,
        kernel_name=f'h3_rotary_cache_d{dimension}_theta{theta}'.replace('.', '_'))


def rotary_cache(position_ids, rope_freq_dim=16, rope_theta=10000.0, dtype=None):
    import torch
    if dtype is None:
        dtype = torch.bfloat16
    if position_ids.ndim != 2 or position_ids.shape[1] != 3:
        raise ValueError('position_ids must have shape [sequence_length, 3]')
    if not position_ids.is_cuda or not position_ids.shape[0]:
        raise ValueError('NineToothed rotary cache requires nonempty device positions')
    if rope_freq_dim not in (8, 16, 32) or rope_theta <= 0:
        raise ValueError('Unsupported rotary frequency configuration')
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError('Unsupported rotary cache dtype')
    output = torch.empty((position_ids.shape[0], 2, 3, rope_freq_dim),
                         dtype=dtype, device=position_ids.device)
    with torch.cuda.device(position_ids.device):
        kernel(rope_freq_dim, float(rope_theta))(
            position_ids.unsqueeze(-1), float(rope_theta), rope_freq_dim,
            output[:, 0], output[:, 1])
    return output.view(position_ids.shape[0], 6 * rope_freq_dim)
