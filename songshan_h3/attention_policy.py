"""Explicit experimental dispatch; the restored policy remains the default."""
from threading import RLock
from collections import Counter

from .attention_kernel import kernel

POLICIES = ('restored', 'score-fp32', 'score-fp32-kpack2')
policy_lock = RLock()
_policy = 'restored'
_candidate = None
_trace_counts = None
_trace_lock = RLock()


def configure(policy):
    """Call under policy_lock, outside any active native engine request."""
    global _policy, _candidate
    if policy not in POLICIES:
        raise ValueError(f'Unknown attention policy: {policy}')
    candidate = None
    if policy != 'restored':
        from .attention_variants import make_variant
        options = dict(score_scaling=True)
        if policy == 'score-fp32-kpack2':
            options['kpack'] = 2
        candidate = make_variant(128, **options)
    _candidate = candidate
    _policy = policy


def current():
    return _policy


def start_trace():
    global _trace_counts
    with _trace_lock:
        _trace_counts = Counter()


def finish_trace():
    global _trace_counts
    with _trace_lock:
        counts = _trace_counts
        _trace_counts = None
    if counts is None:
        return []
    return [dict(query_shape=key[0],key_shape=key[1],query_stride=key[2],
                 key_stride=key[3],dtype=key[4],causal=key[5],calls=value)
            for key,value in counts.items()]


def select(query, key, causal):
    if _trace_counts is not None:
        with _trace_lock:
            if _trace_counts is not None:
                _trace_counts[(tuple(query.shape),tuple(key.shape),tuple(query.stride()),
                               tuple(key.stride()),str(query.dtype),bool(causal))] += 1
    # Specialize the tested main-denoiser family. Conditioning, causal/GQA and
    # VAE keep the restored implementation until their own experiments pass.
    if (_candidate is not None and not causal and query.shape[-1] == 128
            and query.shape[-2] >= 16384 and query.shape[-3] == key.shape[-3]):
        return _candidate
    return kernel()
