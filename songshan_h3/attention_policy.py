"""Explicit experimental dispatch; the restored policy remains the default."""
from threading import RLock
from collections import Counter

from .attention_kernel import kernel

POLICIES = ('restored', 'score-fp32', 'score-fp32-kpack2','score-fp32-kpack2-causal')
policy_lock = RLock()
_policy = 'restored'
_candidate = None
_causal_enabled=False
_trace_counts = None
_trace_lock = RLock()


def configure(policy):
    """Call under policy_lock, outside any active native engine request."""
    global _policy, _candidate, _causal_enabled
    if policy not in POLICIES:
        raise ValueError(f'Unknown attention policy: {policy}')
    candidate = None
    if policy != 'restored':
        from .attention_variants import make_variant
        options = dict(score_scaling=True)
        if policy in ('score-fp32-kpack2','score-fp32-kpack2-causal'):
            options['kpack'] = 2
        candidate = make_variant(128, **options)
        if policy=='score-fp32-kpack2-causal':
            make_variant(128,bounded_causal=True,ungroup_single_kv=True,query_heads=5,kpack=2)
    _candidate = candidate
    _causal_enabled=policy=='score-fp32-kpack2-causal'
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
    if (_causal_enabled and causal and key.shape[-3]==1 and query.shape[-1]==128
            and query.shape[-2]<=key.shape[-2]):
        from .attention_variants import make_variant
        return make_variant(128,bounded_causal=True,ungroup_single_kv=True,
                            query_heads=query.shape[-3],kpack=2)
    # Specialize the tested main-denoiser family. Other attention keeps its
    # restored implementation unless the explicit causal candidate is selected.
    if (_candidate is not None and not causal and query.shape[-1] == 128
            and query.shape[-2] >= 16384 and query.shape[-3] == key.shape[-3]):
        return _candidate
    return kernel()
