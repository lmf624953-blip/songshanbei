"""Reclaim inactive device workspaces before a different request shape."""

import ctypes
from functools import wraps

import torch


def install(on_shape_change):
    from infinilm.multimodal.minimax_h3 import MiniMaxH3TransformerRunner

    run = MiniMaxH3TransformerRunner.__call__

    @wraps(run)
    def run_checked(self, inputs, *args, **kwargs):
        shape = (tuple(inputs.video_hidden_states.shape),
                 tuple(inputs.audio_hidden_states.shape),
                 tuple(inputs.encoder_hidden_states.shape))
        previous = getattr(self, "_h3_workspace_shape", None)
        if previous is not None and previous != shape:
            on_shape_change()
        result = run(self, inputs, *args, **kwargs)
        self._h3_workspace_shape = shape
        return result

    MiniMaxH3TransformerRunner.__call__ = run_checked


def trim_native(devices):
    import infinicore
    from infinicore.lib import _infinicore

    library = ctypes.CDLL("libinfinicore_cpp_api.so")
    trim = library._ZN10infinicore7context10trimMemoryEv
    trim.argtypes = ()
    trim.restype = None
    context = _infinicore.get_device()
    current = torch.cuda.current_device()
    try:
        for device in devices:
            torch.cuda.synchronize(device)
            _infinicore.set_device(infinicore.device("cuda", device)._underlying)
            trim()
    finally:
        _infinicore.set_device(context)
        torch.cuda.set_device(current)
