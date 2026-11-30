"""Bound video scaling, H.264 and AAC thread pools independently."""

import ctypes
from types import FunctionType


class LimitedVideoStream:
    """Use the same PyAV conversion with an explicit scaling thread count."""

    def __init__(self, stream, reformatter, scaler_threads):
        object.__setattr__(self, "_stream", stream)
        object.__setattr__(self, "_reformatter", reformatter)
        object.__setattr__(self, "_scaler_threads", scaler_threads)

    def __getattr__(self, attribute):
        return getattr(self._stream, attribute)

    def __setattr__(self, attribute, value):
        setattr(self._stream, attribute, value)

    def encode(self, frame=None):
        if frame is not None:
            context = self._stream.codec_context
            frame = self._reformatter.reformat(
                frame, context.width, context.height, context.format, threads=self._scaler_threads
            )
        return self._stream.encode(frame)


class LimitedContainer:
    def __init__(self, container, threads, reformatter, scaler_threads):
        self.container = container
        self.threads = threads
        self.reformatter = reformatter
        self.scaler_threads = scaler_threads

    def add_stream(self, codec, *args, **kwargs):
        if codec == "libx264":
            options = dict(kwargs.get("options") or {})
            configured = options.get("x264-params")
            limits = f"threads={self.threads}:lookahead-threads=1:sync-lookahead=0"
            options["x264-params"] = f"{configured}:{limits}" if configured else limits
            kwargs["options"] = options
        stream = self.container.add_stream(codec, *args, **kwargs)
        stream.codec_context.thread_count = self.threads if codec == "libx264" else 1
        if codec == "libx264" and self.scaler_threads is not None:
            return LimitedVideoStream(stream, self.reformatter(), self.scaler_threads)
        return stream

    def __getattr__(self, attribute):
        return getattr(self.container, attribute)


class LimitedAV:
    def __init__(self, module, threads, scaler_threads):
        self.module = module
        self.threads = threads
        self.scaler_threads = scaler_threads

    def open(self, *args, **kwargs):
        return LimitedContainer(
            self.module.open(*args, **kwargs), self.threads,
            self.module.video.reformatter.VideoReformatter, self.scaler_threads,
        )

    def __getattr__(self, attribute):
        return getattr(self.module, attribute)


def install(threads, scaler_threads=1):
    if threads < 1 or (scaler_threads is not None and scaler_threads < 1):
        raise ValueError("Media thread counts must be positive")
    import av
    from diffusers.utils import export_utils

    library = ctypes.CDLL(av._core.__file__)
    force_count = library.av_cpu_force_count
    force_count.argtypes = (ctypes.c_int,)
    force_count.restype = None
    force_count(1)

    original = export_utils.encode_video
    media = LimitedAV(av, threads, scaler_threads)
    namespace = dict(original.__globals__, _import_av=lambda: media)
    limited = FunctionType(original.__code__, namespace, original.__name__,
                           original.__defaults__, original.__closure__)
    limited.__kwdefaults__ = original.__kwdefaults__
    export_utils.encode_video = limited