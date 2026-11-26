"""Compose validated VAE and boundary adapters under the session policy lock."""
from contextlib import ExitStack


class FullVaeMath:
    def __init__(self,components,*,optimized_decoder=False,resize_vision=False,stream_video=False):
        from .video_vae_math import VideoVAEMath
        from .audio_decoder_math import AudioDecoderMath
        from .pipeline_math import PipelineMath
        from .vision_processor_math import VisionProcessorMath
        self._stack=ExitStack()
        self.vision=None
        try:
            self.video=self._stack.enter_context(VideoVAEMath(components.vae,optimized_decoder=optimized_decoder))
            self.audio=self._stack.enter_context(AudioDecoderMath(components.audio_vae))
            self.pipeline=self._stack.enter_context(PipelineMath(components,stream_video=stream_video))
            if hasattr(components,'processor'):
                self.vision=self._stack.enter_context(VisionProcessorMath(components.processor.image_processor,
                    device=next(components.vae.parameters()).device,resize_math=resize_vision))
        except Exception:
            self._stack.close()
            raise

    def report(self):
        return dict(video=dict(self.video.calls),video_encoder=dict(self.video.encoder.calls),
                    video_decoder=dict(self.video.decoder.calls),audio=dict(self.audio.calls),
                    pipeline=dict(self.pipeline.calls),vision_processor=(dict(self.vision.calls) if self.vision else None))

    def close(self):
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
