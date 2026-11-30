"""Stream the existing RGB output conversion to host storage by frame groups."""

from functools import wraps
import os
from time import perf_counter

from PIL import Image
import torch


def convert_rgb(video, pixel_std, pixel_mean):
    output = torch.empty(video.shape, dtype=torch.float32, device="cpu")
    for source, target in zip(video.split(8, dim=2), output.split(8, dim=2), strict=True):
        chunk = source.to(dtype=torch.float32, copy=True)
        chunk.mul_(pixel_std).add_(pixel_mean).clamp_(0, 1)
        target.copy_(chunk)
    return output


def convert_rgb_bytes(video, pixel_std, pixel_mean):
    batch, channels, frames, height, width = video.shape
    output = torch.empty((batch, frames, height, width, channels), dtype=torch.uint8, device="cpu")
    for source, target in zip(video.split(8, dim=2), output.split(8, dim=1), strict=True):
        chunk = source.to(dtype=torch.float32, copy=True)
        chunk.mul_(pixel_std).add_(pixel_mean).clamp_(0, 1).nan_to_num_(nan=0)
        # Match VideoProcessor's float32 scaling and round-to-even conversion.
        chunk.mul_(255).round_()
        target.copy_(chunk.permute(0, 2, 3, 4, 1).to(torch.uint8).contiguous())
    return output


def install(enabled):
    from diffusers.modular_pipelines.minimax_h3.decoders import MiniMaxH3VideoDecodeStep
    from diffusers.video_processor import VideoProcessor

    original = MiniMaxH3VideoDecodeStep.__call__
    byte_transfer = os.environ.get("H3_VAE_RGB_BYTE_TRANSFER") == "1"
    profile = os.environ.get("H3_VAE_RGB_PROFILE") == "1"

    @wraps(original)
    @torch.no_grad()
    def decode_step(self, components, state):
        if not enabled():
            return original(self, components, state)
        block_state = self.get_block_state(state)
        direct_rgb = block_state.output_type == "h3_mp4_rgb"
        if not direct_rgb and block_state.output_type not in ("pil", "np"):
            return original(self, components, state)

        device = components._execution_device
        vae = components.vae
        latents_mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        latents_std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        latents = block_state.latents * latents_std + latents_mean
        video = vae.decode(latents, return_dict=False)[0]
        pixel_mean = torch.tensor(components.pixel_mean, device=device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(components.pixel_std, device=device).view(1, -1, 1, 1, 1)
        processor = components.video_processor
        use_bytes = (byte_transfer and (direct_rgb or block_state.output_type == "pil")
                     and type(processor) is VideoProcessor and not processor.config.do_normalize
                     and video.shape[1] == 3)
        if profile:
            start = perf_counter()
        if use_bytes:
            rgb = convert_rgb_bytes(video, pixel_std, pixel_mean)
        else:
            rgb = convert_rgb(video, pixel_std, pixel_mean)
        del video
        if profile:
            transferred = perf_counter()
        if direct_rgb and use_bytes:
            block_state.videos = rgb
        elif use_bytes:
            pixels = rgb.numpy()
            block_state.videos = [[Image.fromarray(frame) for frame in batch] for batch in pixels]
        else:
            output_type = "pil" if direct_rgb else block_state.output_type
            block_state.videos = processor.postprocess_video(rgb, output_type=output_type)
        if profile:
            print(f"[vae_rgb] dtype={rgb.dtype} shape={tuple(rgb.shape)} "
                  f"transfer={transferred - start:.6f} postprocess={perf_counter() - transferred:.6f}",
                  flush=True)
            if direct_rgb:
                print(f"[vae_rgb_encoder] direct={int(use_bytes)}", flush=True)
        self.set_block_state(state, block_state)
        return components, state

    MiniMaxH3VideoDecodeStep.__call__ = decode_step
