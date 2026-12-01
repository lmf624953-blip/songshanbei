"""Decode VAE clips in a dedicated single-device worker."""

import gc
import os
from pathlib import Path
import sys
from time import perf_counter
import traceback

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from songshan_h3.diffusers_attention import install_video_attention


def initialize_attention():
    install_video_attention()
    mode = os.environ.get("H3_PY_ATTENTION_FP32_SCALE")
    if mode == "1":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adaln"))
        import songshan_h3.attention_bridge as bridge
        from accurate_attention import kernel
        kernel()
        bridge.kernel = kernel
    elif mode not in (None, "", "encoder"):
        raise ValueError(f"未覆盖的Python attention模式：{mode}")


def worker(model, rank, connection, log, device_id=None):
    device = torch.device("cuda", rank if device_id is None else device_id)
    with open(log, "a", buffering=1) as stream:
        os.dup2(stream.fileno(), 1)
        os.dup2(stream.fileno(), 2)
        try:
            torch.set_num_threads(4)
            torch.cuda.set_device(device)
            initialize_attention()
            vae = AutoencoderKLMiniMaxH3.from_pretrained(
                str(Path(model) / "vae"), dtype=torch.bfloat16,
                local_files_only=True).eval().requires_grad_(False).to(device)
            connection.send(("ready", rank, str(vae.post_quant_conv.weight.dtype)))
            with torch.inference_mode():
                while True:
                    command = connection.recv()
                    if command[0] == "stop":
                        break
                    if command[0] == "trim":
                        torch.cuda.empty_cache()
                        connection.send(("trimmed", rank))
                        continue
                    kind, request, jobs = command
                    assert kind in {"run", "run-bytes"}
                    transfer_bytes = kind == "run-bytes"
                    if transfer_bytes:
                        jobs = [(index, connection.recv_tensor()) for index in jobs]
                    outputs = []
                    started = perf_counter()
                    for index, window in jobs:
                        decoded = vae._decode_clip(window.to(device))
                        outputs.append((index, decoded.to("cpu")))
                        del decoded
                    torch.cuda.synchronize(device)
                    before_collection = torch.cuda.memory_allocated(device)
                    gc.collect()
                    payload = [index for index, _ in outputs] if transfer_bytes else outputs
                    connection.send(("done", request, payload, perf_counter() - started,
                                     torch.cuda.max_memory_allocated(device),
                                     dict(allocated_bytes=torch.cuda.memory_allocated(device),
                                          reserved_bytes=torch.cuda.memory_reserved(device),
                                          before_collection_bytes=before_collection)))
                    if transfer_bytes:
                        for _, output in outputs:
                            connection.send_tensor(output)
                        del output
        except BaseException:
            message = traceback.format_exc()
            print(message, flush=True)
            try:
                connection.send(("error", rank, message))
            except (BrokenPipeError, EOFError):
                pass
            raise
        finally:
            connection.close()
