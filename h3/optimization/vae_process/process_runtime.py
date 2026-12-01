"""独立 subprocess 的 VAE 调度，可在原入口与常驻配对中按请求切换。"""

import atexit
from contextlib import ExitStack
import functools
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import RLock
from time import monotonic
from types import FunctionType
import weakref

import torch

from pipe_transport import TensorPipe


HERE = Path(__file__).resolve().parent


class Process:
    def __init__(self, process):
        self.process = process
        self.pid = process.pid

    @property
    def exitcode(self):
        return self.process.poll()

    def is_alive(self):
        return self.process.poll() is None

    def join(self, timeout):
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pass

    def terminate(self):
        self.process.terminate()


class Workers:
    def __init__(self, model, count, directory, device_ids=None):
        self.connections = []
        self.processes = []
        self.request, self.last_samples = 0, []
        visible = os.environ.get("ROCR_VISIBLE_DEVICES", "")
        physical_devices = visible.split(",") if visible else [str(i) for i in range(torch.cuda.device_count())]
        directory.mkdir(parents=True, exist_ok=True)
        try:
            for rank, device_id in enumerate(range(count) if device_ids is None else device_ids):
                environment = os.environ.copy()
                environment["ROCR_VISIBLE_DEVICES"] = physical_devices[device_id]
                environment.pop("HIP_VISIBLE_DEVICES", None)
                environment.pop("CUDA_VISIBLE_DEVICES", None)
                with ExitStack() as cleanup:
                    child_read, parent_write = os.pipe()
                    cleanup.callback(os.close, child_read)
                    cleanup.callback(os.close, parent_write)
                    parent_read, child_write = os.pipe()
                    cleanup.callback(os.close, parent_read)
                    cleanup.callback(os.close, child_write)
                    command = [sys.executable, "-u", str(HERE / "worker-entry.py"),
                               "--model", str(model), "--rank", str(rank),
                               "--read-fd", str(child_read), "--write-fd", str(child_write),
                               "--log", str(directory / f"worker-{rank}.log")]
                    process = subprocess.Popen(command, pass_fds=(child_read, child_write), env=environment)
                    self.processes.append(Process(process))
                    self.connections.append(TensorPipe(parent_read, parent_write))
                    cleanup.pop_all()
                os.close(child_read)
                os.close(child_write)
            (directory / "worker-pids.json").write_text(json.dumps([p.pid for p in self.processes]) + "\n")
            for rank in range(count):
                result = self.receive(rank)
                assert result == ("ready", rank, "torch.bfloat16"), result
                print("[vae_process] ready", rank, flush=True)
        except BaseException:
            self.close()
            raise

    def close(self):
        for process, connection in zip(self.processes, self.connections):
            if process.is_alive():
                try:
                    connection.send(("stop",))
                except (BrokenPipeError, EOFError):
                    pass
        deadline = monotonic() + 20
        for process in self.processes:
            process.join(max(0, deadline - monotonic()))
            if process.is_alive():
                process.terminate()
                process.join(3)
        for connection in self.connections:
            connection.close()

    def receive(self, rank):
        connection = self.connections[rank]
        if not connection.poll(240):
            raise TimeoutError(f"worker {rank} pid {self.processes[rank].pid} 未返回，exit={self.processes[rank].exitcode}")
        result = connection.recv()
        if result[0] == "error":
            raise RuntimeError(str(result))
        return result

    def schedule(self, vae, z, num_chunks, devices, clip_batch):
        assert clip_batch == 1
        count = min(len(devices), num_chunks)
        self.request += 1
        request = self.request
        cold_serial = request == 1 and os.environ.get("H3_VAE_SERIAL_WARMUP") == "1"
        torch.cuda.synchronize(z.device)
        host = z.to("cpu")
        clips = [None] * num_chunks
        samples = []

        def receive_clips(rank, connection):
            kind, returned, indices, seconds, peak, memory = self.receive(rank)
            assert kind == "done" and returned == request
            samples.append(dict(rank=rank, clips=indices, seconds=seconds,
                                torch_peak_allocated_bytes=peak, memory=memory))
            for index in indices:
                assert clips[index] is None
                clips[index] = connection.recv_tensor().to(z.device)

        for rank, connection in enumerate(self.connections[:count]):
            indices = list(range(rank, num_chunks, count))
            connection.send(("run-bytes", request, indices))
            for index in indices:
                start = index * vae.tokens_chunk_size
                stop = start + vae.tokens_chunk_size + vae.token_overlap
                connection.send_tensor(host[:, :, start:stop])
            if cold_serial:
                receive_clips(rank, connection)

        if not cold_serial:
            for rank, connection in enumerate(self.connections[:count]):
                receive_clips(rank, connection)
        assert all(clip is not None for clip in clips)
        self.last_samples = samples
        return clips

    def trim(self):
        for connection in self.connections:
            connection.send(("trim",))
        for rank, _ in enumerate(self.connections):
            assert self.receive(rank) == ("trimmed", rank)


def install(control, count, directory):
    from cache_runtime import install as install_cache_control, trim_native
    from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
    from rgb_runtime import install as install_rgb
    from video_decode_parallel import decode_parallel

    if not 2 <= count <= torch.cuda.device_count():
        raise ValueError("VAE进程数必须在2和可见设备数之间")
    placement = os.environ.get("H3_VAE_PROCESS_DEVICES")
    device_ids = tuple(map(int, placement.split(","))) if placement else tuple(range(count))
    if len(set(device_ids)) != count or len(device_ids) != count or any(
        not 0 <= index < torch.cuda.device_count() for index in device_ids
    ):
        raise ValueError("每个VAE进程需要指定一张不同的可见设备")
    anchor = torch.device("cuda", int(os.environ["H3_VAE_DEVICES"].split(",")[0]))
    state = dict(enabled=True, variant="candidate", base=AutoencoderKLMiniMaxH3._decode,
                 pool=None, owner=None, requests=0)
    lock = RLock()
    devices = tuple(torch.device("cuda", index) for index in device_ids)

    def schedule(vae, *arguments):
        if state["pool"] is None:
            source = Path(vae.config._name_or_path).resolve(strict=True)
            if (source / "vae/config.json").is_file():
                model = source
            elif source.name == "vae" and (source / "config.json").is_file():
                model = source.parent
            else:
                raise ValueError(f"无法定位当前VAE的原权重目录：{source}")
            state["pool"] = Workers(model, count, Path(directory), device_ids)
            state["owner"] = weakref.ref(vae)
        if state["owner"]() is not vae:
            raise RuntimeError("VAE实例发生变化，需建立新的worker池")
        clips = state["pool"].schedule(vae, *arguments)
        state["requests"] += 1
        return clips

    # 只为原Python函数绑定不同的宿主调度器，原拼接字节码与数学计算不变。
    namespace = dict(decode_parallel.__globals__, schedule_clips=schedule)
    decode = FunctionType(decode_parallel.__code__, namespace, decode_parallel.__name__,
                          decode_parallel.__defaults__, decode_parallel.__closure__)
    decode.__kwdefaults__ = dict(decode_parallel.__kwdefaults__ or {})

    @functools.wraps(AutoencoderKLMiniMaxH3._decode)
    def dispatch(vae, z):
        if vae.training or not z.is_cuda or z.device != anchor:
            return state["base"](vae, z)
        with lock:
            return decode(vae, z, devices, serial=state["base"], clip_batch=1)

    def enabled(value):
        state["enabled"] = bool(value)
        AutoencoderKLMiniMaxH3._decode = dispatch if value and state["variant"] != "original" else state["base"]

    original_select = control.select_variant

    def select(variant):
        original_select(variant)
        state["variant"] = variant
        state["base"] = AutoencoderKLMiniMaxH3._decode
        enabled(state["enabled"])

    def stats():
        pool = state["pool"]
        return dict(enabled=state["enabled"], workers=count, devices=device_ids, ready=pool is not None,
                    requests=state["requests"], last_samples=pool.last_samples if pool else [],
                    pids=[p.pid for p in pool.processes] if pool else [])

    def close():
        with lock:
            if state["pool"] is not None:
                state["pool"].close()
                print("[vae_process] worker exits", [p.exitcode for p in state["pool"].processes], flush=True)
                state["pool"] = None

    def trim_for_new_shape():
        with lock:
            pool = state["pool"]
            if pool is None:
                return
            devices = tuple(range(torch.cuda.device_count()))
            minimum = 3 * 1024**3
            constrained = [rank for rank in devices if torch.cuda.mem_get_info(rank)[0] < minimum]
            if not constrained:
                return
            pool.trim()
            torch.cuda.empty_cache()
            trim_native(constrained)
            free_mib = [torch.cuda.mem_get_info(rank)[0] // 2**20 for rank in devices]
            print("[vae_process] free MiB after shape change", free_mib, flush=True)
            if min(free_mib) < 2048:
                close()

    control.select_variant = select
    control.set_vae_process_enabled = enabled
    control.vae_process_stats = stats
    install_rgb(lambda: state["enabled"] and state["variant"] != "original")
    install_cache_control(trim_for_new_shape)
    atexit.register(close)
    enabled(True)
    return dict(close=close, stats=stats, enabled=enabled)
