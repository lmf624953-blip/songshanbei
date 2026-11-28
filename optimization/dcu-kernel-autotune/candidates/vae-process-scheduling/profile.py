#!/usr/bin/env python3
"""独立采集正式FP32 attention的VAE；全部预热和profiler排空均单列。"""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import socket
import sys
from time import sleep, time_ns
from types import FunctionType
from unittest.mock import patch

import torch
from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3
from diffusers.modular_pipelines.minimax_h3.modular_pipeline import video_latent_num_frames


BOOTSTRAP = r'''
import ctypes,json,runpy,sys,time
from pathlib import Path
entry=Path(sys.argv[1]);sys.path.insert(0,str(entry.parent))
import bench
original=bench.worker
class CaptureConnection:
    def __init__(self,connection,rank):
        self.connection=connection;self.rank=rank;self.active=False
        self.hip=ctypes.CDLL("libamdhip64.so")
    def recv(self):
        command=self.connection.recv()
        if command[0]=="run" and command[1]==2:
            assert self.hip.hipProfilerStart()==0
            self.active=True
            print("[hipprof.begin]",json.dumps(dict(name="vae.worker",rank=self.rank,epoch_ns=time.time_ns())),flush=True)
        return command
    def send(self,value):
        active=self.active and value[0]=="done"
        if active:
            print("[hipprof.end]",json.dumps(dict(name="vae.worker",rank=self.rank,epoch_ns=time.time_ns())),flush=True)
        self.connection.send(value)
        if active:
            # 响应已发送，parent可继续拷贝/拼接；排空不阻塞真实计算路径。
            time.sleep(2)
            assert self.hip.hipProfilerStop()==0
            self.active=False
    def close(self):self.connection.close()
def worker(model,rank,connection,log):
    original(model,rank,CaptureConnection(connection,rank),log)
bench.worker=worker
sys.argv=[str(entry),*sys.argv[2:]]
runpy.run_path(str(entry),run_name="__main__")
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--side", choices=("reference", "thread7", "process", "all"), required=True)
    args = parser.parse_args()
    if args.output.exists() or torch.cuda.device_count() != 8:
        parser.error("需要八张可见卡和新输出文件")
    assert os.environ.get("H3_PY_ATTENTION_FP32_SCALE") == "1"
    assert not os.environ.get("H3_BENCH_JIT_CACHE")
    code = Path(os.environ["H3_AUTOTUNE_CODE_ROOT"]).resolve(strict=True)
    candidate = code / "optimization/dcu-kernel-autotune/candidates/vae-process-scheduling"
    sys.path.insert(0, str(candidate))
    sys.path.insert(0, str(code / "optimization"))
    from process_runtime import Workers, core
    from video_decode_parallel import decode_parallel

    paths = [candidate / name for name in ("bench.py", "process_runtime.py", "worker-entry.py")]
    paths += [code / "optimization/video_decode_parallel.py", code / "optimization/adaln/accurate_attention.py",
              Path(__file__).resolve()]
    frozen_source = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
    torch.set_num_threads(4)
    core.initialize_attention()
    vae = AutoencoderKLMiniMaxH3.from_pretrained(str(args.model / "vae"), dtype=torch.bfloat16,
                                                local_files_only=True).eval().requires_grad_(False).to("cuda:0")
    frames = video_latent_num_frames(124, vae.config.clip_length, vae.tokens_chunk_size)
    ratio = vae.spatial_compression_ratio
    latent = torch.randn((1, vae.config.latent_channels, frames, 928 // ratio, 768 // ratio),
                         dtype=vae.post_quant_conv.weight.dtype, device="cuda:0",
                         generator=torch.Generator(device="cuda:0").manual_seed(43))
    devices = tuple(torch.device("cuda", rank) for rank in range(7))
    original_start = subprocess.Popen

    def start(command, **kwargs):
        if len(command) > 2 and command[2] == str(candidate / "worker-entry.py"):
            command = [*command[:2], "-c", BOOTSTRAP, *command[2:]]
        return original_start(command, **kwargs)

    pool = None
    report = dict(scope="独立VAE诊断，不是正式计时；固定诊断latent，正式Popen/GC路径和FP32 attention",
                  complete=False, side=args.side, samples=[], latent_shape=list(latent.shape), source_sha256=frozen_source,
                  runtime=dict(hostname=socket.gethostname(), python=sys.version,
                               torch_version=torch.__version__, hip_version=torch.version.hip,
                               gpu_name=torch.cuda.get_device_name(0)))
    try:
        with torch.inference_mode():
            reference = decode_parallel(vae, latent, devices[:2]).view(torch.int16).clone()
            with patch("process_runtime.subprocess.Popen", start):
                pool = Workers(args.model, 7, args.output.parent / "workers")
            function = FunctionType(decode_parallel.__code__,
                dict(decode_parallel.__globals__, schedule_clips=pool.schedule),
                decode_parallel.__name__, decode_parallel.__defaults__, decode_parallel.__closure__)
            function.__kwdefaults__ = dict(decode_parallel.__kwdefaults__ or {})
            warmup = function(vae, latent, devices)
            assert torch.equal(warmup.view(torch.int16), reference) and bool(torch.isfinite(warmup).all())
            del warmup
            if args.side in ("thread7", "all"):
                warmup = decode_parallel(vae, latent, devices)
                assert torch.equal(warmup.view(torch.int16), reference) and bool(torch.isfinite(warmup).all())
                del warmup
            for device in devices:
                torch.cuda.synchronize(device)
            hip = ctypes.CDLL("libamdhip64.so")
            sides = ("reference", "thread7", "process") if args.side == "all" else (args.side,)
            for side in sides:
                assert hip.hipProfilerStart() == 0
                begin = time_ns()
                print("[hipprof.begin]", json.dumps(dict(name="vae." + side, epoch_ns=begin)), flush=True)
                output = (function(vae, latent, devices) if side == "process"
                          else decode_parallel(vae, latent, devices if side == "thread7" else devices[:2]))
                for device in devices:
                    torch.cuda.synchronize(device)
                end = time_ns()
                print("[hipprof.end]", json.dumps(dict(name="vae." + side, epoch_ns=end)), flush=True)
                sleep(2)
                assert hip.hipProfilerStop() == 0
                exact, finite = torch.equal(output.view(torch.int16), reference), bool(torch.isfinite(output).all())
                assert exact and finite and list(output.shape) == [1, 3, 124, 928, 768]
                report["samples"].append(dict(side=side, begin_ns=begin, end_ns=end, exact=exact,
                    finite=finite, shape=list(output.shape), diagnostic_wall_seconds=(end - begin) / 1e9,
                    pool_requests=pool.request, worker_samples=pool.last_samples if side == "process" else [],
                    process_ids=[p.pid for p in pool.processes]))
                args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    finally:
        if pool is not None:
            pool.close()
            report["worker_exit_codes"] = [p.exitcode for p in pool.processes]
        current_source = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        report["source_unchanged"] = current_source == frozen_source
        expected_count = 3 if args.side == "all" else 1
        report["complete"] = (len(report["samples"]) == expected_count and all(row["exact"] for row in report["samples"])
                              and report.get("worker_exit_codes") == [0] * 7 and report["source_unchanged"])
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    assert report["complete"]


if __name__ == "__main__":
    main()
