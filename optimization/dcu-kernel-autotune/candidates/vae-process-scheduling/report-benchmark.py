#!/usr/bin/env python3
"""汇总固定Transformer、仅切换VAE调度的八次公开A；独立质量资格另列。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--code", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出必须为新文件")
    code = (args.code or Path(__file__).resolve().parents[4]).resolve(strict=True)
    model_source = code / "optimization/dcu-kernel-autotune/candidates/peer-sharded-norm-model"
    sys.path.insert(0, str(model_source))
    from model_identity import check
    timing = runpy.run_path(str(model_source / "summarize-qualified.py"))["timing"]
    root = args.sequence.resolve(strict=True)
    require(Path(str(root) + ".exit-code").read_text().strip() == "0", "完整请求进程失败")
    completed = read(root / "complete.json")
    order = completed["sequence"]
    variants = ["off", "on", "off", "on", "on", "off", "off", "on", "on", "on", "on"]
    require(order in (["A"] * 8, ["A"] * 8 + ["B", "C", "A"]), "公开A顺序不符")
    require(completed["vae_process_variants"] == variants[:len(order)]
            and completed["peer_gate_variants"] is None
            and completed["variants"] == ["candidate"] * len(order), "必须固定Transformer仅切换VAE")
    manifest = read(root / "source/manifest.json")
    env, builds = manifest["environment"], manifest["builds"]
    expected_env = dict(H3_PY_ATTENTION_FP32_SCALE="1", H3_VAE_PROCESS_WORKERS="7", H3_VAE_DEVICES="0,1",
                        H3_VAE_DETERMINISTIC_ENCODE="1", H3_ENCODER_INITIAL_CACHE="512", H3_ENCODER_TP_COUNT="4",
                        HIP_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", OMP_NUM_THREADS="4")
    require(all(env.get(name) == value for name, value in expected_env.items()) and not env.get("H3_BENCH_JIT_CACHE"),
            "运行配置不符")
    identity = check(*(builds[name]["path"] for name in ("H3_PEER_SHARDED_NORM_BUILD", "H3_ADALN_BUILD",
                                                        "H3_PEER_GATE_BUILD", "H3_WIDE_NORM_INDEXED_BUILD")))
    require(identity["native_sha256"] == manifest["runtime"]["native_sha256"], "实际导入native身份不符")
    require(builds["H3_ATTENTION_AOT_BUILD"]["artifacts"]["dense-attention-packed.hsaco"]["sha256"] ==
            "a00cc85245e936216531503c3c1dfb57293d00d907dd517b4b1b6c8932f8a3cd", "注意力身份不符")
    for name, expected in manifest["sources"].items():
        require(digest(root / "source" / name) == expected, "冻结源码快照变化：" + name)
    expected_counts = dict(adaln=392, indexed=0, qknorm=1568, qknorm_mrope=19600, attention=19600,
        short_attention=784, widenorm_indexed=39200, swiglu=20384, peer_gate=39200, peer_deferred=39200,
        peer_batches=4900, peer_fused=4900, peer_fallback=0, sharded_gate=4900, sharded_norm=4851,
        sharded_materialized=49, sharded_replica_fallbacks=0, sharded_full_norm=392)
    records, requests = [], 0
    for index, variant in enumerate(variants[:8]):
        directory = root / f"{index:02d}-A"
        row = read(directory / "record.json")
        options, video = row["command_options"], row["media"]["video"]
        require(row["index"] == index and row["case"] == "A" and row["vae_process_variant"] == variant
                and row["transformer_calls"] == 49 and not row["diagnostic_capture"]
                and not row["diagnostic_finite_checks"] and row["media"]["video_specs_passed"], "完整工作量或计时模式不符")
        expected_options = dict(task="fl2va", steps=50, num_frames=124, seed=42, text="A dog falls asleep",
                                gpus="0,1,2,3,4,5,6,7", height=None, width=None, last_frame=None, legacy=False)
        require(all(options[name] == value for name, value in expected_options.items())
                and (video["width"], video["height"], video["frames"], video["fps"]) == (768, 928, 124, 24)
                and row["first_frame_sha256"] == "b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54", "官方A输入或规格不符")
        require(all(row["candidate_calls"].get(name) == value for name, value in expected_counts.items()), "完整Transformer调用数不符")
        require(not row["peer_gate_stats"]["candidate"]["pending_ranks"]
                and not row["peer_gate_stats"]["candidate"]["failed"], "分片计算未完成")
        requests += int(variant == "on")
        process = row["vae_process_stats"]
        require(process["requests"] == requests and process["enabled"] == (variant == "on"), "VAE开关或请求数不符")
        if variant == "on":
            require(sorted(i for sample in process["last_samples"] for i in sample["clips"]) == list(range(7)), "时间窗覆盖不完整")
        sha = digest(directory / "video.mp4")
        require(sha == "99d975c6e2537274224d5904eb35dc30ba3f350737ebe333b9d43c61882f0440", "成片与已验收公开A不一致")
        row.update(output_sha256=sha, warmup=index < 2)
        records.append(row)
    require("[vae_process] worker exits [0, 0, 0, 0, 0, 0, 0]" in Path(str(root) + ".log").read_text(), "worker未正常退出")
    fields = ("generation.pipeline_total", "compute.h3_transformer", "compute.condition_encoder",
              "input.video_vae_encode", "output.video_vae_decode", "output.audio_vae_decode", "output.media_encode")
    result = dict(protocol="minimax-h3-public-a-vae-process-paired-v1", comparison="accepted-sharded-vs-vae-process",
                  metric="wall_seconds", units="seconds", timed_pairs=[[2, 3], [5, 4], [6, 7]],
                  full_qualification=False, summarized_request_indices=list(range(8)),
                  scope="八次完整公开A性能复测，排除双方各一次预热，独立普通入口及B/C资格另行核验",
                  wall=timing(records, lambda row: row["wall_seconds"]),
                  stages={key: timing(records, lambda row: row["stage_seconds"][key]) for key in fields},
                  records=records, completed_sequence=order, environment=env, runtime=manifest["runtime"], identity=identity,
                  model_load_seconds=completed["model_load_seconds"],
                  resource_note="off请求可能保留已创建的worker；同实例对照不能直接作为独立显存差")
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["wall"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
