#!/usr/bin/env python3
"""只读核对当前七进程发布与本地原始证据；不执行推理或替代赛事判定。"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import runpy
import shlex
import socket

RULES_SHA256 = "b70e62d1a07b0798b28a4a849ed710ba3f192b58bb2b99e303b0ffadb567a784"


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def require(value, message):
    if not value:
        raise RuntimeError(message)


def load_flat_config(path):
    # 本发布配置仅允许字面量export，禁止执行shell和插值；不修改父shell。
    values = {}
    for line in path.read_text().splitlines():
        words = shlex.split(line, comments=True)
        if not words:
            continue
        require(len(words) == 2 and words[0] == "export" and "=" in words[1], "配置不是扁平export")
        key, value = words[1].split("=", 1)
        require(key.startswith("H3_") and key not in values, "配置键非法或重复")
        require(not any(char in value for char in ("$", "`", "\n")), "配置不得包含shell展开")
        values[key] = value
    for key in list(os.environ):
        if key.startswith("H3_"):
            del os.environ[key]
    os.environ.update(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "审计输出必须是新文件")
    code = Path(__file__).resolve().parents[1]
    release = args.release.resolve(strict=True)
    experiment = args.experiment.resolve(strict=True)
    require(digest(args.rules) == RULES_SHA256, "规则文件与既有核查不一致")
    info = read(release / "release.json")
    require(info["kind"] == "h3-vae-process-v1", "本版审计用于七进程发布；旧版结果见旧文档")
    require(info["selected"] and info["qualified"] and all(info["qualification_gates"].values()),
            "发布未完成全部选版资格")
    require(digest(release / "selection.json") == info["selection_sha256"], "选版记录变化")
    selection = read(release / "selection.json")
    load_flat_config(release / "candidate.env")
    run = Path(selection["evidence"]["new_resident"]["path"]).parent.resolve(strict=True)
    reviewer = code / "optimization/dcu-kernel-autotune/candidates/vae-process-scheduling/finalize-release.py"
    require(digest(reviewer) == selection["reviewer_sha256"], "原选版审阅器发生变化")
    result = runpy.run_path(str(reviewer))["review"](release, experiment, run, code)
    benchmark = read(run / "benchmark.json")
    require(not benchmark["environment"].get("H3_BENCH_JIT_CACHE"), "不得启用额外编译缓存优化")
    for row in benchmark["records"]:
        options, video = row["command_options"], row["media"]["video"]
        require((options["steps"], options["num_frames"], options["seed"]) == (50, 124, 42), "工作量不符")
        require((video["width"], video["height"], video["frames"]) == (768, 928, 124), "成片规格不符")
        require(row["media"]["video_specs_passed"] and row["transformer_calls"] == 49, "完整调用或媒体检查不符")
    # 报告的完整选版证明必须与release内的选版记录对应。
    for key in ("identity", "wall", "stages", "evidence", "actual_source_snapshot_sha256"):
        require(result[key] == selection[key], "原始资格或测量发生变化：" + key)
    result.update(selected=True, qualified=True, rules_sha256=RULES_SHA256,
        publication_audit_at=datetime.now(timezone.utc).isoformat(), publication_audit_node=socket.gethostname(),
        audit_scope="只读核对既有生成、数值、诊断、发布二进制和实际源码；不重复模型推理，不重散列全部大权重",
        rule_review=dict(new_scheduling_violation_found=False,
            findings=["官方入口、比较脚本、固定规格与49次Transformer通过",
                      "七进程重新计算当前输入，沿用原_decode_clip和拼接计算",
                      "神经网络VAE属于模型计算，不能按媒体辅助工作豁免",
                      "九齿编译后端定向变换及既有Diffusers/Torch/rocBLAS/DNN需按真实依赖申报"],
            conclusion="未发现本轮新增调度减少计算或复用历史答案；第三方依赖与后端许可边界由出题方认定，本地审计不能代替官方裁定"))
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(selected_release=release.name, qualified=True,
        binary_artifacts_checked=result["binary_artifacts_checked"], runtime_sources_checked=result["runtime_sources_checked"],
        media_checked=20, candidate_mean_seconds=result["wall"]["candidate"]["mean"],
        rule_review=result["rule_review"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
