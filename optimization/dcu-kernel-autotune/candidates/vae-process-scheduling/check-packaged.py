#!/usr/bin/env python3
"""核对新发布目录的两次连续完整A；原配对成绩另保留，不重定义计时。"""

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    root = args.run.resolve(strict=True)
    record = read(args.release / "release.json")
    assert record["kind"] == "h3-vae-process-v1"
    assert Path(str(root / "sequence") + ".exit-code").read_text().strip() == "0"
    complete = read(root / "sequence/complete.json")
    assert complete["sequence"] == ["A", "A"] and complete["vae_process_variants"] == ["on", "on"]
    assert complete["peer_gate_variants"] is None and complete["variants"] == ["candidate", "candidate"]
    manifest = read(root / "sequence/source/manifest.json")
    assert manifest["environment"]["H3_VAE_PROCESS_WORKERS"] == "7" and not manifest["environment"].get("H3_BENCH_JIT_CACHE")
    assert manifest["runtime"]["native_sha256"] == record["identity"]["native_sha256"]
    for name, expected in record["runtime_source_sha256"].items():
        assert manifest["sources"][name] == expected and digest(root / "sequence/source" / name) == expected, name
    for name, expected in record["components"].items():
        assert manifest["builds"][name]["path"] == expected, name
    expected_counts = dict(adaln=392, indexed=0, qknorm=1568, qknorm_mrope=19600, attention=19600,
        short_attention=784, widenorm_indexed=39200, swiglu=20384, peer_gate=39200, peer_deferred=39200,
        peer_batches=4900, peer_fused=4900, peer_fallback=0, sharded_gate=4900, sharded_norm=4851,
        sharded_materialized=49, sharded_replica_fallbacks=0, sharded_full_norm=392)
    rows = []
    for index in range(2):
        directory = root / "sequence" / f"{index:02d}-A"
        row = read(directory / "record.json")
        options, video = row["command_options"], row["media"]["video"]
        assert row["transformer_calls"] == 49 and (options["steps"], options["num_frames"], options["seed"]) == (50, 124, 42)
        assert (video["width"], video["height"], video["frames"], video["fps"]) == (768, 928, 124, 24)
        expected_options = dict(text="A dog falls asleep", gpus="0,1,2,3,4,5,6,7", height=None,
                                width=None, last_frame=None, legacy=False)
        assert all(options[key] == value for key, value in expected_options.items())
        assert row["first_frame_sha256"] == "b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54"
        assert row["media"]["video_specs_passed"]
        assert all(row["candidate_calls"][key] == value for key, value in expected_counts.items())
        assert not row["diagnostic_capture"] and not row["diagnostic_finite_checks"]
        state = row["peer_gate_stats"]["candidate"]
        assert not state["pending_ranks"] and not state["failed"]
        process = row["vae_process_stats"]
        assert process["enabled"] and process["requests"] == index + 1
        assert sorted(i for sample in process["last_samples"] for i in sample["clips"]) == list(range(7))
        assert digest(directory / "video.mp4") == record["expected_media_sha256"]["A"]
        rows.append(dict(index=index, wall_seconds=row["wall_seconds"], stage_seconds=row["stage_seconds"],
                         transformer_calls=49, media_sha256=digest(directory / "video.mp4")))
    assert "[vae_process] worker exits [0, 0, 0, 0, 0, 0, 0]" in (root / "sequence.log").read_text()
    result = dict(packaged_runtime_passed=True, release=str(args.release.resolve()), records=rows,
                  scope="新发布目录两次连续完整A，含首次预热；正式三组配对复用既有完整资格，不将本次两条当作新配对成绩",
                  full_release_qualified=False, pending=["统一复测入口整合与最终选版"],
                  runtime=manifest["runtime"], environment=manifest["environment"])
    (root / "packaged-validation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
