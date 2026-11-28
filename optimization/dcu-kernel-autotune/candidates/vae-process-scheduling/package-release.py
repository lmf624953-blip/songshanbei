#!/usr/bin/env python3
"""复用已验收组件打包VAE调度候选；新目录加载回归前不自动选版。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = args.reference.resolve(strict=True)
    experiment = args.experiment.resolve(strict=True)
    output = args.output.resolve()
    assert not output.exists()
    assert not os.environ.get("H3_VAE_PROCESS_WORKERS") and not os.environ.get("H3_BENCH_JIT_CACHE")
    here = Path(__file__).resolve().parent
    code = here.parents[3]
    base = read(reference / "release.json")
    assert base["kind"] == "h3-peer-sharded-norm-v1" and base["qualified"]
    assert all(os.environ.get(key) == value for key, value in base["components"].items())
    resident = read(experiment / "qualification/benchmark.json")
    official = read(experiment / "official-summary.json")
    numerical = read(experiment / "verification/result.json")
    trace = read(experiment / "trace-recovered-v2/summary.json")
    pmc = read(experiment / "pmc-summary/summary.json")
    assert resident["resident_qualification_passed"] and resident["all_11_media_byte_equal"]
    assert resident["wall"]["mean_time_reduction_percent"] >= 3
    assert min(resident["wall"]["paired_reduction_percent"]["samples"]) > 0
    assert official["official_default_passed"] and official["media_byte_equal_to_accepted"]
    assert all(numerical[key] for key in ("complete", "numerical_checks_passed", "steady_allocated_exactly_stable", "source_unchanged"))
    assert len(numerical["stability"]) == 32 and numerical["worker_exit_codes"] == [0] * 7
    assert trace["complete"] and trace["kernel_events"] == 671811 and trace["attention_events"] == 15120
    assert pmc["complete"] and pmc["total_records"] == 15120
    assert digest(experiment / "trace-all/hipprof.db") == trace["database_sha256"]
    for name, record in pmc["raw_files"].items():
        assert digest(experiment / "pmc-all" / name) == record["sha256"], name
    changes = {name: dict(qualified=sha, current=digest(code / name))
               for name, sha in resident["source_sha256"].items() if digest(code / name) != sha}
    # 资格后允许已审阅的说明及测量分派变化；实际模型执行源码不放宽。
    allowed = {"optimization/dcu-kernel-autotune/candidates/vae-process-scheduling/README.md",
               "optimization/benchmark-public-a.sh", "optimization/reproduce-public-a.sh"}
    assert set(changes) <= allowed, changes
    for path, expected in pmc["source_sha256"].items():
        assert digest(Path(path)) == expected, path
    assert base["identity"] == resident["identity"]
    manifest = read(experiment / "qualification/steady-paired/source/manifest.json")
    binary_sha256 = {}
    for component, build in manifest["builds"].items():
        for name, artifact in build["artifacts"].items():
            if Path(name).suffix not in (".so", ".hsaco"):
                continue
            assert digest(Path(base["components"][component]) / name) == artifact["sha256"], (component, name)
            binary_sha256[component + "/" + name] = artifact["sha256"]
    subprocess.run([sys.executable, str(here.parent / "peer-sharded-norm-model/package-runtime.py"), str(output)], check=True)
    record = read(output / "release.json")
    assert record["identity"] == base["identity"]
    for key, expected in binary_sha256.items():
        component, name = key.split("/", 1)
        assert digest(Path(record["components"][component]) / name) == expected, key
    config = output / "candidate.env"
    config.write_text(config.read_text() + "export H3_VAE_PROCESS_WORKERS=7\n"
                      + "export H3_VAE_PROCESS_LOG_DIR=" + shlex.quote(str(output / "workers")) + "\n")
    evidence = {"resident": experiment / "qualification/benchmark.json",
                "ordinary": experiment / "official-summary.json", "numeric": experiment / "verification/result.json",
                "trace": experiment / "trace-recovered-v2/summary.json", "pmc": experiment / "pmc-summary/summary.json"}
    (output / "qualification").mkdir()
    proofs = {}
    for name, path in evidence.items():
        destination = output / "qualification" / (name + ".json")
        shutil.copy2(path, destination)
        proofs[name] = dict(source=str(path), packaged=str(destination), sha256=digest(destination))
    runtime_files = [here / name for name in ("bench.py", "process_runtime.py", "worker-entry.py")]
    runtime_files += [code / "optimization" / name for name in (
        "adaln/launch.py", "adaln/accurate_attention.py", "video_decode_parallel.py", "run-optimized.sh", "load-candidate-config.sh")]
    record.update(kind="h3-vae-process-v1", qualified=False, selected=False,
        comparison="accepted-sharded-vs-vae-process", reference_release=str(reference),
        base_identity=base["identity"], source_changes_after_qualification=changes,
        runtime_source_sha256={str(path.relative_to(code)): digest(path) for path in runtime_files},
        binary_sha256=binary_sha256,
        evidence=proofs, wall=resident["wall"], qualification_gates=dict(resident=True, ordinary_default=True,
            multi_case_media=True, numeric=True, resource_stability=True, independent_trace=True, independent_pmc=True,
            packaged_runtime=False, unified_measurement_entry=False),
        candidate_config_sha256=digest(config),
        note="完整生成和独立诊断复用现有有效证据；复制设备组件没有重编译；新目录加载及复测入口回归前不自动选版")
    (output / "release.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(release=str(output), qualified=False, components=len(record["components"]),
                          runtime_sources=len(runtime_files)), ensure_ascii=False))


if __name__ == "__main__":
    main()
