#!/usr/bin/env python3
"""校验三路独立VAE原生PMC，保留默认TXT字段与未改写的代表记录。"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median


METRICS = ("kernel time", "processed ALU instructions", "performance", "shared memory operation",
           "shared memory bank conflict", "L1 cache unit is active", "L1 cache unit is stalled",
           "L2 cache write unit is stalled", "L2 cache hit rate")
RESOURCES = ("grid size", "work group size", "shared memory size", "scratch size", "vgpr count", "sgpr count")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pmc_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出必须为新目录")
    root = args.pmc_directory.resolve(strict=True)
    assert (root / "exit-code").read_text().strip() == "0"
    capture = json.loads((root / "capture.json").read_text())
    assert capture["complete"] and capture["source_unchanged"] and capture["worker_exit_codes"] == [0] * 7
    assert [row["side"] for row in capture["samples"]] == ["reference", "thread7", "process"]
    workers = capture["samples"][-1]["process_ids"]
    records = []
    for block in (root / "pmc.txt").read_text().strip().split("\n\n"):
        lines = block.splitlines()
        assert lines[0] == 'kernel-name:"h3_fp32_scale_kernel"'
        row = {}
        for line in lines[1:]:
            match = re.fullmatch(r"\s*(\S.*?)\s{2,}(\S.*?)\s*", line)
            assert match, line
            name, raw = match.groups()
            row[name] = dict(raw=raw, value=float(raw.split("(", 1)[0]) if not raw.startswith("0x") else raw)
        assert all(name in row for name in METRICS + RESOURCES)
        records.append((row, block + "\n\n"))
    parent_ids = {int(row["process id"]["value"]) for row, _ in records} - set(workers)
    assert len(parent_ids) == 1 and len(records) == 15120
    parent = sorted((item for item in records if int(item[0]["process id"]["value"]) in parent_ids),
                    key=lambda item: item[0]["kernel dispatch index"]["value"])
    assert len(parent) == 10080
    process = [item for item in records if int(item[0]["process id"]["value"]) in workers]
    phases = dict(reference=parent[:5040], thread7=parent[5040:], process=process)
    assert Counter(int(row["gpu id"]["value"]) for row, _ in phases["reference"]) == {0: 2880, 1: 2160}
    for side in ("thread7", "process"):
        assert Counter(int(row["gpu id"]["value"]) for row, _ in phases[side]) == {rank: 720 for rank in range(7)}
    assert Counter(int(row["process id"]["value"]) for row, _ in process) == {pid: 720 for pid in workers}
    for rank, pid in enumerate(workers):
        assert {int(row["gpu id"]["value"]) for row, _ in process if int(row["process id"]["value"]) == pid} == {rank}
    args.output.mkdir()
    result = dict(scope="独立VAE原生hipprof --pmc，三路各5040次；PMC耗时不作为正式性能收益",
                  complete=True, total_records=len(records), parent_pid=next(iter(parent_ids)), worker_pids=workers,
                  phase_mapping="父进程按dispatch index排序：前5040条reference、后5040条thread7；七子进程为process。逐卡次数及rank/PID交叉核对。",
                  default_native_field_names=True, compiler_cache_optimization=False,
                  source_sha256=capture["source_sha256"], summarizer_sha256=digest(Path(__file__).resolve()),
                  raw_files={name: dict(path=str(root / name), bytes=(root / name).stat().st_size,
                                       sha256=digest(root / name)) for name in ("pmc.txt", "capture.json", "run.log", "command.txt")},
                  phases={}, limitations=["L1 cache unit is active不是L1命中率，默认TXT未提供L1 hit rate",
                     "shared memory bank conflict是原工具百分比，不等于可消除的端到端耗时比例",
                     "独立VAE诊断不代表Transformer长注意力的资源和指标"])
    examples = []
    for side, items in phases.items():
        groups = defaultdict(list)
        for row, block in items:
            groups[tuple(int(row[key]["value"]) for key in RESOURCES)].append((row, block))
        groups_result = []
        for resource, values in sorted(groups.items()):
            metrics = {}
            for key in METRICS:
                data = [row[key]["value"] for row, _ in values]
                metrics[key] = dict(mean=mean(data), median=median(data), min=min(data), max=max(data),
                                    unit=values[0][0][key]["raw"].split("(", 1)[1].rstrip(")") if "(" in values[0][0][key]["raw"] else "count")
            groups_result.append(dict(resources=dict(zip(RESOURCES, resource)), records=len(values), metrics=metrics))
            examples.append((side, resource, values[0][1]))
        result["phases"][side] = dict(records=len(items), resource_groups=groups_result)
    # 注释索引单独保存在JSON，TXT仅拼接原生记录，字段与数值不改写。
    example_path = args.output / "pmc-native-examples.txt"
    example_path.write_text("".join(block for _, _, block in examples))
    result["native_examples"] = [dict(record=index, phase=side, resources=dict(zip(RESOURCES, resources)))
                                 for index, (side, resources, _) in enumerate(examples)]
    result["native_examples_sha256"] = digest(example_path)
    (args.output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(complete=True, records=len(records), groups={side: len(row["resource_groups"])
                           for side, row in result["phases"].items()}), ensure_ascii=False))


if __name__ == "__main__":
    main()
