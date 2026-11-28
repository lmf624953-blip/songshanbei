#!/usr/bin/env python3
"""从原生hipprof数据库重建GPU Chrome时间线，不依赖其失败的JSON导出器。"""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def coverage(intervals, begin, end):
    intervals = sorted((max(a, begin), min(b, end)) for a, b in intervals if b > begin and a < end)
    merged = []
    for a, b in intervals:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    cursor, gaps = begin, []
    for a, b in merged:
        if a > cursor:
            gaps.append(a - cursor)
        cursor = b
    if cursor < end:
        gaps.append(end - cursor)
    busy = sum(b - a for a, b in merged)
    internal_gaps = [right[0] - left[1] for left, right in zip(merged, merged[1:])]
    return dict(union_busy_seconds=busy / 1e9, roi_seconds=(end - begin) / 1e9,
                busy_percent=100 * busy / (end - begin), idle_seconds=(end - begin - busy) / 1e9,
                largest_gap_seconds=max(gaps, default=0) / 1e9,
                leading_no_kernel_seconds=(merged[0][0] - begin) / 1e9 if merged else (end - begin) / 1e9,
                trailing_no_kernel_seconds=(end - merged[-1][1]) / 1e9 if merged else 0,
                largest_internal_gap_seconds=max(internal_gaps, default=0) / 1e9,
                internal_gaps_over_1ms=sum(gap > 1_000_000 for gap in internal_gaps),
                gaps_over_1ms=sum(gap > 1_000_000 for gap in gaps),
                gaps_over_10ms=sum(gap > 10_000_000 for gap in gaps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("输出目录必须尚不存在")
    args.output.mkdir()
    capture = json.loads(args.capture.read_text())
    assert capture["complete"] and capture["source_unchanged"]
    assert capture["worker_exit_codes"] == [0] * 7
    phases = capture["samples"]
    assert [phase["side"] for phase in phases] == ["reference", "thread7", "process"]
    assert all(phase["exact"] and phase["finite"] for phase in phases)
    database = sqlite3.connect("file:" + str(args.database.resolve()) + "?mode=ro", uri=True)
    assert database.execute("pragma quick_check").fetchone() == ("ok",)
    tables = [row[0] for row in database.execute("select name from sqlite_master where type='table'")]
    strings = {(pid, str(identifier)): name for pid, identifier, name in
               database.execute("select PID,STR_ID,STR_NAME from STR_TABLE where TYPE=6")}
    kernel_tables = [table for table in tables if table.startswith("HIPOPS_")]
    copy_tables = [table for table in tables if table.startswith("HIPCOPY_")]
    assert len(kernel_tables) == 8
    origin = min(phase["begin_ns"] for phase in phases)
    tracks, events, attention_events = {}, 0, 0
    counters, intervals, families, by_pid = {}, {}, {}, {}
    for phase in phases:
        side = phase["side"]
        counters[side] = Counter()
        intervals[side] = defaultdict(list)
        families[side] = defaultdict(lambda: [0, 0])
        by_pid[side] = Counter()
    outside_roi = 0
    gpu_path = args.output / "vae-gpu.json.gz"
    focus_path = args.output / "vae-attention.json"

    def phase_for(begin):
        for phase in phases:
            if phase["begin_ns"] <= begin < phase["end_ns"]:
                return phase
        return None

    with gzip.open(gpu_path, "wt", encoding="utf-8") as gpu, focus_path.open("w") as focus:
        gpu.write('{"traceEvents":[\n')
        focus.write('{"traceEvents":[\n')
        first = [True, True]

        def emit(event, attention=False):
            for number, stream in enumerate((gpu, focus)):
                if number and not attention:
                    continue
                if not first[number]:
                    stream.write(',\n')
                stream.write(json.dumps(event, ensure_ascii=False, separators=(",", ":")))
                first[number] = False

        def event(name, cat, begin, end, device, queue, pid, side, extra=None):
            key = (device, pid, str(queue))
            if key not in tracks:
                tracks[key] = len(tracks) + 1
                emit(dict(name="thread_name", ph="M", pid=device, tid=tracks[key],
                          args=dict(name=f"进程 {pid} / 队列 {queue}")), True)
            return dict(name=name, cat=cat, ph="X", pid=device, tid=tracks[key],
                        ts=(begin - origin) / 1000, dur=(end - begin) / 1000,
                        args=dict(process_pid=pid, side=side, **(extra or {})))

        for device in range(7):
            emit(dict(name="process_name", ph="M", pid=device, args=dict(name=f"DCU {device}")), True)
        emit(dict(name="process_name", ph="M", pid=100, args=dict(name="宿主阶段，含当前请求搬运与原拼接")), True)
        for phase in phases:
            emit(dict(name=phase["side"], cat="ROI", ph="X", pid=100, tid=1,
                      ts=(phase["begin_ns"] - origin) / 1000,
                      dur=(phase["end_ns"] - phase["begin_ns"]) / 1000,
                      args=dict(diagnostic_only=True)), True)
        for table in kernel_tables:
            rows = database.execute(f'SELECT BeginNs,EndNs,dev_id,queue_id,Name,pid,DurationNs FROM "{table}"')
            for begin, end, device, queue, identifier, pid, duration in rows:
                phase = phase_for(begin)
                if phase is None:
                    outside_roi += 1
                    continue
                assert begin <= end <= phase["end_ns"], "GPU事件超出同步后的ROI"
                assert device in range(7) and duration > 0
                name = strings[(pid, str(identifier))]
                side = phase["side"]
                is_attention = name == "h3_fp32_scale_kernel"
                family = ("attention" if is_attention else "convolution" if "conv" in name.lower()
                          else "GEMM" if name.startswith("Cijk_") else "communication" if "nccl" in name.lower()
                          else "elementwise" if "elementwise" in name.lower() else "other")
                counters[side]["kernels"] += 1
                counters[side]["attention"] += int(is_attention)
                by_pid[side][str(pid)] += 1
                families[side][family][0] += 1
                families[side][family][1] += duration
                intervals[side][device].append((begin, end))
                emit(event(name, "HIP_KERNEL", begin, end, device, queue, pid, side), is_attention)
                events += 1
                attention_events += int(is_attention)
        for table in copy_tables:
            rows = database.execute(f'SELECT BeginNs,EndNs,dev_id,queue_id,Kind,pid,Bytes FROM "{table}"')
            for begin, end, device, queue, kind, pid, size in rows:
                phase = phase_for(begin)
                if phase is None:
                    continue
                assert begin <= end <= phase["end_ns"]
                assert device in range(7)
                counters[phase["side"]]["copies"] += 1
                emit(event(f"HIP_COPY kind={kind}", "HIP_COPY", begin, end, device, queue, pid,
                           phase["side"], dict(bytes=size)), False)
        for stream in (gpu, focus):
            stream.write('\n],"displayTimeUnit":"ms"}\n')
    expected = database.execute("select sum(TraceSum) from TRACE_COUNTER where TraceType=2").fetchone()[0]
    assert outside_roi == 0 and events == expected
    # 七个原时间窗，每窗20个空间tile，每tile36次九齿attention；三路完整覆盖。
    assert all(counters[phase["side"]]["attention"] == 7 * 20 * 36 for phase in phases)
    summary = dict(scope="独立VAE诊断的原生GPU事件；不是正式无profiler计时，未导出HIP API调用",
                   complete=True, database_integrity="ok", native_export_error_bypassed=True,
                   kernel_events=events, attention_events=attention_events, outside_roi_kernel_events=outside_roi,
                   database_sha256=sha256(args.database), capture_sha256=sha256(args.capture),
                   analyzer_sha256=sha256(Path(__file__).resolve()),
                   coverage_note="busy仅为kernel区间并集，不是CU占用率或硬件整体利用率；未把copy区间算入busy，首尾无kernel时间单列",
                   family_note="kernel名称启发式分类；卷积可能由GEMM或其他kernel实现，不用于推断算子语义占比",
                   timestamp_note="数据库BeginNs/EndNs已为epoch ns；先减共同origin再转微秒，未重复叠加CONFIG偏移",
                   origin_epoch_ns=origin, phases={}, artifacts={})
    for phase in phases:
        side = phase["side"]
        summary["phases"][side] = dict(roi_seconds=(phase["end_ns"] - phase["begin_ns"]) / 1e9,
            counts=dict(counters[side]), kernel_events_by_pid=dict(by_pid[side]),
            gpu_kernel_coverage={str(device): coverage(times, phase["begin_ns"], phase["end_ns"])
                                 for device, times in intervals[side].items()},
            families={name: dict(calls=value[0], summed_gpu_seconds=value[1] / 1e9)
                      for name, value in families[side].items()})
    for path in (gpu_path, focus_path):
        summary["artifacts"][path.name] = dict(bytes=path.stat().st_size, sha256=sha256(path))
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
