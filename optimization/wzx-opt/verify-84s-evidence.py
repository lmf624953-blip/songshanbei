#!/usr/bin/env python3
"""Check the archived measurement, public A, or the mixed-input regression."""

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from statistics import mean


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_sample(index, transformer, attention, video, audio, samples, ssim, case="A"):
    prefix = f"Request {index}"
    require(transformer == 49 and (attention == 19600 if case == "A" else attention > 0),
            f"{prefix}: unexpected workload")
    height = 928 if case == "A" else 768
    require(
        (video["width"], video["height"], video["frames"], video["fps"], video["codec"])
        == (768, height, 124, 24, "h264"),
        f"{prefix}: unexpected video specification",
    )
    require(
        (audio["codec"], audio["sample_rate"], audio["channels"], samples)
        == ("aac", 32000, 2, 165600),
        f"{prefix}: unexpected audio specification",
    )
    require(math.isfinite(ssim) and -100 <= ssim <= 100, f"{prefix}: invalid SSIM")


def check_times(times, timing):
    require(len(times) == 4 and all(math.isfinite(t) and t > 0 for t in times),
            "Expected four positive request times")
    require(times[0] == timing["warmup_seconds"] and times[1:] == timing["measured_seconds"],
            "Timing summary does not match the request records")
    require(math.isclose(mean(times[1:]), timing["steady_mean_seconds"], rel_tol=1e-12),
            "Steady mean does not match the three measured requests")


def verify_archive(receipt_path):
    receipt = read_json(receipt_path)
    overlay = receipt_path.with_name("official-overlay-r7.tgz")
    with overlay.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == receipt["overlay_sha256"],
                "Archived overlay hash mismatch")
    require(receipt["base_commit"] == "adecd7404f9a739593948672db07e7c528ecdafb",
            "Unexpected measurement base commit")
    require(receipt["exit_code"] == 0 and receipt["device_names"] == ["BW"] * 8,
            "Expected a successful official BW eight-card run")
    require(
        (receipt["h264_threads"], receipt["scaler_threads"], receipt["direct_rgb_handoff"])
        == (8, 1, True) and receipt["workers"] == 7 and receipt["worker_exits"] == [0] * 7,
        "Unexpected media or worker configuration",
    )
    for index, row in enumerate(receipt["rows"]):
        require(row["index"] == index, f"Unexpected request index {row['index']}")
        require(row["worker_devices"] == list(range(1, 8))
                and row["worker_request_count"] == index + 1,
                f"Request {index}: unexpected worker placement or count")
        check_sample(index, row["transformer_calls"], row["attention_calls"], row["video"],
                     row["audio"], row["audio_effective_samples"], row["ssim_percent"])
    check_times([row["wall_seconds"] for row in receipt["rows"]], receipt)
    return {"steady_mean_seconds": receipt["steady_mean_seconds"], "archive_verified": True}


def verify_run(root):
    sequence = root / "sequence"
    complete = read_json(sequence / "complete.json")
    cases = complete["sequence"]
    public_a = cases == ["A"] * 4
    require(public_a or cases == ["A", "B", "C", "A"], "Unexpected request sequence")
    comparisons = read_json(sequence / "sequence-validation.json")
    manifest = read_json(sequence / "source/manifest.json")
    devices = ast.literal_eval((root / "eight-devices.txt").read_text())
    require(len(devices) == 8, "Expected eight visible devices")
    require(len(comparisons) == 4, "Expected four independent comparisons")
    log = (root / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    exits = [line for line in log if line.startswith("[vae_process] worker exits ")]
    require(exits and all(line == "[vae_process] worker exits [0, 0, 0, 0, 0, 0, 0]" for line in exits),
            "Each pool of seven VAE workers must exit cleanly")
    handoffs = [line for line in log if line.startswith("[vae_rgb_encoder] direct=")]
    direct_rgb = manifest["environment"]["H3_VAE_DIRECT_RGB"] == "1"
    require(handoffs == (["[vae_rgb_encoder] direct=1"] * 4 if direct_rgb else []),
            "RGB handoff records do not match the run configuration")

    vram_path = root / "vram.jsonl"
    samples = [json.loads(line) for line in vram_path.read_text().splitlines()] if vram_path.is_file() else []
    requests = []
    for index, (case, comparison) in enumerate(zip(cases, comparisons, strict=True)):
        row = read_json(sequence / f"{index:02d}-{case}/record.json")
        require(row["index"] == comparison["index"] == index
                and row["case"] == comparison["case"] == case, f"Unexpected request {index}")
        options = row["command_options"]
        require((options["steps"], options["num_frames"], options["seed"]) == (50, 124, 42),
                f"Request {index}: unexpected generation configuration")
        require(row["wall_seconds"] == comparison["wall_seconds"],
                f"Request {index}: comparison and request timings differ")
        pool = row["vae_process_stats"]
        require(
            row["vae_scheduler"] == "process" and pool["ready"] and pool["workers"] == 7
            and pool["devices"] == list(range(1, 8)) and pool["requests"] == index + 1
            and len(set(pool["pids"])) == 7
            and [sample["clips"] for sample in pool["last_samples"]] == [[i] for i in range(7)],
            f"Request {index}: unexpected VAE work distribution",
        )
        media = row["media"]
        video, audio = comparison["comparison"], comparison["audio_comparison"]
        require(media["video_specs_passed"] and video["metadata_size_match"]
                and video["decoded_length_match"] and video["right_frames"] == 124
                and audio["sample_length_match"],
                f"Request {index}: independent reference check failed")
        attention = row["candidate_calls"]["attention"]
        check_sample(index, row["transformer_calls"], attention,
                     media["video"], media["audio"], audio["candidate_samples"],
                     video["ssim_match_percent"], case)
        requests.append({
            "index": index, "case": case, "wall_seconds": row["wall_seconds"],
            "stages": row["stage_seconds"], "ssim_percent": video["ssim_match_percent"],
            "media": media, "audio_effective_samples": audio["candidate_samples"],
            "transformer_calls": row["transformer_calls"], "attention_calls": attention,
            "worker_devices": pool["devices"], "worker_request_count": pool["requests"],
            "sampled_vram": request_vram(samples, row),
        })
    times = [row["wall_seconds"] for row in requests]
    require(all(math.isfinite(t) and t > 0 for t in times), "Invalid request time")
    report = {
        "sequence": cases,
        "devices": devices,
        "direct_rgb_handoff": direct_rgb,
        "worker_exits": [0] * 7,
        "worker_pool_count": len(exits),
        "model_load_seconds": complete["model_load_seconds"],
        "requests": requests,
    }
    if public_a:
        timing = read_json(root / "timing.json")
        check_times(times, timing)
        report.update(
            steady_mean_seconds=timing["steady_mean_seconds"], warmup_seconds=times[0],
            measured_seconds=times[1:], ssim_percent=[row["ssim_percent"] for row in requests],
        )
    return report


def request_vram(samples, row):
    matching = [sample["used_mib"] for sample in samples
                if row["started_epoch_ns"] <= sample["epoch_ns"] <= row["finished_epoch_ns"]]
    if not matching:
        return None
    devices = matching[0].keys()
    require(len(devices) == 8 and all(sample.keys() == devices for sample in matching),
            "VRAM sampler did not report the same eight devices")
    return {"samples": len(matching),
            "device_peak_mib": {device: max(sample[device] for sample in matching) for device in devices}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--run", type=Path)
    args = parser.parse_args()
    try:
        result = verify_archive(args.archive) if args.archive else verify_run(args.run)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        parser.exit(1, f"Inference verification failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
