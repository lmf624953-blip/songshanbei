#!/usr/bin/env python3
"""Verify a public-A run or the mixed-input regression."""

import argparse
import ast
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


def verify_run(root):
    sequence = root / "sequence"
    complete = read_json(sequence / "complete.json")
    cases = complete["sequence"]
    public_a = cases == ["A"] * 4
    require(public_a or cases == ["A", "B", "C", "A"], "Unexpected request sequence")
    comparisons = read_json(sequence / "sequence-validation.json")
    manifest = read_json(sequence / "source/manifest.json")
    profile_path = root / "profile.txt"
    profile = profile_path.read_text().strip() if profile_path.is_file() else "fast"
    require(profile in {"fast", "low-vram"}, f"Unexpected resource profile {profile}")
    fast = profile == "fast"
    environment = manifest["environment"]
    require(environment["H3_ENCODER_TP_COUNT"] == ("8" if fast else "4")
            and environment["H3_VAE_DEVICES"] == "0,1,2,3",
            "Resource configuration does not match the selected profile")
    devices = ast.literal_eval((root / "eight-devices.txt").read_text())
    require(len(devices) == 8, "Expected eight visible devices")
    require(len(comparisons) == 4, "Expected four independent comparisons")
    log = (root / "run.log").read_text(encoding="utf-8", errors="replace").splitlines()
    exits = [line for line in log if line.startswith("[vae_process] worker exits ")]
    if fast:
        require(exits and all(line == "[vae_process] worker exits [0, 0, 0, 0, 0, 0, 0]" for line in exits),
                "Each pool of seven VAE workers must exit cleanly")
    else:
        require(not any(line.startswith("[vae_process]") for line in log)
                and "H3_VAE_PROCESS_WORKERS" not in environment,
                "The low-vram profile requires the threaded VAE scheduler")
    handoffs = [line for line in log if line.startswith("[vae_rgb_encoder] direct=")]
    direct_rgb = fast and environment["H3_VAE_DIRECT_RGB"] == "1"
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
        require((options["task"], options["steps"], options["num_frames"], options["seed"])
                == ("fl2va", 50, 124, 42),
                f"Request {index}: unexpected generation configuration")
        if case == "A":
            require(options["text"] == "A dog falls asleep"
                    and row["first_frame_sha256"]
                    == "b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54",
                    f"Request {index}: unexpected Public A prompt or input image")
        require(row["wall_seconds"] == comparison["wall_seconds"],
                f"Request {index}: comparison and request timings differ")
        pool = row["vae_process_stats"] if fast else None
        if fast:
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
            "worker_devices": pool["devices"] if pool else [0, 1, 2, 3],
            "worker_request_count": pool["requests"] if pool else None,
            "sampled_vram": request_vram(samples, row),
        })
    times = [row["wall_seconds"] for row in requests]
    require(all(math.isfinite(t) and t > 0 for t in times), "Invalid request time")
    report = {
        "sequence": cases,
        "resource_profile": profile,
        "devices": devices,
        "direct_rgb_handoff": direct_rgb,
        "worker_exits": [0] * 7 if fast else [],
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
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        result = verify_run(args.run)
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
        parser.exit(1, f"Inference verification failed: {error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
