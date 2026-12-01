"""Check and summarize the four requests in the official public A protocol."""

import argparse
import json
from pathlib import Path
from statistics import mean


def summarize(directory: Path) -> dict:
    records = []
    for index in range(4):
        path = directory / f"{index:02d}-A" / "record.json"
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row["index"] != index or row["case"] != "A"
                or len(row["torch_peak_allocated_bytes"]) != 8
                or row["transformer_calls"] != 49 or row["candidate_calls"]["attention"] != 19600
                or not row["media"]["video_specs_passed"]):
            raise ValueError(f"Unexpected public A workload or media result in {path}")
        records.append(row)
    times = [row["wall_seconds"] for row in records]
    return {
        "warmup_seconds": times[0],
        "measured_seconds": times[1:],
        "steady_mean_seconds": mean(times[1:]),
        "transformer_seconds": [row["stage_seconds"]["compute.h3_transformer"] for row in records],
        "attention_calls": [row["candidate_calls"]["attention"] for row in records],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.sequence), indent=2))
