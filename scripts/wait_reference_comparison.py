#!/usr/bin/env python3
"""Wait for a local reference run, then compare matching full generated videos."""
import argparse
import json
from pathlib import Path
import time

from compare_outputs import compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--candidate-run',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout-seconds',type=float,default=43200)
    args=parser.parse_args()
    candidate=json.loads((args.candidate_run/'run.json').read_text())
    deadline=time.monotonic()+args.timeout_seconds
    while time.monotonic()<deadline:
        try:
            reference=json.loads((args.reference_run/'run.json').read_text())
        except (FileNotFoundError,json.JSONDecodeError):
            time.sleep(30)
            continue
        if not reference.get('generation_succeeded'):
            raise RuntimeError('The independent reference generation failed; inspect its run.json')
        for field in ('configuration','prompt_sha256','first_frame_sha256','model_revision'):
            if reference[field]!=candidate[field]:
                raise ValueError(f'Reference/candidate input or workload mismatch: {field}')
        report=compare(args.reference_run/'video.mp4',args.candidate_run/'video.mp4',args.output)
        report.update(reference_kind='Local PyTorch MATH query-chunk reference; not organizer output',
                      same_input_and_generation_configuration_verified=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(report,indent=2),flush=True)
        return 0
    raise TimeoutError('Timed out waiting for independent reference run.json')


if __name__=='__main__':
    raise SystemExit(main())
