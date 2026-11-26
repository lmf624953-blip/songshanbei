#!/usr/bin/env python3
"""Copy the validated NineToothed source and apply the isolated runtime experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT/'sources/ninetoothed-plan-cache')
    args=parser.parse_args()
    destination=args.destination.resolve()
    if destination.exists():
        raise FileExistsError(f'Experiment destination already exists: {destination}')
    patch=ROOT/'experiments/ninetoothed/0004-rebindable-invocation-metadata-cache.patch'
    shutil.copytree(ROOT/'sources/ninetoothed-build',destination)
    subprocess.run(['patch','--batch','--forward','-p1','-i',str(patch)],cwd=destination,check=True)
    report=dict(source=str(ROOT/'sources/ninetoothed-build'),destination=str(destination),
                patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),default_source_changed=False)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
