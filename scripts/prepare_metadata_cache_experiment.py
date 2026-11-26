#!/usr/bin/env python3
"""Copy the validated NineToothed source and apply the isolated runtime experiment."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT/'sources/ninetoothed-plan-cache')
    parser.add_argument('--standard-parameters',action='store_true')
    parser.add_argument('--stable-tensor-names',action='store_true')
    args=parser.parse_args()
    destination=args.destination.resolve()
    if destination.exists():
        raise FileExistsError(f'Experiment destination already exists: {destination}')
    patch=ROOT/'experiments/ninetoothed/0004-rebindable-invocation-metadata-cache.patch'
    patches=[patch]
    if args.standard_parameters:
        patches.append(ROOT/'experiments/ninetoothed/0005-standard-parameter-metadata-cache.patch')
    if args.stable_tensor_names:
        patches.append(ROOT/'experiments/ninetoothed/0006-scoped-tensor-names.patch')
    shutil.copytree(ROOT/'sources/ninetoothed-build',destination)
    for item in patches:
        subprocess.run(['patch','--batch','--forward','-p1','-i',str(item)],cwd=destination,check=True,stdout=sys.stderr)
    report=dict(source=str(ROOT/'sources/ninetoothed-build'),destination=str(destination),
                patch_sha256=hashlib.sha256(patch.read_bytes()).hexdigest(),default_source_changed=False,
                patches=[dict(path=str(item),sha256=hashlib.sha256(item.read_bytes()).hexdigest()) for item in patches])
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
