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
    parser.add_argument('--release-dry-run-tensors',action='store_true')
    parser.add_argument('--lifetime-only',action='store_true',help='Apply only the dry-run lifetime fix')
    parser.add_argument('--cache-index-parsing',action='store_true')
    parser.add_argument('--compact-metadata-json',action='store_true')
    parser.add_argument('--reload-jit-artifacts',action='store_true')
    args=parser.parse_args()
    destination=args.destination.resolve()
    if destination.exists():
        raise FileExistsError(f'Experiment destination already exists: {destination}')
    patch=ROOT/'experiments/ninetoothed/0004-rebindable-invocation-metadata-cache.patch'
    patches=[patch]
    if args.lifetime_only:
        if (args.standard_parameters or args.stable_tensor_names or args.cache_index_parsing
                or args.compact_metadata_json or args.reload_jit_artifacts):
            parser.error('--lifetime-only cannot be combined with the other runtime experiments')
        patches=[]
    if args.standard_parameters:
        patches.append(ROOT/'experiments/ninetoothed/0005-standard-parameter-metadata-cache.patch')
    if args.stable_tensor_names:
        patches.append(ROOT/'experiments/ninetoothed/0006-scoped-tensor-names.patch')
    if args.release_dry_run_tensors or args.lifetime_only:
        patches.append(ROOT/'experiments/ninetoothed/0007-release-dry-run-tensor-captures.patch')
    if args.cache_index_parsing:
        patches.append(ROOT/'experiments/ninetoothed/0008-cache-immutable-index-parsing.patch')
    if args.compact_metadata_json:
        patches.append(ROOT/'experiments/ninetoothed/0009-compact-emitted-metadata-json.patch')
    if args.reload_jit_artifacts:
        patches.append(ROOT/'experiments/ninetoothed/0010-reload-ordinary-triton-jit-artifacts.patch')
    shutil.copytree(ROOT/'sources/ninetoothed-build',destination)
    for item in patches:
        subprocess.run(['patch','--batch','--forward','-p1','-i',str(item)],cwd=destination,check=True,stdout=sys.stderr)
    report=dict(source=str(ROOT/'sources/ninetoothed-build'),destination=str(destination),
                patch_sha256=hashlib.sha256(patches[0].read_bytes()).hexdigest(),default_source_changed=False,
                patches=[dict(path=str(item),sha256=hashlib.sha256(item.read_bytes()).hexdigest()) for item in patches])
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
