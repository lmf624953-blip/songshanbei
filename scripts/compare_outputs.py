#!/usr/bin/env python3
"""Record the pristine upstream video metrics for two existing local outputs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


def compare(left, right, output):
    source = Path(os.environ['SONGSHAN_STORAGE'])/'sources/InfiniLM/examples/minimax_h3_compare.py'
    name = '_h3_pristine_video_compare'
    spec = importlib.util.spec_from_file_location(name,source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    report = dict(left=str(Path(left).resolve(strict=True)),right=str(Path(right).resolve(strict=True)),
                  comparison_source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  local_comparison=True,organizer_acceptance_passed=False)
    report['video'] = module.compare_video_streams(Path(left),Path(right))
    output = Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('left',type=Path)
    parser.add_argument('right',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.left,args.right,args.output),indent=2))
