#!/usr/bin/env python3
"""Isolated full-request profiling after one unprofiled denoiser prediction."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
_python_cache=tempfile.TemporaryDirectory(prefix='h3-profiler-python-')
sys.pycache_prefix=_python_cache.name
from songshan_h3.session import H3Session


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,requests=[],phase='loading_weights',performance_claim=False,
                purpose='Isolated warmed transformer device trace',reduced_work=False)
    destination=args.output_dir/'profile.json'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    monitor=subprocess.Popen([sys.executable,str(ROOT/'scripts/monitor_devices.py'),
                              '--output='+str(args.output_dir/'device-samples.jsonl')])
    try:
        with H3Session(args.model_path,range(8)) as session:
            report.update(phase='generating',runtime_identity=session.runtime_identity,
                          startup_seconds=session.startup_seconds,request_start_unix_seconds=time.time())
            destination.write_text(json.dumps(report,indent=2)+'\n')
            request=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),
                height=768,width=1344,num_frames=124,steps=50,seed=42,
                output=str(args.output_dir/'video.mp4'))
            report['requests'].append(session.generate(request,profile_transformer_path=args.output_dir/'kernels'))
        report.update(completed=True,phase='completed')
        return 0
    except Exception:
        report.update(error=traceback.format_exc(),phase='failed')
        print(report['error'],flush=True)
        return 1
    finally:
        monitor.terminate()
        try:
            monitor.wait(timeout=20)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()
        destination.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
