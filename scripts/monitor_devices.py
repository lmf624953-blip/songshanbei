#!/usr/bin/env python3
"""Sample driver-visible VRAM/use, including allocations outside Torch."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=2.)
    args=parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be at least one second')
    stop=threading.Event()
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,lambda *_:stop.set())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',buffering=1) as stream:
        while not stop.is_set():
            sample=dict(utc=datetime.now(timezone.utc).isoformat(),unix_seconds=time.time(),
                        monotonic_seconds=time.monotonic(),slurm_job_id=os.getenv('SLURM_JOB_ID'))
            try:
                result=subprocess.run(['rocm-smi','--showmeminfo','vram','--showuse','--json'],
                                      capture_output=True,text=True,timeout=15)
                sample['returncode']=result.returncode
                # Some vendor builds emit a warning before the JSON document.
                document=result.stdout[result.stdout.find('{'):]
                sample['devices']=json.loads(document)
                if result.returncode:
                    sample['stderr']=result.stderr[-2000:]
            except Exception as error:
                sample['error']=str(error)
            stream.write(json.dumps(sample)+'\n')
            stop.wait(args.interval)


if __name__=='__main__':
    main()
