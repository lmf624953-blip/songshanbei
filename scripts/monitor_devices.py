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


def host_memory(pid):
    """Read target process and cgroup memory without importing its runtime."""
    result={}
    process=Path('/proc')/str(pid)
    try:
        fields=('VmRSS','VmHWM','VmSize','VmSwap','Threads')
        result['process_status']={key:value.strip() for line in (process/'status').read_text().splitlines()
                                  if ':' in line for key,value in [line.split(':',1)] if key in fields}
        cgroups=(process/'cgroup').read_text().splitlines()
        roots=[]
        for line in cgroups:
            _,controllers,relative=line.split(':',2)
            if controllers=='':
                roots.append((Path('/sys/fs/cgroup')/relative.lstrip('/'),
                              ('memory.current','memory.peak','memory.max','memory.events')))
            elif 'memory' in controllers.split(','):
                roots.append((Path('/sys/fs/cgroup/memory')/relative.lstrip('/'),
                              ('memory.usage_in_bytes','memory.max_usage_in_bytes',
                               'memory.limit_in_bytes','memory.failcnt','memory.oom_control')))
        result['cgroup']={name:(root/name).read_text().strip()
                          for root,names in roots for name in names if (root/name).is_file()}
    except (OSError,ValueError) as error:
        result['error']=str(error)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--interval',type=float,default=2.)
    parser.add_argument('--pid',type=int,default=os.getppid(),help='Host process to monitor (default: parent)')
    parser.add_argument('--physical-devices',help='Comma-separated physical rocm-smi card indices to retain')
    args=parser.parse_args()
    if args.interval < 1:
        parser.error('interval must be at least one second')
    selected=None
    if args.physical_devices is not None:
        try:
            selected=[int(value) for value in args.physical_devices.split(',')]
        except ValueError:
            parser.error('physical-devices must be comma-separated integer indices')
        if not selected or min(selected)<0 or len(set(selected))!=len(selected):
            parser.error('physical-devices must be distinct nonnegative integer indices')
    stop=threading.Event()
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,lambda *_:stop.set())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',buffering=1) as stream:
        while not stop.is_set():
            sample=dict(utc=datetime.now(timezone.utc).isoformat(),unix_seconds=time.time(),
                        monotonic_seconds=time.monotonic(),slurm_job_id=os.getenv('SLURM_JOB_ID'),
                        requested_interval_seconds=args.interval,
                        physical_device_filter=selected,
                        host_memory=host_memory(args.pid))
            try:
                result=subprocess.run(['rocm-smi','--showmeminfo','vram','--showuse','--json'],
                                      capture_output=True,text=True,timeout=15)
                sample['returncode']=result.returncode
                # Some vendor builds emit a warning before the JSON document.
                document=result.stdout[result.stdout.find('{'):]
                sample['devices']=json.loads(document)
                if selected is not None:
                    expected={f'card{device}' for device in selected}
                    missing=expected-set(sample['devices'])
                    if missing:
                        raise ValueError(f'Driver report omits physical cards: {sorted(missing)}')
                    sample['devices']={key:value for key,value in sample['devices'].items() if key in expected}
                if result.returncode:
                    sample['stderr']=result.stderr[-2000:]
            except Exception as error:
                sample['error']=str(error)
            stream.write(json.dumps(sample)+'\n')
            stop.wait(args.interval)


if __name__=='__main__':
    main()
