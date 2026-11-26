#!/usr/bin/env python3
"""Start the complete optimized FL2VA candidate using the compatible CLI.

The restored h3_infer.py defaults remain available for controlled comparisons.
The complete profile must pass clean-release generation before submission.
"""
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    # Help/input validation must work without building a runtime or loading GPUs.
    if not sys.argv[1:] or any(arg in ('-h','--help','--check-inputs') for arg in sys.argv[1:]):
        return subprocess.call([sys.executable,str(ROOT/'scripts/h3_infer.py'),*sys.argv[1:]])
    from songshan_h3.runtime_profile import prepare
    runtime=prepare(ROOT)
    environment=os.environ.copy()
    environment['PYTHONPATH']=str(runtime/'src')+os.pathsep+environment.get('PYTHONPATH','')
    command=sys.argv[1]
    if command not in ('fl2va','batch'):
        raise SystemExit('Expected fl2va or batch; use --help for the compatible arguments')
    options=['--attention-policy=score-fp32-kpack2-causal',
             '--modulation-policy=ninetoothed-fused','--auxiliary-math-policy=ninetoothed-aux',
             '--vae-math-policy=ninetoothed-fl2va-vae-streaming',
             '--normalization-policy=ninetoothed-narrow']
    default_report=ROOT/'artifacts'/('optimized-factories-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
                                    +f'-{os.getpid()}.json')
    report=Path(environment.get('H3_KERNEL_FACTORY_REPORT',str(default_report)))
    report.parent.mkdir(parents=True,exist_ok=True)
    arguments=[sys.executable,'-u',str(ROOT/'scripts/with_stable_kernel_names.py'),
               '--report='+str(report),str(ROOT/'scripts/h3_infer.py'),command,
               *options,*sys.argv[2:]]
    print(f'Runtime profile: {runtime}',flush=True)
    # Runpy's stable-name wrapper receives the chosen runtime before any kernel
    # factory imports. exec also preserves SLURM signals and the actual exit code.
    os.execve(sys.executable,arguments,environment)


if __name__=='__main__':
    raise SystemExit(main())
