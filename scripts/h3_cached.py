#!/usr/bin/env python3
"""Compatible optimized FL2VA entry with persistent generated-program reuse.

The cache stores NineToothed source and ABI records. Every request still
reloads or retains the requested weights and computes all model operations.
"""
from datetime import datetime,timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(os.environ.get('H3_PROJECT_ROOT',str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0,str(ROOT))


def prepare_runtime(root):
    from songshan_h3.runtime_profile import python_sources
    root=Path(root).resolve()
    baseline=root/'sources/ninetoothed-build'
    patches=[root/'experiments/ninetoothed'/name for name in (
        '0004-rebindable-invocation-metadata-cache.patch','0005-standard-parameter-metadata-cache.patch',
        '0006-scoped-tensor-names.patch','0007-release-dry-run-tensor-captures.patch',
        '0009-compact-emitted-metadata-json.patch','0010-reload-ordinary-triton-jit-artifacts.patch')]
    inputs=dict(baseline_python=python_sources(baseline),patches={
        path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in patches})
    fingerprint=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    destination=root/'sources'/f'ninetoothed-cached-profile-{fingerprint[:20]}'
    with (root/'sources/.ninetoothed-cached-profile.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if not destination.exists():
            with tempfile.TemporaryDirectory(prefix='.h3-cached-profile-',dir=root/'sources') as temporary:
                staged=Path(temporary)/'runtime'
                result=subprocess.run([sys.executable,str(root/'scripts/prepare_metadata_cache_experiment.py'),
                    '--destination='+str(staged),'--standard-parameters','--stable-tensor-names',
                    '--release-dry-run-tensors','--compact-metadata-json','--reload-jit-artifacts'],
                    check=True,capture_output=True,text=True)
                manifest=dict(input_fingerprint=fingerprint,inputs=inputs,
                    python_sha256=python_sources(staged),recipe=json.loads(result.stdout))
                (staged/'h3-profile.json').write_text(json.dumps(manifest,indent=2)+'\n')
                staged.rename(destination)
        manifest=json.loads((destination/'h3-profile.json').read_text())
        if manifest['input_fingerprint']!=fingerprint or manifest['inputs']!=inputs:
            raise RuntimeError(f'Unexpected cached runtime recipe: {destination}')
        if manifest['python_sha256']!=python_sources(destination):
            raise RuntimeError(f'Cached runtime source changed: {destination}')
    return destination


def main():
    if not sys.argv[1:] or any(arg in ('-h','--help','--check-inputs') for arg in sys.argv[1:]):
        return subprocess.call([sys.executable,str(ROOT/'scripts/h3_infer.py'),*sys.argv[1:]])
    command=sys.argv[1]
    if command not in ('fl2va','batch'):raise SystemExit('Expected fl2va or batch; use --help')
    runtime=prepare_runtime(ROOT)
    environment=os.environ.copy()
    environment['PYTHONPATH']=str(runtime/'src')+os.pathsep+environment.get('PYTHONPATH','')
    environment['H3_PROJECT_ROOT']=str(ROOT)
    cache=Path(environment.get('H3_KERNEL_PROGRAM_CACHE',str(ROOT/'.cache/h3-generated-programs')))
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+f'-{os.getpid()}'
    report=Path(environment.get('H3_KERNEL_FACTORY_REPORT',str(ROOT/'artifacts'/f'cached-factories-{stamp}.json')))
    report.parent.mkdir(parents=True,exist_ok=True)
    identity=dict(project=str(ROOT),runtime=str(runtime),generated_program_cache=str(cache),
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        generated_results_reused=False,activation_cache=False)
    (report.parent/(report.name+'.startup.json')).write_text(json.dumps(identity,indent=2)+'\n')
    options=['--attention-policy=score-fp32-kpack2-causal','--modulation-policy=ninetoothed-fused',
        '--auxiliary-math-policy=ninetoothed-aux','--vae-math-policy=ninetoothed-fl2va-vae-streaming',
        '--normalization-policy=ninetoothed-narrow']
    arguments=[sys.executable,'-u',str(ROOT/'experiments/with_persistent_factories.py'),
        '--report='+str(report),'--cache='+str(cache),str(ROOT/'scripts/h3_infer.py'),command,
        *options,*sys.argv[2:]]
    print(f'Compiled program reuse: {cache}',flush=True)
    os.execve(sys.executable,arguments,environment)


if __name__=='__main__':raise SystemExit(main())
