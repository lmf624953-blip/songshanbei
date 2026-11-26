"""Build and verify an isolated immutable NineToothed deployment profile."""
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def python_sources(root):
    return {str(path.relative_to(root)):hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((root/'src').rglob('*.py'))}


def prepare(root):
    root=Path(root).resolve()
    baseline=root/'sources/ninetoothed-build'
    if not (baseline/'src/ninetoothed/__init__.py').is_file():
        raise RuntimeError('Rebuild the offline dependencies before starting the optimized entry')
    patches=[root/'experiments/ninetoothed'/name for name in (
        '0004-rebindable-invocation-metadata-cache.patch',
        '0005-standard-parameter-metadata-cache.patch',
        '0006-scoped-tensor-names.patch',
        '0007-release-dry-run-tensor-captures.patch',
        '0009-compact-emitted-metadata-json.patch')]
    inputs=dict(baseline_python=python_sources(baseline),patches={
        path.name:hashlib.sha256(path.read_bytes()).hexdigest() for path in patches})
    fingerprint=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    destination=root/'sources'/f'ninetoothed-profile-{fingerprint[:20]}'
    lock=root/'sources/.ninetoothed-profile.lock'
    with lock.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if not destination.exists():
            with tempfile.TemporaryDirectory(prefix='.h3-profile-',dir=root/'sources') as temporary:
                staged=Path(temporary)/'runtime'
                result=subprocess.run([sys.executable,str(root/'scripts/prepare_metadata_cache_experiment.py'),
                    '--destination='+str(staged),'--standard-parameters','--stable-tensor-names',
                    '--release-dry-run-tensors','--compact-metadata-json'],check=True,capture_output=True,text=True)
                manifest=dict(input_fingerprint=fingerprint,inputs=inputs,
                    python_sha256=python_sources(staged),recipe=json.loads(result.stdout))
                (staged/'h3-profile.json').write_text(json.dumps(manifest,indent=2)+'\n')
                staged.rename(destination)
        manifest=json.loads((destination/'h3-profile.json').read_text())
        if manifest['input_fingerprint']!=fingerprint or manifest['inputs']!=inputs:
            raise RuntimeError(f'Unexpected runtime recipe: {destination}')
        if manifest['python_sha256']!=python_sources(destination):
            raise RuntimeError(f'Runtime source changed after preparation: {destination}')
    return destination
