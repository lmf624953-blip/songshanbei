#!/usr/bin/env python3
"""Install the hash-verified auxiliary library required by DTK rocBLAS."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
record = json.loads((ROOT / 'env/native-runtime.json').read_text())
payload = ROOT / record['payload']
if hashlib.sha256(payload.read_bytes()).hexdigest() != record['sha256']:
    raise SystemExit('Native runtime payload hash mismatch')
directory = ROOT / '.local/lib'
directory.mkdir(parents=True, exist_ok=True)
target = directory / payload.name
if target.is_symlink():
    raise SystemExit(f'Refusing to replace a symlink: {target}')
if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != record['sha256']:
    shutil.copy2(payload, target)
alias = directory / record['soname']
if alias.is_symlink() and alias.readlink() == Path(target.name):
    pass
elif alias.exists() or alias.is_symlink():
    raise SystemExit(f'Existing native library alias differs: {alias}')
else:
    alias.symlink_to(target.name)
print(f'Native runtime verified: {alias}')
