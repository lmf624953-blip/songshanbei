#!/usr/bin/env python3
"""Stage verified system-package headers needed by the vendor Torch C++ API."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
record = json.loads((ROOT/'env/native-build-headers.json').read_text())
marker = 'downloads/native/torch-build-headers/include/'
for item in record['files']:
    source = ROOT/item['path']
    if hashlib.sha256(source.read_bytes()).hexdigest() != item['sha256']:
        raise SystemExit(f'Build header payload differs: {source}')
    if not item['path'].startswith(marker):
        continue
    target = ROOT/'.local/include'/item['path'].removeprefix(marker)
    if target.is_symlink():
        raise SystemExit(f'Refusing to overwrite a build header symlink: {target}')
    target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(source,target)
print('Verified Torch auxiliary build headers:',ROOT/'.local/include')
