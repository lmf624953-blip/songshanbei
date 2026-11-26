#!/usr/bin/env python3
"""Stage the pinned NineToothed source and apply project compiler patches."""
import json
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
storage = Path(os.environ['SONGSHAN_STORAGE'])
source = storage / 'sources/ninetoothed'
expected = json.loads((ROOT/'env/source-pins.json').read_text())['ninetoothed']['commit']
def revision(path):
    return subprocess.check_output(['git','-C',str(path),'rev-parse','HEAD'],text=True).strip()
if revision(source) != expected:
    raise SystemExit('Pristine NineToothed source revision differs')
destination = ROOT / 'sources/ninetoothed-build'
if not destination.exists():
    destination.parent.mkdir(exist_ok=True)
    temporary = destination.with_name(destination.name+f'.staging.{os.getpid()}')
    shutil.copytree(source,temporary,symlinks=True)
    temporary.rename(destination)
if revision(destination) != expected:
    raise SystemExit('Existing NineToothed build copy revision differs; retained')
for patch in sorted((ROOT/'patches/ninetoothed').glob('*.patch')):
    command=['git','-C',str(destination),'apply']
    if subprocess.run([*command,'--reverse','--check',str(patch)],capture_output=True).returncode == 0:
        print('NineToothed patch already applied:',patch.name)
    else:
        subprocess.run([*command,'--check',str(patch)],check=True)
        subprocess.run([*command,str(patch)],check=True)
        print('Applied NineToothed patch:',patch.name)
print('NineToothed compiler source:',destination)
