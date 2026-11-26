#!/usr/bin/env python3
"""Experimental stable factory names plus checked generated-source persistence."""
import argparse
from functools import cache,wraps
import functools
import hashlib
import importlib
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import sys
import time

IMPLEMENTATION_ROOT=Path(__file__).resolve().parents[1]
ROOT=Path(os.environ.get('H3_PROJECT_ROOT',str(IMPLEMENTATION_ROOT))).resolve()
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('_h3_factory_artifact_cache',IMPLEMENTATION_ROOT/'experiments/factory_artifact_cache.py')
helper=importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)
FactoryArtifacts=helper.FactoryArtifacts

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--cache',type=Path,required=True)
parser.add_argument('--jitter',type=int,default=0)
parser.add_argument('script',type=Path)
parser.add_argument('arguments',nargs=argparse.REMAINDER)
args=parser.parse_args()
import ninetoothed as nt
from ninetoothed.naming import tensor_names

artifacts=FactoryArtifacts(ROOT,args.cache,Path(__file__))
for _ in range(args.jitter):nt.Tensor(1)
prefixes={}
def scoped_factory(original,label):
    prefix='h3'+hashlib.sha256(label.encode()).hexdigest()[:8]
    assert prefix not in prefixes or prefixes[prefix]==label
    prefixes[prefix]=label
    @cache
    @wraps(original)
    def wrapped(*values,**keywords):
        def generate():
            with tensor_names(prefix):return original(*values,**keywords)
        return artifacts.get(label,values,keywords,generate)
    return wrapped
for path in sorted((ROOT/'songshan_h3').glob('*.py')):
    if not re.search(r'\b(?:nt|ninetoothed)\.make\(',path.read_text()):continue
    module=importlib.import_module('songshan_h3.'+path.stem)
    for name,value in tuple(vars(module).items()):
        if isinstance(value,functools._lru_cache_wrapper) and value.__module__==module.__name__:
            setattr(module,name,scoped_factory(value.__wrapped__,module.__name__+'.'+name))
started=time.perf_counter()
code=0
try:
    sys.argv=[str(args.script),*args.arguments]
    runpy.run_path(str(args.script),run_name='__main__')
except SystemExit as exc:
    code=exc.code or 0
except BaseException:
    code=1
    raise
finally:
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(dict(wall_seconds=time.perf_counter()-started,exit_code=code,
        fingerprint=artifacts.fingerprint,events=artifacts.events,jitter=args.jitter,
        inference_defaults_changed=False),indent=2)+'\n')
if code:raise SystemExit(code)
