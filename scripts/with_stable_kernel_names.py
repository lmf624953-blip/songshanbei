"""Run an entry point with reproducible NineToothed kernel factory names."""
import argparse
from functools import cache,wraps
import functools
import hashlib
import importlib
import json
from pathlib import Path
import re
import runpy
import sys
import time

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--report',type=Path,required=True)
parser.add_argument('--jitter',type=int,default=0)
parser.add_argument('script',type=Path)
parser.add_argument('arguments',nargs=argparse.REMAINDER)
args=parser.parse_args()
import ninetoothed as nt
from ninetoothed.naming import tensor_names

for _ in range(args.jitter):nt.Tensor(1)
records=[]
prefixes={}
def record(value,label):
    if hasattr(value,'_artifact'):
        records.append(dict(factory=label,source_sha256=hashlib.sha256(value._artifact.primary_source.encode()).hexdigest(),
            compilation_cache_key=value._built_artifact.cache_key))
    elif isinstance(value,dict):
        for item in value.values():record(item,label)
    elif isinstance(value,(tuple,list)):
        for item in value:record(item,label)
def scoped_factory(original,label):
    prefix='h3'+hashlib.sha256(label.encode()).hexdigest()[:8]
    assert prefix not in prefixes or prefixes[prefix]==label
    prefixes[prefix]=label
    @cache
    @wraps(original)
    def wrapped(*values,**keywords):
        with tensor_names(prefix):
            result=original(*values,**keywords)
        record(result,label)
        return result
    return wrapped
for path in sorted((root/'songshan_h3').glob('*.py')):
    text=path.read_text()
    if not re.search(r'\b(?:nt|ninetoothed)\.make\(',text):continue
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
    report=dict(wall_seconds=time.perf_counter()-started,exit_code=code,ninetoothed_source=nt.__file__,
        jitter=args.jitter,factories=prefixes,compilations=records,default_inference_changed=False)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
if code:raise SystemExit(code)
