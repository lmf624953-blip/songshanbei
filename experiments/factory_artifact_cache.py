"""Experimental cache of NineToothed generated programs, never model tensors."""
from enum import Enum
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def recipe_value(value):
    if value is None or type(value) in (bool,int,str):return [type(value).__name__,value]
    if type(value) is float:
        if not math.isfinite(value):raise TypeError('Nonfinite factory parameter')
        return ['float',value.hex()]
    if type(value) in (tuple,list):return [type(value).__name__,[recipe_value(x) for x in value]]
    if type(value) is dict and all(type(k) is str for k in value):
        return ['dict',[[k,recipe_value(v)] for k,v in sorted(value.items())]]
    if isinstance(value,Enum):return ['enum',type(value).__module__,type(value).__qualname__,recipe_value(value.value)]
    import torch
    if isinstance(value,torch.dtype):return ['torch.dtype',str(value)]
    raise TypeError('Factory cache accepts static primitive parameters only')


def encode(value):
    from ninetoothed.compiler.runtime import Handle
    from ninetoothed.ir import ir_to_dict
    if isinstance(value,Handle):
        if value._built_artifact.binary_path is not None:raise TypeError('Only JIT sources are cached')
        return dict(kind='kernel',built=ir_to_dict(value._built_artifact),
                    source_sha256=hashlib.sha256(value._artifact.primary_source.encode()).hexdigest())
    if type(value) in (tuple,list):return dict(kind=type(value).__name__,items=[encode(x) for x in value])
    if type(value) is dict and all(type(k) is str for k in value):
        return dict(kind='dict',items={k:encode(v) for k,v in value.items()})
    raise TypeError('Factory result is not a fixed kernel tree')


def decode(value):
    from ninetoothed.backends.core import Artifact,BuiltArtifact,Target
    from ninetoothed.compiler import load_built_artifact
    if value['kind']=='kernel':
        raw=dict(value['built']);source=dict(raw.pop('source'));source['backend']=Target(source['backend'])
        artifact=Artifact(**source)
        if hashlib.sha256(artifact.primary_source.encode()).hexdigest()!=value['source_sha256']:
            raise ValueError('Generated source checksum mismatch')
        built=BuiltArtifact(source=artifact,**raw)
        launch=load_built_artifact(built)
        launch._artifact=artifact
        launch._built_artifact=built
        return launch
    items=value['items']
    if value['kind']=='dict':return {k:decode(v) for k,v in items.items()}
    if value['kind']=='tuple':return tuple(decode(x) for x in items)
    if value['kind']=='list':return [decode(x) for x in items]
    raise ValueError('Unknown kernel tree format')


class FactoryArtifacts:
    def __init__(self,root,destination,wrapper):
        import ninetoothed
        import torch,triton
        from songshan_h3.compiler_compat import configure_hygon_compiler
        compiler=configure_hygon_compiler()
        nt_root=Path(ninetoothed.__file__).resolve().parent
        identity=dict(schema=1,project_python={p.name:digest(p) for p in sorted((root/'songshan_h3').glob('*.py'))},
            runtime_python={str(p.relative_to(nt_root)):digest(p) for p in sorted(nt_root.rglob('*.py'))},
            cache_implementation=digest(Path(__file__)),wrapper=digest(wrapper),torch=torch.__version__,
            triton=triton.__version__,backend=compiler['backend_sha256'],
            architecture=os.environ.get('HYGON_ARCH'),llvm17=compiler['enabled'])
        self.fingerprint=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        self.directory=destination/self.fingerprint
        self.directory.mkdir(parents=True,exist_ok=True)
        self.events=[]

    def get(self,label,values,keywords,factory):
        try:key=recipe_value(dict(factory=label,positional=values,keywords=keywords))
        except TypeError:
            self.events.append(dict(factory=label,status='uncached_dynamic_parameter'))
            return factory()
        key=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
        path=self.directory/(key+'.json')
        def read():
            raw=json.loads(path.read_text())
            if raw['fingerprint']!=self.fingerprint or raw['recipe']!=key:raise ValueError('Factory recipe mismatch')
            result=decode(raw['kernel_tree'])
            self.events.append(dict(factory=label,status='hit',recipe=key))
            return result
        if path.exists():
            try:return read()
            except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError):
                self.events.append(dict(factory=label,status='invalid_cache_rebuilt',recipe=key))
        with path.with_suffix('.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists():
                try:return read()
                except (OSError,ValueError,KeyError,TypeError,json.JSONDecodeError):pass
            result=factory()
            try:tree=encode(result)
            except TypeError:
                self.events.append(dict(factory=label,status='uncached_result',recipe=key))
                return result
            payload=dict(fingerprint=self.fingerprint,recipe=key,kernel_tree=tree)
            descriptor,temporary=tempfile.mkstemp(prefix='.h3-artifact-',dir=self.directory)
            try:
                with os.fdopen(descriptor,'w') as stream:json.dump(payload,stream,separators=(',',':'))
                os.replace(temporary,path)
            finally:
                try:os.unlink(temporary)
                except OSError:pass
            self.events.append(dict(factory=label,status='compiled',recipe=key))
            return result
