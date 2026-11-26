import ast
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import hashlib,json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import ninetoothed as nt
from ninetoothed import naming
import ninetoothed.tensor as tensor_module
from ninetoothed.compiler import DEFAULT_COMPILER,CompileRequest
from ninetoothed.compiler.cache import compilation_cache_key
from songshan_h3.compiler_compat import configure_hygon_compiler
from songshan_h3.decoder_fused_norm import arrangement,affine_application

configure_hygon_compiler()
patched=nt.Tensor.__init__
tree=ast.parse((root/'sources/ninetoothed-build/src/ninetoothed/tensor.py').read_text())
original_init=next(node for cls in tree.body if isinstance(cls,ast.ClassDef) and cls.name=='Tensor'
    for node in cls.body if isinstance(node,ast.FunctionDef) and node.name=='__init__')
module=ast.Module(body=[original_init],type_ignores=[])
namespace=dict(vars(tensor_module))
exec(compile(ast.fix_missing_locations(module),'<unmodified-tensor-constructor>','exec'),namespace)
original=namespace['__init__']
def compile_rms():
    tensors=(nt.Tensor(shape=(None,64),dtype=nt.float32,other=0),nt.Tensor(shape=(64,),dtype=nt.float32),
        nt.Tensor(0,dtype=nt.float32),nt.Tensor(shape=(None,64),dtype=nt.float32))
    result=DEFAULT_COMPILER.compile(CompileRequest(arrangement=partial(arrangement,block=64),
        application=affine_application,tensors=tensors,backend='triton',platform='hygon-bw1000',
        kernel_name='h3_scoped_names_probe',num_warps=4,num_stages=1,max_num_configs=1))
    return dict(source_sha256=hashlib.sha256(result.artifact.primary_source.encode()).hexdigest(),
                compilation_cache_key=compilation_cache_key(result))
try:
    nt.Tensor.__init__=original;nt.Tensor.num_instances=10000
    before=compile_rms()
finally:
    nt.Tensor.__init__=patched
nt.Tensor.num_instances=10000
after=compile_rms()
assert before==after,(before,after)
scoped=[]
for _ in range(2):
    for _ in range(83):nt.Tensor(1)
    with naming.tensor_names('h3_scope_probe'):
        scoped.append(compile_rms())
assert scoped[0]==scoped[1]
with naming.tensor_names('outer'):
    a=nt.Tensor(1).name
    with naming.tensor_names('inner'):
        inner=nt.Tensor(1).name
        assert nt.Tensor(1,name='explicit').name=='explicit'
    b=nt.Tensor(1).name
assert a=='ninetoothed_outer_tensor_0' and b=='ninetoothed_outer_tensor_1' and inner=='ninetoothed_inner_tensor_0'
try:
    with naming.tensor_names('exception_scope'):
        raise RuntimeError('probe')
except RuntimeError:pass
assert naming._scoped_tensor_name() is None
def thread_probe(_):
    with naming.tensor_names('thread_probe'):
        return [nt.Tensor(1).name for _ in range(4)]
with ThreadPoolExecutor(max_workers=4) as pool:
    names=list(pool.map(thread_probe,range(16)))
assert all(item==names[0] for item in names)
report=dict(passed=True,unscoped_source_and_key_unchanged=True,scoped_source_and_key_stable=True,
    nested_exception_and_thread_isolation_passed=True,checks=dict(unscoped=after,scoped=scoped[0]),
    default_inference_changed=False,device_execution_verified=False)
(root/'artifacts/scoped-tensor-names-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2),flush=True)
