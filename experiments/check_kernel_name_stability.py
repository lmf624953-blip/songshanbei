import hashlib,json,time
from functools import partial
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
import ninetoothed as nt
from ninetoothed.compiler import DEFAULT_COMPILER,CompileRequest
from ninetoothed.compiler.cache import compilation_cache_key
from songshan_h3.decoder_fused_norm import arrangement,affine_application
from songshan_h3.compiler_compat import configure_hygon_compiler

configure_hygon_compiler()
results=[]
for named in (False,True):
    for epoch in (0,1):
        for _ in range(50):nt.Tensor(1)
        def tensor(index,**kwargs):
            return nt.Tensor(**kwargs,**({'name':f'probe_parameter_{index}'} if named else {}))
        tensors=(tensor(0,shape=(None,64),dtype=nt.float32,other=0),
                 tensor(1,shape=(64,),dtype=nt.float32),tensor(2,ndim=0,dtype=nt.float32),
                 tensor(3,shape=(None,64),dtype=nt.float32))
        request=CompileRequest(arrangement=partial(arrangement,block=64),application=affine_application,
            tensors=tensors,backend='triton',platform='hygon-bw1000',kernel_name='h3_name_stability_probe',
            num_warps=4,num_stages=1,max_num_configs=1)
        started=time.perf_counter()
        result=DEFAULT_COMPILER.compile(request)
        row=dict(named=named,epoch=epoch,source_sha256=hashlib.sha256(result.artifact.primary_source.encode()).hexdigest(),
                 compilation_cache_key=compilation_cache_key(result),compile_seconds=time.perf_counter()-started)
        results.append(row);print(json.dumps(row),flush=True)
report=dict(scope='Isolated compiler-source/cache-key experiment; no inference changes',results=results,
    unnamed_stable=results[0]['source_sha256']==results[1]['source_sha256'],
    named_stable=results[2]['source_sha256']==results[3]['source_sha256'],device_execution_verified=False)
(root/'artifacts/kernel-name-stability-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report),flush=True)
