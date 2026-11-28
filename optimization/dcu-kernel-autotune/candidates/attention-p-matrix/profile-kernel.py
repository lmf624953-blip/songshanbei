#!/usr/bin/env python3
"""独立PMC：已预热的正式P读取与矩阵读取，三对六次；不作正式计时。"""
import ctypes,hashlib,json,os,runpy,sys
from pathlib import Path
import torch

reference,candidate,output=map(Path,sys.argv[1:])
assert not output.exists()
code=Path(os.environ['H3_AUTOTUNE_CODE_ROOT']);sys.path.insert(0,str(code/'optimization'))
load=runpy.run_path(str(code/'optimization/bench-attention.py'))['native_launcher']
launchers=dict(reference=load(reference),candidate=load(candidate))
generator=torch.Generator(device='cuda').manual_seed(20261128)
n=27570
q,k=(torch.randn((1,n,7,128),device='cuda',dtype=torch.bfloat16,generator=generator).transpose(1,2) for _ in range(2))
v=torch.randn((1,n,21,128),device='cuda',dtype=torch.bfloat16,generator=generator)[:,:,-7:].transpose(1,2)
outputs={name:torch.empty_like(q) for name in launchers}
for _ in range(3):
    for name,launch in launchers.items():launch(q,k,v,128**-.5,outputs[name])
torch.cuda.synchronize();assert torch.equal(outputs['reference'].view(torch.int16),outputs['candidate'].view(torch.int16))
hip=ctypes.CDLL('libamdhip64.so');assert hip.hipProfilerStart()==0
order=['reference','candidate','candidate','reference','reference','candidate']
for name in order:launchers[name](q,k,v,128**-.5,outputs[name])
torch.cuda.synchronize();assert hip.hipProfilerStop()==0
assert torch.equal(outputs['reference'].view(torch.int16),outputs['candidate'].view(torch.int16))
result=dict(complete=True,scope='独立原生PMC六次，仅用于硬件诊断，非正式计时',order=order,bitwise_equal=True,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    reference_sha256=hashlib.sha256((reference/'dense-attention-packed.hsaco').read_bytes()).hexdigest(),
    candidate_sha256=hashlib.sha256((candidate/'dense-attention-packed.hsaco').read_bytes()).hexdigest())
output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
