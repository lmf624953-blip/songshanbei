#!/usr/bin/env python3
"""先以真实packed长度验证P矩阵读取，不通过位模式就不计时。"""
import hashlib,json,os,runpy,sys
from pathlib import Path
from statistics import median
import torch

reference,candidate,output=map(Path,sys.argv[1:])
assert not output.exists()
code=Path(os.environ['H3_AUTOTUNE_CODE_ROOT'])
sys.path.insert(0,str(code/'optimization'))
load=runpy.run_path(str(code/'optimization/bench-attention.py'))['native_launcher']
base,variant=load(reference),load(candidate)
generator=torch.Generator(device='cuda').manual_seed(20261128)
result=dict(scope='单卡真实packed P矩阵读取初筛，全部包含V重排；不是模型或端到端成绩',complete=False,
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    reference_sha256=hashlib.sha256((reference/'dense-attention-packed.hsaco').read_bytes()).hexdigest(),
    candidate_sha256=hashlib.sha256((candidate/'dense-attention-packed.hsaco').read_bytes()).hexdigest(),records=[])
def save():output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for rows in (4097,27570):
    q,k=(torch.randn((1,rows,7,128),dtype=torch.bfloat16,device='cuda',generator=generator).transpose(1,2) for _ in range(2))
    v=torch.randn((1,rows,21,128),dtype=torch.bfloat16,device='cuda',generator=generator)[:,:,-7:].transpose(1,2)
    expected=torch.empty_like(q)
    storage=torch.full((1,rows+2,7,128),-19,dtype=torch.bfloat16,device='cuda')
    actual=storage[:,:rows].transpose(1,2)
    base(q,k,v,128**-.5,expected);variant(q,k,v,128**-.5,actual);torch.cuda.synchronize()
    bits=expected.view(torch.int16);observed=actual.view(torch.int16)
    exact=torch.equal(bits,observed)
    row=dict(rows=rows,exact=exact,tail_ok=bool((storage[:,-2:]==-19).all()),
        finite=bool(torch.isfinite(actual).all()),mismatches=int(torch.count_nonzero(bits!=observed)))
    result['records'].append(row);save();print(json.dumps(row),flush=True)
    if not exact or not row['tail_ok'] or not row['finite']:raise RuntimeError('P矩阵读取初筛失败，不进入计时')
    for _ in range(3):
        base(q,k,v,128**-.5,expected);variant(q,k,v,128**-.5,actual)
    torch.cuda.synchronize()
    def measure(launch,out):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record();launch(q,k,v,128**-.5,out);b.record();b.synchronize();return a.elapsed_time(b)
    pairs=[]
    for index in range(19):
        if index%2:
            fast=measure(variant,actual);slow=measure(base,expected)
        else:
            slow=measure(base,expected);fast=measure(variant,actual)
        pairs.append(dict(reference_ms=slow,candidate_ms=fast))
    assert torch.equal(expected.view(torch.int16),actual.view(torch.int16))
    row['pairs']=pairs
    row['reference_median_ms']=median(pair['reference_ms'] for pair in pairs)
    row['candidate_median_ms']=median(pair['candidate_ms'] for pair in pairs)
    row['paired_reduction_percent_median']=median(100*(1-pair['candidate_ms']/pair['reference_ms']) for pair in pairs)
    save();print(json.dumps({key:value for key,value in row.items() if key!='pairs'}),flush=True)
result['complete']=True;save()
