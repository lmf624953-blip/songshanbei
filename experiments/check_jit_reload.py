#!/usr/bin/env python3
"""Check ordinary NineToothed JIT artifacts across two independent processes."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import ninetoothed as nt
from ninetoothed.backends.core import Artifact,BuiltArtifact,Target
from ninetoothed.compiler import load_built_artifact
from ninetoothed.ir import ir_to_dict
from songshan_h3.compiler_compat import configure_hygon_compiler


def factory(name):
    if name=='attention':
        from songshan_h3.attention_variants import make_variant
        return make_variant(128,score_scaling=True,kpack=2)
    if name=='adaln':
        from songshan_h3.adaln_kernel import kernel
        return kernel(128,6,768,0)
    if name=='gate':
        from songshan_h3.gated_residual import kernel
        return kernel(128,6,2)
    if name=='linear':
        from songshan_h3.vae_kernels import linear_kernel
        return linear_kernel(128,384,True,False)
    if name=='norm':
        from songshan_h3.vae_kernels import norm_kernel
        return norm_kernel(128,True,True,True)
    if name=='euler':
        from songshan_h3.scheduler_kernel import kernel
        return kernel()
    raise ValueError(name)


def inputs(name,rows,strided,dtype):
    def rand(*shape):return torch.randn(*shape,device='cuda',dtype=dtype)
    x=rand(128,rows).t() if strided else rand(rows,128)
    if name=='attention':
        q=rand(1,rows,2,128).permute(0,2,1,3)
        k=rand(1,rows+4,2,128).permute(0,2,1,3)
        return [q,k,rand(*k.shape),False,128**-0.5,torch.empty_like(q)]
    if name=='adaln':
        return [x,rand(128),rand(6,768),torch.arange(rows,device='cuda')%6,1e-5,0,torch.empty_like(x)]
    if name=='gate':
        return [x,rand(rows,128),rand(6,768),torch.arange(rows,device='cuda')%6,2,torch.empty_like(x)]
    if name=='linear':
        return [x,rand(384,128),rand(384),True,False,torch.empty((rows,384),device='cuda',dtype=dtype)]
    if name=='norm':
        return [x,rand(128),rand(128),1e-5,True,True,True,torch.empty_like(x)]
    scalar=lambda value:torch.tensor(value,device='cuda',dtype=torch.float32)
    return [rand(rows,128),scalar(.8),x,scalar(.8),scalar(.75),torch.empty_like(x)]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('build','reload'),required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    report=dict(phase=args.phase,completed=False,checks=[],performance_claim=False,
                ninetoothed_source=nt.__file__)
    configure_hygon_compiler()
    if args.phase=='reload':
        def forbidden(*args,**kwargs):raise AssertionError('Reload invoked the NineToothed frontend')
        nt.make=forbidden
    try:
        with torch.inference_mode():
            for index,name in enumerate(('attention','adaln','gate','linear','norm','euler')):
                start=time.perf_counter()
                if args.phase=='build':
                    launch=factory(name)
                    built=launch._built_artifact
                    (args.output_dir/f'{name}.json').write_text(json.dumps(ir_to_dict(built),separators=(',',':')))
                else:
                    raw=json.loads((args.output_dir/f'{name}.json').read_text())
                    raw['source']['backend']=Target(raw['source']['backend'])
                    source=Artifact(**raw.pop('source'))
                    # Absolute original source paths are not needed to reload.
                    raw.update(source_path='/not-the-original-source.py',manifest_path='/not-the-original-manifest.json')
                    built=BuiltArtifact(source=source,**raw)
                    launch=load_built_artifact(built)
                    for bad in (replace(built,abi=dict(built.abi,outputs=['missing_output'])),):
                        try:load_built_artifact(bad)
                        except ValueError:pass
                        else:raise AssertionError('Mismatched ABI was accepted')
                preparation=time.perf_counter()-start
                checks=[]
                for variant,(rows,strided,dtype) in enumerate(((67,False,torch.bfloat16),(129,True,torch.bfloat16),(67,True,torch.float16))):
                    torch.manual_seed(310+100*index+variant)
                    values=inputs(name,rows,strided,dtype)
                    returned=launch(*values)
                    torch.cuda.synchronize()
                    assert returned is values[-1]
                    path=args.output_dir/f'{name}-{variant}.pt'
                    if args.phase=='build':torch.save(values[-1].cpu(),path)
                    else:
                        expected=torch.load(path,map_location='cpu',weights_only=True)
                        torch.testing.assert_close(values[-1].cpu(),expected,rtol=0,atol=0)
                    rejected=[]
                    for wrong in (values[:-1],[*values[:-1],None]):
                        try:launch(*wrong)
                        except (TypeError,ValueError) as error:rejected.append(type(error).__name__)
                        else:raise AssertionError('Invalid output binding was accepted')
                    checks.append(dict(rows=rows,strided=strided,dtype=str(dtype),invalid_bindings_rejected=rejected))
                report['checks'].append(dict(kernel=name,preparation_seconds=preparation,
                    source_sha256=hashlib.sha256(built.source.primary_source.encode()).hexdigest(),checks=checks))
                (args.output_dir/f'{args.phase}-report.json').write_text(json.dumps(report,indent=2)+'\n')
                print(name,args.phase,preparation,flush=True)
        report['completed']=True
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        (args.output_dir/f'{args.phase}-report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
