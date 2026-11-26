#!/usr/bin/env python3
"""Compare convolution layout construction on CPU; never materialize a kernel."""
import argparse
import cProfile
from functools import partial
import hashlib
import io
import json
from pathlib import Path
import pstats
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import ninetoothed as nt
from ninetoothed.naming import tensor_names
from ninetoothed.compiler.driver import CompileRequest,DEFAULT_COMPILER
from ntops.kernels import mm
from songshan_h3.conv3d_kernel import arrangement,application


def direct_arrangement(input,weight,bias,output,has_bias,*,stride,padding,dilation):
    matrix_layout=partial(mm.arrangement,block_size_m=32,block_size_n=64,block_size_k=32)
    patches=input.pad(((0,0),(0,0),*padding)).tile(
        (1,*weight.shape[1:]),strides=(-1,-1,*stride),dilation=(1,1,*dilation),floor_mode=True)
    patches=patches.squeeze(1)
    patches.dtype=patches.dtype.squeeze(0)
    patches=patches.ravel().flatten(end_dim=4).flatten(start_dim=1)
    matrix_weight=weight.flatten(start_dim=1).permute((1,0))
    matrix_output=output.permute((0,2,3,4,1)).flatten(end_dim=4)
    matrix_bias=bias[None,:,None,None,None].expand(
        (output.shape[0],-1,output.shape[2],output.shape[3],output.shape[4]))
    matrix_bias=matrix_bias.permute((0,2,3,4,1)).flatten(end_dim=4).tile((32,64))
    precision=nt.Tensor(0,constexpr=True,value=2)
    patches,matrix_weight,matrix_output,_=matrix_layout(patches,matrix_weight,matrix_output,precision)
    return patches,matrix_weight,matrix_bias,matrix_output,has_bias


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/conv-layout-compile-profile')
    parser.add_argument('--no-profile',action='store_true')
    args=parser.parse_args()
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    report=dict(passed=False,cases=[],device_execution_verified=False,
                default_model_source_changed=False,scope='CPU compiler construction; no runtime materialization')
    shapes=(((64,3,1,3,3),((0,0),(1,1),(1,1))),
            ((128,128,1,1,7),((0,0),(0,0),(3,3))),
            ((512,512,1,1,11),((0,0),(0,0),(5,5))))
    for index,(shape,padding) in enumerate(shapes):
        records=[]
        sources=[]
        abis=[]
        for label,layout in (('restored',arrangement),('direct',direct_arrangement)):
            profiler=cProfile.Profile()
            started=time.perf_counter()
            with tensor_names('h3_conv_compile_check'):
                tensors=(nt.Tensor(5),nt.Tensor(shape=shape),nt.Tensor(1),nt.Tensor(5),
                         nt.Tensor(0,constexpr=True,value=True))
                request=CompileRequest(arrangement=partial(layout,stride=(1,1,1),padding=padding,dilation=(1,1,1)),
                    application=application,tensors=tensors,backend='triton',platform='hygon-bw1000',
                    kernel_name=f'h3_conv_compile_check_{index}',num_warps=4,num_stages=1,max_num_configs=1,
                    backend_options=dict(kpack=2))
                compile_started=time.perf_counter()
                compilation=(DEFAULT_COMPILER.compile(request) if args.no_profile else
                             profiler.runcall(DEFAULT_COMPILER.compile,request))
                compile_seconds=time.perf_counter()-compile_started
            if not args.no_profile:
                profiler.dump_stats(str(output/f'{index}-{label}.prof'))
                stream=io.StringIO()
                pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(35)
                (output/f'{index}-{label}.txt').write_text(stream.getvalue())
            sources.append(compilation.artifact.primary_source)
            abis.append(compilation.artifact.metadata['launch_abi'])
            records.append(dict(label=label,wall_seconds=time.perf_counter()-started,
                compile_seconds=compile_seconds,profile_overhead_included=not args.no_profile,
                emitted_json_sha256={name:hashlib.sha256(source.encode()).hexdigest()
                    for name,source in compilation.artifact.sources.items() if name.endswith('.json')},
                emitted_json_logical_sha256={name:hashlib.sha256(json.dumps(json.loads(source),
                    sort_keys=True,separators=(',',':')).encode()).hexdigest()
                    for name,source in compilation.artifact.sources.items() if name.endswith('.json')},
                source_sha256=hashlib.sha256(sources[-1].encode()).hexdigest()))
        same=sources[0]==sources[1] and abis[0]==abis[1]
        report['cases'].append(dict(weight_shape=shape,records=records,source_and_abi_identical=same))
        print(json.dumps(report['cases'][-1]),flush=True)
        (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        assert same
    report['passed']=True
    report['ninetoothed_source']=nt.__file__
    try:
        from ninetoothed.ir.kernel import _parse_index_expression_text
    except ImportError:
        report['index_parse_cache']=None
    else:
        report['index_parse_cache']=_parse_index_expression_text.cache_info()._asdict()
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
