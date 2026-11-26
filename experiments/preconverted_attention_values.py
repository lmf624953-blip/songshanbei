"""Overflow-safe isolated probability precision, with NineToothed arithmetic.

Public Q/K/V and model weights keep BF16. Device integer flags select the
original BF16 path if any V value exceeds FP16 range. CPU code only reads the
small reduced flag vector to choose a kernel; it performs no floating math.
"""
from functools import cache
from collections import Counter
import json
import os
from pathlib import Path
import time
import ninetoothed as nt
import ninetoothed.language as ntl


def copy_arrangement(input,output):
    return input.flatten().tile((1024,)),output.flatten().tile((1024,))


def copy_application(input,output):
    output=input


def flag_arrangement(input,output):
    source=input.flatten().tile((8192,))
    result=output.tile((1,))
    result.dtype=result.dtype.squeeze(0)
    return source,result


def flag_application(input,output):
    peak=ntl.max(ntl.abs(input.to(ntl.float32)),0)
    safe=(peak<=65504.0)&((peak>=0.00006103515625)|(peak==0.0))
    output=ntl.where(safe,0,1)


def reduce_application(input,output):
    output=ntl.max(input,0)


@cache
def kernels():
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    options=dict(backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1)
    copy=nt.make(copy_arrangement,copy_application,(nt.Tensor(4),nt.Tensor(4)),**options)
    flags=nt.make(flag_arrangement,flag_application,
        (nt.Tensor(4,other=0),nt.Tensor(1,dtype=nt.int32)),**options)
    reduce=nt.make(flag_arrangement,reduce_application,
        (nt.Tensor(1,other=0,dtype=nt.int32),nt.Tensor(1,dtype=nt.int32)),**options)
    return copy,flags,reduce


def prepare_values(value):
    import torch
    half=torch.empty(value.shape,device=value.device,dtype=torch.float16)
    chunks=(value.numel()+8191)//8192
    flags=torch.empty(chunks,device=value.device,dtype=torch.int32)
    reduced=torch.empty((chunks+8191)//8192,device=value.device,dtype=torch.int32)
    copy,mark,reduce=kernels()
    copy(value,half)
    mark(value,flags)
    reduce(flags,reduced)
    return half,reduced


_routes=Counter()
_signatures=Counter()


def statistics():
    return dict(routes=dict(_routes),signatures=[dict(device=key[0],shapes=key[1],strides=key[2],
        dtype=key[3],calls=count) for key,count in _signatures.items()])


def _launch_impl(query,key,value,is_causal,scale,output):
    import torch
    from songshan_h3.attention_variants import make_variant
    if (query.shape[-1]!=128 or value.dtype not in (torch.bfloat16,torch.float16) or key.dtype!=query.dtype
            or query.dtype!=value.dtype or query.shape[:2]!=key.shape[:2]
            or key.shape!=value.shape or output.shape!=query.shape or output.dtype!=query.dtype
            or not query.is_cuda or any(t.device!=query.device for t in (key,value,output))):
        raise ValueError('Preconverted attention experiment requires equal-head 128-wide tensors')
    with torch.cuda.device(query.device):
        signature=(query.device.index,tuple(tuple(t.shape) for t in (query,key,value,output)),
                   tuple(tuple(t.stride()) for t in (query,key,value,output)),str(query.dtype))
        _signatures[signature]+=1
        if value.dtype==torch.float16:
            _routes['original_fp16']+=1
            return make_variant(128,score_scaling=True,kpack=2)(query,key,value,is_causal,scale,output)
        half,flags=prepare_values(value)
        unsafe=any(flags.cpu().tolist())
        _routes['original_bf16_range']+=int(unsafe)
        _routes['fp16_probability']+=int(not unsafe)
        make_variant(128,score_scaling=True,kpack=2)(
            query,key,value if unsafe else half,is_causal,scale,output)


def launch(query,key,value,is_causal,scale,output):
    try:return _launch_impl(query,key,value,is_causal,scale,output)
    except OSError as error:
        directory=Path(os.environ.get('H3_VALUE_CACHE_DIAGNOSTICS','artifacts/preconverted-cache-errors'))
        directory.mkdir(parents=True,exist_ok=True)
        frames=[]
        cursor=error.__traceback__
        while cursor is not None:
            frame=cursor.tb_frame;local=frame.f_locals
            record=dict(file=frame.f_code.co_filename,function=frame.f_code.co_name,line=cursor.tb_lineno)
            manager=local.get('fn_cache_manager')
            if manager is not None:
                record['cache_manager']=type(manager).__module__+'.'+type(manager).__qualname__
                record['cache_dir']=getattr(manager,'cache_dir',None)
            group=local.get('metadata_group')
            if isinstance(group,dict):record['metadata_group']={str(k):str(v) for k,v in group.items()}
            metadata=local.get('metadata_path')
            if metadata is not None:
                path=Path(metadata);record['metadata_path']=str(path)
                record['metadata_exists']=path.exists()
                record['directory_files']=[p.name for p in path.parent.iterdir()][:30] if path.parent.exists() else []
            frames.append(record);cursor=cursor.tb_next
        path=directory/f'cache-error-{os.getpid()}-{query.device.index}-{time.time_ns()}.json'
        path.write_text(json.dumps(dict(error=repr(error),filename=error.filename,frames=frames,
            statistics=statistics()),indent=2)+'\n')
        print('Preconverted cache error diagnostic:',path,flush=True)
        raise
