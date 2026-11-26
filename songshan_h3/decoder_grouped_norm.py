"""Opt-in use of NineToothed's independent reduction row grouping pass."""
from dataclasses import replace
from functools import cache,partial

import ninetoothed as nt
from ninetoothed.compiler.passes import default_spec
from .decoder_fused_norm import plain_application


def arrangement(input,weight,epsilon,output,*,rows,block):
    source=input.tile((rows,block))
    weights=weight.tile((block,)).expand((source.shape[0],-1))
    return source,weights,epsilon,output.tile((rows,block))


@cache
def kernel(width,affine,rows,row_count):
    if width!=64 or affine:
        raise ValueError('Grouped decoder RMS is validated only for non-affine 64-wide heads')
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    name='ssa.group_reduction_rows'
    spec=default_spec('triton')
    at=spec.passes.index('ssa.select_schedule')+1
    spec=replace(spec,passes=(*spec.passes[:at],name,*spec.passes[at:]))
    return nt.make(partial(arrangement,rows=rows,block=1 << (width-1).bit_length()),
        plain_application,
        (nt.Tensor(shape=(row_count,width)),nt.Tensor(shape=(width,)),nt.Tensor(0,dtype=nt.float32),
         nt.Tensor(shape=(row_count,width))),backend='triton',platform='hygon-bw1000',pipeline=spec,
        pass_options={name:{'rows':rows}},num_warps=4,num_stages=1,max_num_configs=1)


def rms_to(input,weight,epsilon,dtype,*,rows=16):
    import torch
    width=input.shape[-1]
    affine=weight is not None
    if width!=64 or affine:
        raise ValueError('Grouped decoder RMS is validated only for non-affine 64-wide heads')
    if not affine:
        weight=torch.empty(width,device=input.device,dtype=torch.float32)
    if not input.is_cuda or input.dtype not in (torch.bfloat16,torch.float32) or weight.dtype!=torch.float32:
        raise ValueError('Grouped decoder RMS requires BF16/FP32 activations and FP32 weights')
    output=torch.empty(input.shape,device=input.device,dtype=dtype)
    with torch.cuda.device(input.device):
        kernel(width,affine,rows,input.numel()//width)(input.reshape(-1,width),weight,float(epsilon),output.view(-1,width))
    return output
