"""NineToothed gated residual candidate reading per-token gates from a table."""
from functools import cache

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input, update, table, indices, component, output):
    arranged=input.flatten().tile((4096,))
    updated=update.flatten().tile((4096,))
    result=output.flatten().tile((4096,))
    palette=table.tile(table.shape).flatten().expand(arranged.shape)
    index=indices.tile(indices.shape).expand(arranged.shape)
    return arranged,updated,palette,index,component,result


def application(input, update, table, indices, component, output):
    rows=ntl.minimum(input.offsets(-2),input.source.shape[-2]-1)
    channels=ntl.minimum(input.offsets(-1),input.source.shape[-1]-1)
    selected=ntl.load(indices.data_ptr()+rows*indices.source.stride(0)).to(ntl.int32)
    offsets=selected*table.source.stride(0)+(component*input.source.shape[-1]+channels)*table.source.stride(1)
    gate=ntl.load(table.data_ptr()+offsets)
    product=(gate*update).to(input.dtype)
    output=(input+product).to(input.dtype)


@cache
def kernel(width,table_rows,component):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,
                   (nt.Tensor(shape=(None,width)),nt.Tensor(shape=(None,width)),
                    nt.Tensor(shape=(table_rows,6*width)),nt.Tensor(1),
                    nt.Tensor(0,constexpr=True,value=component),nt.Tensor(shape=(None,width))),
                   backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                   max_num_configs=1,enable_fp_fusion=False)


def gated_residual(input,update,table,indices,component=2):
    import torch
    if (input.ndim!=2 or input.shape!=update.shape or indices.shape!=(input.shape[0],)
            or table.ndim!=2 or table.shape[1]!=6*input.shape[1] or component not in (2,5)):
        raise ValueError('Gated residual shape/component mismatch')
    if (not input.is_cuda or input.dtype not in (torch.bfloat16,torch.float16)
            or any(t.device!=input.device for t in (update,table,indices))
            or any(t.dtype!=input.dtype for t in (update,table))
            or indices.dtype not in (torch.int32,torch.int64)):
        raise ValueError('Gated residual device/dtype mismatch')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        kernel(input.shape[1],table.shape[0],component)(input,update,table,indices,component,output)
    return output
