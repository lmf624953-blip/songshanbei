"""Large H3 Q/K RMS with noncontiguous packed QKV views and original-policy restoration."""
from functools import cache
import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input,weight,epsilon,output):
    source=input.tile((1,1,128))
    weights=weight[None,None,:].expand((input.shape[0],input.shape[1],-1)).tile((1,1,128))
    result=output.tile((1,1,128))
    for tensor in (source,weights,result):
        tensor.dtype=tensor.dtype.squeeze((0,1))
    return source,weights,epsilon,result


def application(input,weight,epsilon,output):
    values=input.to(ntl.float32)
    inverse=ntl.rsqrt(ntl.sum(values*values,0)/128.0+epsilon)
    output=values*inverse*weight.to(ntl.float32)


@cache
def kernel():
    from songshan_h3.compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(arrangement,application,
        (nt.Tensor(shape=(None,None,128),other=0),nt.Tensor(shape=(128,)),
         nt.Tensor(0,dtype=nt.float32),nt.Tensor(shape=(None,None,128))),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
        max_num_configs=1,enable_fp_fusion=False)


def launch(out,input,weight,epsilon,stream):
    import torch
    if (input.ndim!=3 or input.shape[-1]!=128 or input.dtype!=torch.bfloat16
            or input.stride(-1)!=1 or out.shape!=input.shape or out.dtype!=input.dtype
            or weight.shape!=(128,) or any(t.device!=input.device for t in (out,weight))):
        raise ValueError('Unsupported experimental narrow RMS binding')
    with torch.cuda.device(input.device),torch.cuda.stream(torch.cuda.ExternalStream(stream,device=input.device)):
        kernel()(input,weight,float(epsilon),out)


def install():
    import infinicore
    from . import _narrow_rms_bridge as bridge
    kernel()
    from triton.runtime import driver
    driver.active.get_current_target()
    bridge.install()
    return bridge


_bridge=None

def configure(policy):
    global _bridge
    if policy not in ('restored','ninetoothed-narrow'):
        raise ValueError(f'Unknown normalization policy: {policy}')
    if policy=='ninetoothed-narrow' and _bridge is None:
        _bridge=install()
    if _bridge is not None:
        _bridge.enable(policy=='ninetoothed-narrow')


def counts():
    return tuple(_bridge.counts()) if _bridge is not None else (0,0)
