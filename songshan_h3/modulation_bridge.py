"""Optional native H3 modulation dispatch; all numerical work uses NineToothed."""
import torch
import os

from .adaln_kernel import kernel as rms_kernel
from .gated_residual import kernel as gate_kernel


def rms(out,input,weight,table,indices,epsilon,component,stream):
    width=input.shape[-1]
    rows=input.numel()//width
    input=input.view(rows,width)
    out=out.view(rows,width)
    with torch.cuda.device(input.device),torch.cuda.stream(torch.cuda.ExternalStream(stream,device=input.device)):
        rms_kernel(width,*table.shape,component)(input,weight,table,indices,float(epsilon),component,out)


def gate(out,input,update,table,indices,component,stream):
    width=input.shape[-1]
    rows=input.numel()//width
    input=input.view(rows,width)
    update=update.view(rows,width)
    out=out.view(rows,width)
    with torch.cuda.device(input.device),torch.cuda.stream(torch.cuda.ExternalStream(stream,device=input.device)):
        gate_kernel(width,table.shape[0],component)(input,update,table,indices,component,out)


def install():
    import infinicore
    from . import _modulation_bridge
    for component in (0,3):
        rms_kernel(5376,6,32256,component)
    for component in (2,5):
        gate_kernel(5376,6,component)
    _modulation_bridge.register_hygon()


_installed=False


def configure(policy):
    global _installed
    if policy not in ('restored','ninetoothed-fused'):
        raise ValueError(f'Unknown modulation policy: {policy}')
    if policy == 'ninetoothed-fused':
        from infinilm.lib import _infinilm
        if not getattr(_infinilm,'h3_fused_modulation_supported',False):
            raise RuntimeError('The loaded InfiniLM library lacks fused modulation hooks; rebuild the experimental source')
        if not _installed:
            install()
            _installed=True
    os.environ['SONGSHAN_H3_FUSED_MODULATION']='1' if policy=='ninetoothed-fused' else '0'
