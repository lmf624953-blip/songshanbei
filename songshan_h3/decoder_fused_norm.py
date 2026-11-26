"""Fuse decoder activation conversions with the existing NineToothed FP32 RMS."""


def rms_to(input,weight,epsilon,dtype):
    import torch
    from .vae_kernels import norm_kernel
    if (not input.is_cuda or input.ndim<2 or input.dtype not in (torch.bfloat16,torch.float32)
            or dtype not in (torch.bfloat16,torch.float32)):
        raise ValueError('Decoder fused RMS supports BF16/FP32 activation input/output')
    width=input.shape[-1]
    has_weight=weight is not None
    if weight is None:
        weight=torch.empty(width,device=input.device,dtype=torch.float32)
    if weight.shape!=(width,) or weight.device!=input.device or weight.dtype!=torch.float32:
        raise ValueError('Decoder fused RMS affine parameters must stay FP32')
    bias=torch.empty_like(weight)
    output=torch.empty(input.shape,device=input.device,dtype=dtype)
    with torch.cuda.device(input.device):
        norm_kernel(width,False,False,has_weight)(input.reshape(-1,width),weight,bias,
            float(epsilon),False,False,has_weight,output.view(-1,width))
    return output
