"""NineToothed implicit-GEMM 3-D convolution candidate for the video encoder.

Generalizes the pinned Apache-2.0 ntops conv2d arrangement to five dimensions.
No im2col buffer or third-party numerical convolution is used.
"""
import copy
from functools import cache, partial

import ninetoothed as nt
import ninetoothed.language as ntl
from ntops.kernels import mm


def arrangement(input, weight, bias, output, has_bias, *, stride, padding, dilation):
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
    matrix_bias=matrix_bias.permute((0,2,3,4,1)).flatten(end_dim=4)
    precision=nt.Tensor(0,constexpr=True,value=2)
    _,_,matrix_bias,_=matrix_layout(copy.deepcopy(patches),copy.deepcopy(matrix_weight),
                                    matrix_bias,copy.deepcopy(precision))
    patches,matrix_weight,matrix_output,_=matrix_layout(patches,matrix_weight,matrix_output,precision)
    return patches,matrix_weight,matrix_bias,matrix_output,has_bias


def application(input, weight, bias, output, has_bias):
    accumulator=ntl.zeros(output.shape,dtype=ntl.float32)
    for k in range(input.shape[0]):
        accumulator += ntl.dot(input[k],weight[k],input_precision='ieee')
    if has_bias:
        accumulator += bias
    output=accumulator


@cache
def kernel(weight_shape, stride, padding, dilation, has_bias):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    layout=partial(arrangement,stride=stride,padding=padding,dilation=dilation)
    # The constant filter dimensions define the implicit-GEMM reduction.
    tensors=(nt.Tensor(5),nt.Tensor(shape=weight_shape),nt.Tensor(1),nt.Tensor(5),
             nt.Tensor(0,constexpr=True,value=has_bias))
    return nt.make(layout,application,tensors,backend='triton',platform='hygon-bw1000',
                   num_warps=4,num_stages=1,max_num_configs=1,kpack=2)


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1):
    import torch
    def triple(value):
        return (value,)*3 if isinstance(value,int) else tuple(value)
    stride,dilation=triple(stride),triple(dilation)
    if isinstance(padding,int):
        padding=((padding,padding),)*3
    else:
        padding=tuple((value,value) if isinstance(value,int) else tuple(value) for value in padding)
    if (len(stride)!=3 or len(dilation)!=3 or len(padding)!=3
            or any(x<1 for x in (*stride,*dilation))
            or any(len(pair)!=2 or min(pair)<0 for pair in padding)):
        raise ValueError('Invalid convolution stride/padding/dilation')
    if (input.ndim!=5 or weight.ndim!=5 or input.shape[1]!=weight.shape[1]
            or input.dtype not in (torch.float16,torch.bfloat16,torch.float32) or weight.dtype!=input.dtype
            or not input.is_cuda or weight.device!=input.device):
        raise ValueError('Convolution expects compatible NCTHW device tensors in BF16/FP16/FP32')
    dimensions=tuple((size+sum(pad)-dil*(width-1)-1)//step+1 for size,pad,dil,width,step in
                     zip(input.shape[2:],padding,dilation,weight.shape[2:],stride))
    if min(dimensions)<=0:
        raise ValueError('Convolution output is empty')
    output=torch.empty((input.shape[0],weight.shape[0],*dimensions),device=input.device,dtype=input.dtype)
    has_bias=bias is not None
    if bias is None:
        # The constexpr branch removes all reads from this uninitialized buffer.
        bias=torch.empty(weight.shape[0],device=input.device,dtype=input.dtype)
    if tuple(bias.shape)!=(weight.shape[0],) or bias.device!=input.device or bias.dtype!=input.dtype:
        raise ValueError('Convolution bias shape/device/dtype differs')
    with torch.cuda.device(input.device):
        kernel(tuple(weight.shape),stride,padding,dilation,has_bias)(input,weight,bias,output,has_bias)
    return output
