"""NineToothed FP32 audio convolution, padding and activation primitives."""
from functools import cache,partial

import ninetoothed as nt
import ninetoothed.language as ntl


def palette_arrangement(input,output):
    result=output.flatten().tile((512,))
    source=input.tile(input.shape).flatten().expand(result.shape)
    return source,result


def flip_application(input,output):
    out_channel=ntl.minimum(output.offsets(-3),input.source.shape[1]-1)
    in_channel=output.offsets(-2)
    tap=input.source.shape[-1]-1-output.offsets(-1)
    offset=in_channel*input.source.stride(0)+out_channel*input.source.stride(1)+tap*input.source.stride(2)
    output=ntl.load(input.data_ptr()+offset)


def pad_arrangement(input,left,output):
    source,result=palette_arrangement(input,output)
    return source,left,result


def pad_application(input,left,output):
    batch=ntl.minimum(output.offsets(-3),input.source.shape[0]-1)
    channel=output.offsets(-2)
    position=ntl.minimum(ntl.maximum(output.offsets(-1)-left,0),input.source.shape[-1]-1)
    output=ntl.load(input.data_ptr()+batch*input.source.stride(0)+channel*input.source.stride(1)+position*input.source.stride(2))


def upsample_arrangement(input,stride,output):
    source,result=palette_arrangement(input,output)
    return source,stride,result


def upsample_application(input,stride,output):
    batch=ntl.minimum(output.offsets(-3),input.source.shape[0]-1)
    channel=output.offsets(-2)
    position=output.offsets(-1)//stride
    source_position=ntl.minimum(position,input.source.shape[-1]-1)
    value=ntl.load(input.data_ptr()+batch*input.source.stride(0)+channel*input.source.stride(1)+source_position*input.source.stride(2))
    output=ntl.where((output.offsets(-1)%stride==0)&(position<input.source.shape[-1]),value,0)


def depthwise_arrangement(input,weight,stride,padding,dilation,transpose,output):
    source,result=palette_arrangement(input,output)
    table=weight.tile(weight.shape).flatten().expand(result.shape)
    return source,table,stride,padding,dilation,transpose,result


def depthwise_application(input,weight,stride,padding,dilation,transpose,output):
    batch=ntl.minimum(output.offsets(-3),input.source.shape[0]-1)
    channel=output.offsets(-2)
    position=output.offsets(-1)
    acc=ntl.zeros(output.shape,dtype=ntl.float32)
    for tap in range(weight.source.shape[-1]):
        index=position+padding-tap*dilation
        forward_position=position*stride-padding+tap*dilation
        source_position=ntl.where(transpose,index//stride,forward_position)
        valid=ntl.where(transpose,(index>=0)&(index%stride==0)&(index//stride<input.source.shape[-1]),
                        (forward_position>=0)&(forward_position<input.source.shape[-1]))
        source_position=ntl.minimum(ntl.maximum(source_position,0),input.source.shape[-1]-1)
        value=ntl.load(input.data_ptr()+batch*input.source.stride(0)+channel*input.source.stride(1)+source_position*input.source.stride(2))
        coefficient=ntl.load(weight.data_ptr()+channel*weight.source.stride(0)+tap*weight.source.stride(2))
        acc+=ntl.where(valid,value,0)*coefficient
    output=acc


def snake_arrangement(input,alpha,beta,output):
    source=input.flatten().tile((512,))
    a=alpha.tile(alpha.shape).expand(source.shape)
    b=beta.tile(beta.shape).expand(source.shape)
    return source,a,b,output.flatten().tile((512,))


def snake_application(input,alpha,beta,output):
    channel=input.offsets(-2)
    a=ntl.exp(ntl.load(alpha.data_ptr()+channel*alpha.source.stride(0)))
    b=ntl.exp(ntl.load(beta.data_ptr()+channel*beta.source.stride(0)))
    sine=ntl.sin(a*input)
    squared=sine*sine
    correction=(1.0/(b+1e-9))*squared
    output=input+correction


def scalar_arrangement(input,value,operation,output):
    return input.flatten().tile((512,)),value,operation,output.flatten().tile((512,))


def scalar_application(input,value,operation,output):
    if operation==0:
        output=input*value
    elif operation==1:
        output=input/value
    else:
        output=ntl.minimum(ntl.maximum(input,-1.0),1.0)


def weight_norm_arrangement(input,gain,output,*,block):
    source=input.tile((1,block))
    result=output.tile((1,block))
    g=gain.tile((1,1))
    source.dtype=source.dtype.squeeze(0)
    result.dtype=result.dtype.squeeze(0)
    g.dtype=g.dtype.squeeze((0,1))
    return source,g,result


def weight_norm_application(input,gain,output):
    values=input.to(ntl.float32)
    norm=ntl.sqrt(ntl.sum(values*values,0))
    output=values*(gain/norm)


def options():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return dict(backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                max_num_configs=1,enable_fp_fusion=False)


@cache
def simple_kernels():
    return dict(
        flip=nt.make(palette_arrangement,flip_application,(nt.Tensor(3),nt.Tensor(3)),**options()),
        pad=nt.make(pad_arrangement,pad_application,(nt.Tensor(3),nt.Tensor(0,dtype=nt.int32),nt.Tensor(3)),**options()),
        upsample=nt.make(upsample_arrangement,upsample_application,
                         (nt.Tensor(3),nt.Tensor(0,dtype=nt.int32),nt.Tensor(3)),**options()),
        snake=nt.make(snake_arrangement,snake_application,(nt.Tensor(3),nt.Tensor(1),nt.Tensor(1),nt.Tensor(3)),**options()))


@cache
def scalar_kernel(operation):
    return nt.make(scalar_arrangement,scalar_application,
        (nt.Tensor(3),nt.Tensor(0,dtype=nt.float32),nt.Tensor(0,constexpr=True,value=operation),nt.Tensor(3)),**options())


@cache
def depthwise_kernel(weight_shape,stride,padding,dilation,transpose):
    return nt.make(depthwise_arrangement,depthwise_application,
        (nt.Tensor(3),nt.Tensor(shape=weight_shape),
         *(nt.Tensor(0,constexpr=True,value=v) for v in (stride,padding,dilation,transpose)),nt.Tensor(3)),**options())


@cache
def weight_norm_kernel(width):
    return nt.make(partial(weight_norm_arrangement,block=1 << (width-1).bit_length()),weight_norm_application,
        (nt.Tensor(shape=(None,width),other=0),nt.Tensor(shape=(None,1)),nt.Tensor(shape=(None,width))),**options())


def check(input):
    import torch
    if input.ndim!=3 or input.dtype!=torch.float32 or not input.is_cuda:
        raise ValueError('Audio primitives require FP32 NCL device input')


def replicate_pad(input,left,right):
    import torch
    check(input)
    if min(left,right)<0:
        raise ValueError('Negative replicate padding is unsupported')
    output=torch.empty((*input.shape[:2],input.shape[-1]+left+right),device=input.device,dtype=input.dtype)
    with torch.cuda.device(input.device):
        simple_kernels()['pad'](input,left,output)
    return output


def weight_norm(input,gain):
    import torch
    check(input)
    if gain.shape!=(input.shape[0],1,1) or gain.dtype!=input.dtype or gain.device!=input.device:
        raise ValueError('Only dim-zero audio weight normalization is supported')
    output=torch.empty_like(input,memory_format=torch.contiguous_format)
    width=input.shape[1]*input.shape[2]
    with torch.cuda.device(input.device):
        weight_norm_kernel(width)(input.reshape(input.shape[0],width),gain.view(-1,1),output.view(-1,width))
    return output


def conv1d(input,weight,bias=None,*,stride=1,padding=0,dilation=1,groups=1,transpose=False,output_padding=0):
    import torch
    check(input)
    check(weight)
    if input.device!=weight.device or min(stride,dilation)<1 or min(padding,output_padding)<0:
        raise ValueError('Invalid audio convolution metadata')
    if groups==input.shape[1] and weight.shape==(input.shape[1],1,weight.shape[-1]) and bias is None:
        length=((input.shape[-1]-1)*stride-2*padding+dilation*(weight.shape[-1]-1)+output_padding+1
                if transpose else (input.shape[-1]+2*padding-dilation*(weight.shape[-1]-1)-1)//stride+1)
        output=torch.empty((*input.shape[:2],length),device=input.device,dtype=input.dtype)
        with torch.cuda.device(input.device):
            depthwise_kernel(tuple(weight.shape),stride,padding,dilation,transpose)(
                input,weight,stride,padding,dilation,transpose,output)
        return output
    if groups!=1:
        raise ValueError('Only ordinary and unit-multiplier depthwise audio convolution are supported')
    if transpose:
        if weight.shape[0]!=input.shape[1] or output_padding>=stride:
            raise ValueError('Invalid transposed audio convolution shape/output padding')
        expanded=torch.empty((*input.shape[:2],(input.shape[-1]-1)*stride+1+output_padding),
                             device=input.device,dtype=input.dtype)
        flipped=torch.empty((weight.shape[1],weight.shape[0],weight.shape[2]),device=weight.device,dtype=weight.dtype)
        with torch.cuda.device(input.device):
            simple_kernels()['upsample'](input,stride,expanded)
            simple_kernels()['flip'](weight,flipped)
        return conv1d(expanded,flipped,bias,padding=dilation*(weight.shape[-1]-1)-padding,dilation=dilation)
    from .conv3d_kernel import conv3d
    return conv3d(input[:,:,None,None,:],weight[:,:,None,None,:],bias,
                  stride=(1,1,stride),padding=((0,0),(0,0),(padding,padding)),
                  dilation=(1,1,dilation))[:,:,0,0,:]


def snake_beta(input,alpha,beta):
    import torch
    check(input)
    if any(value.shape!=(input.shape[1],) or value.device!=input.device or value.dtype!=input.dtype for value in (alpha,beta)):
        raise ValueError('Audio SnakeBeta parameters differ')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        simple_kernels()['snake'](input,alpha,beta,output)
    return output


def scalar(input,value=1.,operation=0):
    import torch
    check(input)
    if operation not in (0,1,2):
        raise ValueError('Unknown audio scalar operation')
    output=torch.empty_like(input)
    with torch.cuda.device(input.device):
        scalar_kernel(operation)(input,float(value),operation,output)
    return output


def add(left,right):
    from .encoder_pointwise import add as add5d
    check(left)
    check(right)
    return add5d(left[:,:,None,None,:],right[:,:,None,None,:])[:,:,0,0,:]
