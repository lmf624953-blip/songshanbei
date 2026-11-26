"""NineToothed video VAE adapter for the FL2VA encode-mode/decode path."""
from collections import Counter
from contextlib import ExitStack
from functools import cache
from types import MethodType

import ninetoothed as nt
import ninetoothed.language as ntl


def blend_arrangement(a,b,extent,dimension,output):
    result=output.flatten().tile((512,))
    first=a.tile(a.shape).flatten().expand(result.shape)
    second=b.flatten().tile((512,))
    return first,second,extent,dimension,result


def blend_application(a,b,extent,dimension,output):
    n=ntl.minimum(output.offsets(-5),a.source.shape[0]-1)
    c=output.offsets(-4)
    t=output.offsets(-3)
    h=output.offsets(-2)
    w=output.offsets(-1)
    at=ntl.minimum(t+ntl.where(dimension==2,a.source.shape[2]-extent,0),a.source.shape[2]-1)
    ah=ntl.minimum(h+ntl.where(dimension==3,a.source.shape[3]-extent,0),a.source.shape[3]-1)
    aw=ntl.minimum(w+ntl.where(dimension==4,a.source.shape[4]-extent,0),a.source.shape[4]-1)
    offset=n*a.source.stride(0)+c*a.source.stride(1)+at*a.source.stride(2)+ah*a.source.stride(3)+aw*a.source.stride(4)
    first=ntl.load(a.data_ptr()+offset)
    position=ntl.where(dimension==2,t,ntl.where(dimension==3,h,w))
    ratio=(position.to(b.dtype)/extent).to(b.dtype)
    inverse=(1.0-ratio).to(b.dtype)
    left=(first*inverse).to(b.dtype)
    right=(b*ratio).to(b.dtype)
    output=ntl.where(position<extent,(left+right).to(b.dtype),b)


def posterior_arrangement(input,logvar,std,var):
    return tuple(tensor.flatten().tile((512,)) for tensor in (input,logvar,std,var))


def posterior_application(input,logvar,std,var):
    bounded=ntl.minimum(ntl.maximum(input,-30.0),20.0)
    logvar=bounded
    std=ntl.exp(0.5*bounded)
    var=ntl.exp(bounded)


@cache
def blend_kernel(dimension):
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(blend_arrangement,blend_application,
        (nt.Tensor(5),nt.Tensor(5),nt.Tensor(0,dtype=nt.int32),
         nt.Tensor(0,constexpr=True,value=dimension),nt.Tensor(5)),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1,enable_fp_fusion=False)


@cache
def posterior_kernel():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return nt.make(posterior_arrangement,posterior_application,(nt.Tensor(5),nt.Tensor(5),nt.Tensor(5),nt.Tensor(5)),
        backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,max_num_configs=1,enable_fp_fusion=False)


def blend(a,b,extent,dimension):
    import torch
    dimension%=a.ndim
    if (a.ndim!=5 or b.ndim!=5 or dimension not in (2,3,4) or not a.is_cuda
            or a.device!=b.device or a.dtype!=b.dtype or a.dtype not in (torch.bfloat16,torch.float32)
            or any(a.shape[axis]!=b.shape[axis] for axis in range(5) if axis!=dimension)):
        raise ValueError('Video blend geometry, dtype or device differs')
    extent=min(a.shape[dimension],b.shape[dimension],extent)
    if extent<0:
        raise ValueError('Negative blend extent')
    if extent==0:
        return b
    output=torch.empty_like(b)
    with torch.cuda.device(a.device):
        blend_kernel(dimension)(a,b,extent,dimension,output)
    return output


def posterior(parameters):
    import torch
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    if parameters.dtype!=torch.float32 or parameters.ndim!=5 or not parameters.is_cuda:
        raise ValueError('Video posterior expects FP32 device moments')
    result=object.__new__(DiagonalGaussianDistribution)
    result.parameters=parameters
    result.mean,raw=parameters.chunk(2,dim=1)
    result.logvar,result.std,result.var=(torch.empty_like(raw) for _ in range(3))
    result.deterministic=False
    with torch.cuda.device(parameters.device):
        posterior_kernel()(raw,result.logvar,result.std,result.var)
    from .posterior_sampling import sample
    result.sample=MethodType(sample,result)
    return result


class VideoVAEMath:
    def __init__(self,vae,*,optimized_decoder=False):
        from .video_encoder_convolutions import VideoEncoderConvolutions
        from .video_decoder_math import VideoDecoderMath
        from .conv3d_kernel import conv3d
        from .tensor_copy import cast
        from diffusers.models.modeling_outputs import AutoencoderKLOutput
        from diffusers.models.autoencoders.vae import DecoderOutput
        import torch
        self.calls=Counter()
        self._saved=[]
        self._stack=ExitStack()
        try:
            self.encoder=self._stack.enter_context(VideoEncoderConvolutions(
                vae.encoder,vae.quant_conv,full_math=True,prune_causal_zeros=True))
            self.decoder=self._stack.enter_context(VideoDecoderMath(vae.decoder,rope_theta=vae.config.decoder_rope_theta,
                                                                   optimized=optimized_decoder))
            module=vae.post_quant_conv
            if module.groups!=1 or module.padding!=(0,0,0):
                raise ValueError('Unsupported video post-quant convolution')
            def post_quant(module,input):
                self.calls['post_quant_conv']+=1
                return conv3d(input,module.weight,module.bias,module.stride,0,module.dilation)
            def blending(module,a,b,blend_extent,dim):
                self.calls['blend']+=1
                return blend(a,b,blend_extent,dim)
            def encode(module,input,return_dict=True):
                input=cast(input,next(module.encoder.parameters()).dtype)
                moments=(torch.cat([module._encode(part) for part in input.split(1)])
                         if module.use_slicing and input.shape[0]>1 else module._encode(input))
                distribution=posterior(moments)
                self.calls['posterior']+=1
                return AutoencoderKLOutput(latent_dist=distribution) if return_dict else (distribution,)
            def decode(module,input,return_dict=True):
                input=cast(input,module.post_quant_conv.weight.dtype)
                decoded=(torch.cat([module._decode(part) for part in input.split(1)])
                         if module.use_slicing and input.shape[0]>1 else module._decode(input))
                return DecoderOutput(sample=decoded) if return_dict else (decoded,)
            for owner,name,function in ((module,'forward',post_quant),(vae,'_blend',blending),
                                        (vae,'encode',encode),(vae,'decode',decode)):
                self._saved.append((owner,name,owner.__dict__.get(name)))
                setattr(owner,name,MethodType(function,owner))
        except Exception:
            self.close()
            raise

    def close(self):
        for owner,name,original in reversed(self._saved):
            if original is None:
                delattr(owner,name)
            else:
                setattr(owner,name,original)
        self._saved.clear()
        self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
