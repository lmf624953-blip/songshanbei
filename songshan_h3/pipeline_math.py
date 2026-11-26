"""NineToothed conditioning/output affine math and anchor noising for FL2VA."""
from collections import Counter
from functools import cache
from types import MethodType

import ninetoothed as nt
import ninetoothed.language as ntl


def affine_arrangement(input,mean,std,operation,output):
    source=input.flatten().tile((512,))
    means=mean.tile(mean.shape).expand(source.shape)
    deviations=std.tile(std.shape).expand(source.shape)
    return source,means,deviations,operation,output.flatten().tile((512,))


def affine_application(input,mean,std,operation,output):
    channel=input.offsets(-2)
    center=ntl.load(mean.data_ptr()+channel*mean.source.stride(0))
    deviation=ntl.load(std.data_ptr()+channel*std.source.stride(0))
    value=input.to(ntl.float32)
    if operation==0:
        value=value/255.0
    if operation<2:
        output=(value-center)/deviation
    else:
        value=value*deviation+center
        if operation==3:
            value=ntl.minimum(ntl.maximum(value,0.0),1.0)
        output=value


def noise_arrangement(sample,timestep,noise,output):
    return sample.flatten().tile((512,)),timestep,noise.flatten().tile((512,)),output.flatten().tile((512,))


def noise_application(sample,timestep,noise,output):
    factor=(1.0-timestep).to(ntl.float32)
    left=(timestep*sample).to(ntl.float32)
    right=(factor*noise).to(ntl.float32)
    output=(left+right).to(ntl.float32)


def options():
    from .compiler_compat import configure_hygon_compiler
    configure_hygon_compiler()
    return dict(backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                max_num_configs=1,enable_fp_fusion=False)


@cache
def affine_kernel(operation):
    return nt.make(affine_arrangement,affine_application,
        (nt.Tensor(3),nt.Tensor(1),nt.Tensor(1),nt.Tensor(0,constexpr=True,value=operation),nt.Tensor(3)),**options())


@cache
def noise_kernel():
    return nt.make(noise_arrangement,noise_application,
        (nt.Tensor(5),nt.Tensor(0,dtype=nt.float32),nt.Tensor(5),nt.Tensor(5)),**options())


def channel_affine(input,mean,std,operation):
    import torch
    if input.ndim not in (3,5) or not input.is_cuda or operation not in (0,1,2,3):
        raise ValueError('FL2VA affine transform requires NCL/NCTHW device input')
    mean=torch.as_tensor(mean,device=input.device,dtype=torch.float32).reshape(-1)
    std=torch.as_tensor(std,device=input.device,dtype=torch.float32).reshape(-1)
    if mean.shape!=(input.shape[1],) or std.shape!=mean.shape:
        raise ValueError('FL2VA affine channel parameters differ')
    output=torch.empty(input.shape,device=input.device,dtype=torch.float32)
    with torch.cuda.device(input.device):
        affine_kernel(operation)(input.reshape(*input.shape[:2],-1),mean,std,operation,
                                 output.view(*input.shape[:2],-1))
    return output


def scale_noise(sample,timestep,noise):
    import torch
    if (sample.ndim!=5 or sample.dtype!=torch.float32 or not sample.is_cuda
            or sample.shape!=noise.shape or sample.device!=noise.device or noise.dtype!=sample.dtype
            or not isinstance(timestep,torch.Tensor) or timestep.numel()!=1):
        raise ValueError('FL2VA anchor noising requires matching FP32 NCTHW and one tensor timestep')
    timestep=timestep.to(device=sample.device,dtype=torch.float32).reshape(())
    output=torch.empty_like(sample)
    with torch.cuda.device(sample.device):
        noise_kernel()(sample,timestep,noise,output)
    return output


class PipelineMath:
    def __init__(self,components,*,stream_video=False):
        import torch
        from diffusers.modular_pipelines.minimax_h3 import encoders,decoders
        from .tensor_copy import cast
        self._saved=[]
        self.calls=Counter()
        if components.video_processor.config.do_normalize:
            raise ValueError('H3 pixel output is already denormalized')
        def encode_vae_condition(vae,pixels,pixel_mean,pixel_std,encode_seed=42):
            pixels=channel_affine(pixels,pixel_mean,pixel_std,0)
            distribution=vae.encode(pixels,return_dict=False)[0]
            latent=distribution.sample(generator=torch.Generator().manual_seed(encode_seed))
            latent=cast(cast(latent,torch.float16),torch.float32)
            self.calls['condition_encode_affine']+=1
            return channel_affine(latent,vae.config.latents_mean,vae.config.latents_std,1).cpu()
        def video_decode(block,components,state):
            item=block.get_block_state(state)
            if item.output_type not in ('pil','np','pt'):
                raise ValueError('Video output must be pil, np or pt')
            latent=channel_affine(item.latents,components.vae.config.latents_mean,components.vae.config.latents_std,2)
            if stream_video:
                from .streaming_video_decode import decode_to_cpu
                latent=cast(latent,components.vae.post_quant_conv.weight.dtype)
                transform=lambda pixels:channel_affine(pixels,components.pixel_mean,components.pixel_std,3)
                video=(torch.cat([decode_to_cpu(components.vae,part,transform) for part in latent.split(1)])
                       if components.vae.use_slicing and latent.shape[0]>1 else
                       decode_to_cpu(components.vae,latent,transform))
                self.calls['video_decode_streaming']+=1
                self.calls['streamed_video_frames']+=video.shape[2]
            else:
                video=components.vae.decode(latent,return_dict=False)[0]
                video=channel_affine(video,components.pixel_mean,components.pixel_std,3)
            item.videos=components.video_processor.postprocess_video(video,output_type=item.output_type)
            self.calls['video_decode_affine']+=1
            block.set_block_state(state,item)
            return components,state
        def audio_decode(block,components,state):
            item=block.get_block_state(state)
            latent=channel_affine(item.audio_latents,components.audio_vae.config.latents_mean,
                                  components.audio_vae.config.latents_std,2)
            audio=components.audio_vae.decode(latent,return_dict=False)[0]
            item.audio=cast(audio,torch.float32).permute(1,0,2)
            item.sampling_rate=components.audio_sampling_rate
            self.calls['audio_decode_affine']+=1
            block.set_block_state(state,item)
            return components,state
        def anchor_noise(scheduler,sample,timestep,noise):
            self.calls['anchor_scale_noise']+=1
            return scale_noise(sample,timestep,noise)
        for owner,name,value in ((encoders,'encode_vae_condition',encode_vae_condition),
                (decoders.MiniMaxH3VideoDecodeStep,'__call__',video_decode),
                (decoders.MiniMaxH3AudioDecodeStep,'__call__',audio_decode),
                (components.scheduler,'scale_noise',MethodType(anchor_noise,components.scheduler))):
            self._saved.append((owner,name,name in owner.__dict__,owner.__dict__.get(name)))
            setattr(owner,name,value)

    def close(self):
        for owner,name,present,original in reversed(self._saved):
            if present:
                setattr(owner,name,original)
            else:
                delattr(owner,name)
        self._saved.clear()

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
