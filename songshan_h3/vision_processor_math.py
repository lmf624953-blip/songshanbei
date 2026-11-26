"""Move FL2VA vision processor pixel normalization through NineToothed."""
from collections import Counter
from functools import cache
from types import MethodType

import ninetoothed as nt
import ninetoothed.language as ntl


def arrangement(input,mean,std,inverse_scale,output):
    source=input.flatten().tile((512,))
    means=mean.tile(mean.shape).expand(source.shape)
    deviations=std.tile(std.shape).expand(source.shape)
    return source,means,deviations,inverse_scale,output.flatten().tile((512,))


def application(input,mean,std,inverse_scale,output):
    channel=input.offsets(-2)
    center=ntl.load(mean.data_ptr()+channel*mean.source.stride(0))
    deviation=ntl.load(std.data_ptr()+channel*std.source.stride(0))
    center=(center*inverse_scale).to(ntl.float32)
    deviation=(deviation*inverse_scale).to(ntl.float32)
    output=(input.to(ntl.float32)-center)/deviation


@cache
def kernel():
    from .pipeline_math import options
    return nt.make(arrangement,application,(nt.Tensor(3),nt.Tensor(1),nt.Tensor(1),
        nt.Tensor(0,dtype=nt.float32),nt.Tensor(3)),**options())


class VisionProcessorMath:
    def __init__(self,processor,*,device,resize_math=False):
        import torch
        if not callable(getattr(processor,'rescale_and_normalize',None)):
            raise ValueError('Expected the released Torchvision Qwen image processor')
        self.calls=Counter()
        self.processor=processor
        self._present='rescale_and_normalize' in processor.__dict__
        self._original=processor.__dict__.get('rescale_and_normalize')
        self._resize_present='resize' in processor.__dict__
        self._original_resize=processor.__dict__.get('resize')
        def rescale_and_normalize(module,images,do_rescale,rescale_factor,do_normalize,image_mean,image_std):
            if (not do_rescale or not do_normalize or rescale_factor<=0 or images.ndim!=4
                    or images.shape[1]!=3 or images.dtype not in (torch.uint8,torch.float32)):
                raise ValueError('FL2VA vision affine expects rescale+normalize on NCHW RGB pixels')
            source_device=images.device
            values=images.to(device=device)
            mean=torch.tensor(image_mean,device=device,dtype=torch.float32)
            std=torch.tensor(image_std,device=device,dtype=torch.float32)
            if mean.shape!=(3,) or std.shape!=(3,):
                raise ValueError('FL2VA vision normalization requires three channel coefficients')
            output=torch.empty(values.shape,device=device,dtype=torch.float32)
            with torch.cuda.device(device):
                kernel()(values.reshape(*values.shape[:2],-1),mean,std,1.0/float(rescale_factor),
                         output.view(*output.shape[:2],-1))
            self.calls['vision_pixel_affine']+=1
            return output.to(device=source_device)
        processor.rescale_and_normalize=MethodType(rescale_and_normalize,processor)
        if resize_math:
            from PIL import Image
            from torchvision.transforms import InterpolationMode
            from .vision_resize_math import resize_uint8
            def resize(module,image,size,resample=None,antialias=True,**kwargs):
                if (image.ndim!=4 or image.dtype!=torch.uint8 or not antialias
                        or resample not in (Image.Resampling.BICUBIC,InterpolationMode.BICUBIC)
                        or not size.height or not size.width or kwargs):
                    raise ValueError('NineToothed vision resize expects uint8 NCHW antialiased bicubic and explicit canvas')
                source_device=image.device
                output=resize_uint8(image.to(device=device),(size.height,size.width))
                self.calls['vision_resize']+=1
                return output.to(source_device)
            processor.resize=MethodType(resize,processor)

    def close(self):
        if self._present:
            self.processor.rescale_and_normalize=self._original
        else:
            self.processor.__dict__.pop('rescale_and_normalize',None)
        if self._resize_present:
            self.processor.resize=self._original_resize
        else:
            self.processor.__dict__.pop('resize',None)

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
