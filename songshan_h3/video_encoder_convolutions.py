"""Explicit reversible NineToothed convolution/padding adapter for VAE checks.

This does not replace normalization, activations, decoder or pipeline math.
"""
from collections import Counter
from types import MethodType


class VideoEncoderConvolutions:
    def __init__(self, encoder, quant_conv=None, *, prune_causal_zeros=False,full_math=False):
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
            MiniMaxH3VideoCausalConv3d, MiniMaxH3VideoDownsample3d,
            MiniMaxH3VideoGroupNorm, MiniMaxH3VideoResnetBlock3d,MiniMaxH3VideoEncoder3d)
        if full_math and not isinstance(encoder,MiniMaxH3VideoEncoder3d):
            raise ValueError('Full encoder math requires the released encoder class')
        self._saved=[]
        self.calls=Counter()
        candidates=list(encoder.named_modules())
        if quant_conv is not None:
            candidates.append(('quant_conv',quant_conv))
        # Validate all modules before installing any override.
        for name,module in candidates:
            if isinstance(module,torch.nn.Conv3d):
                if module.groups!=1 or module.padding!=(0,0,0) or module.weight.dtype!=torch.float32:
                    raise ValueError(f'Unsupported video encoder convolution: {name}')
            if isinstance(module,(MiniMaxH3VideoCausalConv3d,MiniMaxH3VideoDownsample3d)):
                if module.spatial_padding_mode!='reflect':
                    raise ValueError(f'Unsupported spatial padding: {name}')
            if full_math and isinstance(module,MiniMaxH3VideoGroupNorm):
                if not module.affine or module.weight.dtype!=torch.float32 or module.bias.dtype!=torch.float32:
                    raise ValueError(f'Unsupported frame group norm: {name}')
        for name,module in candidates:
            if full_math and isinstance(module,MiniMaxH3VideoEncoder3d):
                def forward(module,input,name=name):
                    from .encoder_pointwise import silu
                    hidden=module.conv_in(input)
                    for down in module.down_blocks:
                        hidden=down(hidden)
                    self.calls['silu']+=1
                    return module.conv_out(silu(module.norm_out(hidden)))
            elif full_math and isinstance(module,MiniMaxH3VideoResnetBlock3d):
                def forward(module,input,name=name):
                    from .encoder_pointwise import silu,add
                    hidden=module.conv1(silu(module.norm1(input)))
                    hidden=module.conv2(silu(module.norm2(hidden)))
                    residual=module.conv_shortcut(input) if module.conv_shortcut is not None else input
                    self.calls['silu']+=2
                    self.calls['residual_add']+=1
                    return add(residual,hidden)
            elif full_math and isinstance(module,MiniMaxH3VideoGroupNorm):
                def forward(module,input,name=name):
                    from .video_group_norm import frame_group_norm
                    self.calls['group_norm']+=1
                    return frame_group_norm(input,module.weight,module.bias,module.num_groups,module.eps)
            elif isinstance(module,MiniMaxH3VideoDownsample3d):
                def forward(module,input,name=name):
                    from .video_padding import pad_video
                    self.calls['asymmetric_reflection']+=1
                    if module.spatial_stride==2:
                        input=pad_video(input,(0,1,0,1))
                    return module.conv(input)
            elif isinstance(module,torch.nn.Conv3d):
                def forward(module,input,name=name):
                    from .video_padding import pad_video
                    from .conv3d_kernel import conv3d
                    self.calls['convolution']+=1
                    weight=module.weight
                    if isinstance(module,MiniMaxH3VideoCausalConv3d):
                        temporal=module.temporal_padding
                        # With exactly one source frame, all earlier temporal
                        # taps multiply structural causal zeros. Keep the last
                        # filter plane as a strided view of the original weight.
                        if (prune_causal_zeros and input.shape[2]==1
                                and temporal==module.kernel_size[0]-1
                                and module.dilation[0]==1 and temporal>0):
                            temporal=0
                            weight=weight[:,:,-1:,:,:]
                            self.calls['pruned_causal_zero_taps']+=1
                        if module.spatial_padding or temporal:
                            input=pad_video(input,module.spatial_padding,temporal)
                            self.calls['causal_reflection_padding']+=1
                    return conv3d(input,weight,module.bias,module.stride,0,module.dilation)
            else:
                continue
            self._saved.append((module,module.__dict__.get('forward')))
            module.forward=MethodType(forward,module)

    def close(self):
        for module,original in reversed(self._saved):
            if original is None:
                del module.forward
            else:
                module.forward=original
        self._saved.clear()

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
