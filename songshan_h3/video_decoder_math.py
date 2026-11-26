"""Reversible NineToothed projection, normalization and transformer decoder path.

VAE chunk blending, post-quant convolution and audio decoding are outside this
adapter's scope. They must be handled separately before a full compliance claim.
"""
from collections import Counter
from types import MethodType


class VideoDecoderMath:
    def __init__(self,decoder,*,rope_theta):
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
            MiniMaxH3VideoAttention,MiniMaxH3VideoTransformerBlock,MiniMaxH3VideoViTDecoder3d)
        from diffusers.models.activations import SwiGLU
        from .vae_kernels import linear,norm_fp32
        from .video_decoder_kernels import rotary_cache,apply_rotary,scaled_residual,swiglu,zeros_like
        from .diffusers_attention import video_attention
        from .tensor_copy import cast
        if not isinstance(decoder,MiniMaxH3VideoViTDecoder3d):
            raise ValueError('Expected the released MiniMax-H3 video decoder')
        self._saved=[]
        self.calls=Counter()
        modules=list(decoder.named_modules())
        for name,module in modules:
            if isinstance(module,MiniMaxH3VideoTransformerBlock):
                if module.scale1.dtype!=torch.float32 or module.scale2.dtype!=torch.float32:
                    raise ValueError(f'Layer scales must stay FP32: {name}')
            if isinstance(module,torch.nn.Dropout) and module.training and module.p:
                raise ValueError('Video decoder adapter requires inference dropout')
            if isinstance(module,torch.nn.LayerNorm) and len(module.normalized_shape)!=1:
                raise ValueError('Only last-axis layer norm is supported')
        for name,module in modules:
            if isinstance(module,MiniMaxH3VideoViTDecoder3d):
                def forward(module,input):
                    batch,channels,frames,height,width=input.shape
                    hidden=input.permute(0,2,3,4,1).reshape(batch,frames*height*width,channels)
                    hidden=module.proj_in(hidden)
                    patches=hidden.shape[1]
                    registers=cast(module.register_tokens.expand(batch,-1,-1),hidden.dtype)
                    hidden=torch.cat((hidden,registers,zeros_like(hidden[:,:1])),dim=1)
                    rotary_dim=6*module.rope.inv_freq.numel()
                    trig=rotary_cache(batch,frames,height,width,module.num_register_tokens,
                                      rotary_dim,rope_theta,hidden.device)
                    self.calls['rotary_cache']+=1
                    for block in module.transformer_blocks:
                        hidden=block(hidden,trig)
                    hidden=cast(module.norm_out(hidden),module.proj_out.weight.dtype)
                    hidden=module.proj_out(hidden)[:,:patches]
                    spatial,temporal=module.patch_size,module.patch_size_t
                    hidden=hidden.view(batch,frames,height,width,module.out_channels,temporal,spatial,spatial)
                    return hidden.permute(0,4,1,5,2,6,3,7).contiguous().reshape(
                        batch,module.out_channels,frames*temporal,height*spatial,width*spatial)
            elif isinstance(module,MiniMaxH3VideoTransformerBlock):
                def forward(module,hidden,rotary_emb=None):
                    dtype=module.attn.to_q.weight.dtype
                    normalized=cast(module.norm1(cast(hidden,torch.float32)),dtype)
                    hidden=scaled_residual(hidden,module.attn(normalized,rotary_emb),module.scale1)
                    normalized=cast(module.norm2(cast(hidden,torch.float32)),dtype)
                    self.calls['scaled_residual']+=2
                    return scaled_residual(hidden,module.ff(normalized),module.scale2)
            elif isinstance(module,MiniMaxH3VideoAttention):
                def forward(module,hidden,rotary_emb=None):
                    q=module.to_q(hidden).unflatten(2,(module.heads,-1))
                    k=module.to_k(hidden).unflatten(2,(module.heads,-1))
                    v=module.to_v(hidden).unflatten(2,(module.heads,-1))
                    q=cast(module.norm_q(cast(q,torch.float32)),q.dtype)
                    k=cast(module.norm_k(cast(k,torch.float32)),k.dtype)
                    if rotary_emb is not None:
                        q=apply_rotary(q,rotary_emb)
                        k=apply_rotary(k,rotary_emb)
                        self.calls['apply_rotary']+=2
                    output=video_attention(q,k,v).flatten(2,3)
                    self.calls['attention']+=1
                    return module.to_out[0](output)
            elif isinstance(module,SwiGLU):
                def forward(module,hidden):
                    up,gate=module.proj(hidden).chunk(2,dim=-1)
                    self.calls['swiglu']+=1
                    return swiglu(up,gate)
            elif isinstance(module,torch.nn.Linear):
                def forward(module,hidden):
                    self.calls['linear']+=1
                    return linear(hidden,module.weight,module.bias)
            elif isinstance(module,torch.nn.RMSNorm):
                def forward(module,hidden):
                    self.calls['rms_norm']+=1
                    return norm_fp32(hidden,module.weight,epsilon=module.eps)
            elif isinstance(module,torch.nn.LayerNorm):
                def forward(module,hidden):
                    self.calls['layer_norm']+=1
                    return norm_fp32(hidden,module.weight,module.bias,module.eps,layer_norm=True)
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
