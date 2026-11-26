"""Reversible NineToothed projection, normalization and transformer decoder path.

VAE chunk blending, post-quant convolution and audio decoding are outside this
adapter's scope. They must be handled separately before a full compliance claim.
"""
from collections import Counter
from types import MethodType


class VideoDecoderMath:
    def __init__(self,decoder,*,rope_theta,optimized=False):
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import (
            MiniMaxH3VideoAttention,MiniMaxH3VideoTransformerBlock,MiniMaxH3VideoViTDecoder3d)
        from diffusers.models.activations import SwiGLU
        from .vae_kernels import linear,norm_fp32
        from .video_decoder_kernels import rotary_cache,apply_rotary,scaled_residual,swiglu,zeros_like
        from .diffusers_attention import video_attention
        from .tensor_copy import cast
        if optimized:
            from .linear_variants import linear
            from .decoder_fused_norm import rms_to,layer_to
            from .attention_variants import make_variant
            def video_attention(q,k,v):
                output=torch.empty_like(q)
                with torch.cuda.device(q.device):
                    make_variant(q.shape[-1],compact_head=True,kpack=2,block_m=128,block_n=64)(
                        q.permute(0,2,1,3),k.permute(0,2,1,3),v.permute(0,2,1,3),
                        False,q.shape[-1]**-0.5,output.permute(0,2,1,3))
                return output
        def normalized(module,hidden,dtype):
            if optimized:
                if isinstance(module,torch.nn.RMSNorm):
                    self.calls['fused_rms_norm']+=1
                    return rms_to(hidden,module.weight,module.eps,dtype)
                if isinstance(module,torch.nn.LayerNorm):
                    self.calls['fused_layer_norm']+=1
                    return layer_to(hidden,module.weight,module.bias,module.eps,dtype)
            return cast(module(cast(hidden,torch.float32)),dtype)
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
                    hidden=normalized(module.norm_out,hidden,module.proj_out.weight.dtype)
                    hidden=module.proj_out(hidden)[:,:patches]
                    spatial,temporal=module.patch_size,module.patch_size_t
                    hidden=hidden.view(batch,frames,height,width,module.out_channels,temporal,spatial,spatial)
                    return hidden.permute(0,4,1,5,2,6,3,7).contiguous().reshape(
                        batch,module.out_channels,frames*temporal,height*spatial,width*spatial)
            elif isinstance(module,MiniMaxH3VideoTransformerBlock):
                def forward(module,hidden,rotary_emb=None):
                    dtype=module.attn.to_q.weight.dtype
                    norm_hidden=normalized(module.norm1,hidden,dtype)
                    hidden=scaled_residual(hidden,module.attn(norm_hidden,rotary_emb),module.scale1)
                    norm_hidden=normalized(module.norm2,hidden,dtype)
                    self.calls['scaled_residual']+=2
                    return scaled_residual(hidden,module.ff(norm_hidden),module.scale2)
            elif isinstance(module,MiniMaxH3VideoAttention):
                def forward(module,hidden,rotary_emb=None):
                    q=module.to_q(hidden).unflatten(2,(module.heads,-1))
                    k=module.to_k(hidden).unflatten(2,(module.heads,-1))
                    v=module.to_v(hidden).unflatten(2,(module.heads,-1))
                    q=normalized(module.norm_q,q,q.dtype)
                    k=normalized(module.norm_k,k,k.dtype)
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
