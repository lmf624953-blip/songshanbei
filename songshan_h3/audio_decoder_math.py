"""Reversible NineToothed audio decoder path, including weight normalization."""
from collections import Counter
from types import MethodType


class AudioDecoderMath:
    def __init__(self,vae):
        import torch
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import (
            MiniMaxH3AudioBigVGANDecoder,MiniMaxH3AudioAMPBlock,MiniMaxH3AudioSnakeBeta,
            MiniMaxH3AudioLowPassFilter1d,MiniMaxH3AudioUpSample1d)
        from .audio_kernels import conv1d,replicate_pad,weight_norm,snake_beta,scalar,add
        if not isinstance(vae.decoder,MiniMaxH3AudioBigVGANDecoder):
            raise ValueError('Expected the released H3 BigVGAN decoder')
        self._saved=[]
        self._hooks=[]
        self.calls=Counter()
        modules=list(vae.decoder.named_modules())+[('dec_in_proj',vae.dec_in_proj)]
        for name,module in modules:
            if isinstance(module,(torch.nn.Conv1d,torch.nn.ConvTranspose1d)):
                if module.groups!=1 or module.padding_mode!='zeros':
                    raise ValueError(f'Unsupported audio module convolution: {name}')
                if next(module.parameters()).dtype!=torch.float32:
                    raise ValueError(f'Audio decoder must retain FP32 weights: {name}')
                for hook in module._forward_pre_hooks.values():
                    if type(hook).__name__=='WeightNorm' and (hook.name!='weight' or hook.dim!=0):
                        raise ValueError(f'Unsupported audio weight normalization: {name}')
        for name,module in modules:
            for key,hook in list(module._forward_pre_hooks.items()):
                if type(hook).__name__!='WeightNorm':
                    continue
                original_weight=module.weight
                def normalize_weight(module,inputs):
                    module.weight=weight_norm(module.weight_v,module.weight_g)
                    self.calls['weight_norm']+=1
                self._hooks.append((module,key,hook,original_weight))
                module._forward_pre_hooks[key]=normalize_weight
            if isinstance(module,MiniMaxH3AudioBigVGANDecoder):
                def forward(module,input):
                    hidden=module.conv_pre(input)
                    for i in range(module.num_upsamples):
                        hidden=module.ups[i][0](hidden)
                        residual=None
                        for j in range(module.num_kernels):
                            block=module.resblocks[i*module.num_kernels+j](hidden)
                            residual=block if residual is None else add(residual,block)
                        hidden=scalar(residual,module.num_kernels,1)
                        self.calls['kernel_average']+=1
                    hidden=module.conv_post(module.activation_post(hidden))
                    self.calls['output_clamp']+=1
                    return scalar(hidden,operation=2)
            elif isinstance(module,MiniMaxH3AudioAMPBlock):
                def forward(module,hidden):
                    for conv1,conv2,act1,act2 in zip(module.convs1,module.convs2,
                            module.activations[::2],module.activations[1::2]):
                        residual=conv2(act2(conv1(act1(hidden))))
                        hidden=add(residual,hidden)
                        self.calls['residual_add']+=1
                    return hidden
            elif isinstance(module,MiniMaxH3AudioSnakeBeta):
                def forward(module,input):
                    self.calls['snake_beta']+=1
                    return snake_beta(input,module.alpha,module.beta)
            elif isinstance(module,MiniMaxH3AudioLowPassFilter1d):
                def forward(module,input):
                    input=replicate_pad(input,module.pad_left,module.pad_right)
                    self.calls['lowpass']+=1
                    return conv1d(input,module.filter.expand(input.shape[1],-1,-1),
                                  stride=module.stride,groups=input.shape[1])
            elif isinstance(module,MiniMaxH3AudioUpSample1d):
                def forward(module,input):
                    input=replicate_pad(input,module.pad,module.pad)
                    hidden=conv1d(input,module.filter.expand(input.shape[1],-1,-1),
                                  stride=module.stride,groups=input.shape[1],transpose=True)
                    hidden=scalar(hidden,module.ratio,0)
                    self.calls['alias_free_upsample']+=1
                    return hidden[...,module.pad_left:-module.pad_right]
            elif isinstance(module,torch.nn.ConvTranspose1d):
                def forward(module,input):
                    self.calls['conv_transpose1d']+=1
                    return conv1d(input,module.weight,module.bias,stride=module.stride[0],
                        padding=module.padding[0],dilation=module.dilation[0],transpose=True,
                        output_padding=module.output_padding[0])
            elif isinstance(module,torch.nn.Conv1d):
                def forward(module,input):
                    self.calls['conv1d']+=1
                    return conv1d(input,module.weight,module.bias,stride=module.stride[0],
                                  padding=module.padding[0],dilation=module.dilation[0])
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
        for module,key,hook,weight in self._hooks:
            module._forward_pre_hooks[key]=hook
            module.weight=weight
        self._saved.clear()
        self._hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self,*exception):
        self.close()
