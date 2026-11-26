"""Pack immutable decoder Q/K/V parameters for a single NineToothed projection."""


class PackedQKV:
    def __init__(self,query,key,value):
        import torch
        from .linear_variants import kernel
        modules=(query,key,value)
        if any(m.weight.shape!=query.weight.shape or m.weight.dtype!=torch.bfloat16
               or m.weight.device!=query.weight.device for m in modules):
            raise ValueError('Packed QKV requires equal BF16 projection geometry/device')
        self.has_bias=query.bias is not None
        if any((m.bias is not None)!=self.has_bias for m in modules):
            raise ValueError('Packed QKV bias presence differs')
        self.weight=torch.cat([m.weight for m in modules],dim=0)
        self.bias=(torch.cat([m.bias for m in modules]) if self.has_bias else
                   torch.empty(self.weight.shape[0],device=self.weight.device,dtype=self.weight.dtype))
        self.inputs=query.weight.shape[1]
        self.outputs=query.weight.shape[0]*3
        self._kernel=kernel

    def __call__(self,input):
        import torch
        if input.dtype!=self.weight.dtype or input.device!=self.weight.device or input.shape[-1]!=self.inputs:
            raise ValueError('Packed QKV input geometry/device/dtype differs')
        separate_bias=input.ndim!=2 and not input.is_contiguous()
        rows=input.numel()//self.inputs
        layout=(128,128,32,8,2) if rows>=1024 else (32,64,32,4,1)
        output=torch.empty((*input.shape[:-1],self.outputs),device=input.device,dtype=input.dtype)
        with torch.cuda.device(input.device):
            self._kernel(self.inputs,self.outputs,self.has_bias,separate_bias,*layout)(
                input.reshape(-1,self.inputs),self.weight,self.bias,self.has_bias,separate_bias,
                output.view(-1,self.outputs))
        return output.chunk(3,dim=-1)
