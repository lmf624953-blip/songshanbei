"""Leaf-module execution metadata; no activation values or generated answers."""
from collections import Counter
import json


class ModuleTrace:
    def __init__(self, components):
        import torch
        self._handles=[]
        self._counts=Counter()
        self._torch=torch
        for prefix,component in components.items():
            for name,module in component.named_modules():
                if any(module.children()):
                    continue
                label=f'{prefix}.{name}'
                def record(module,inputs,output,label=label):
                    metadata=dict(module=label,type=type(module).__module__+'.'+type(module).__qualname__,
                                  inputs=self._describe(inputs),output=self._describe(output),
                                  parameters={name:list(value.shape) for name,value in module.named_parameters(recurse=False)})
                    for attribute in ('stride','padding','dilation','groups','eps','num_groups'):
                        value=getattr(module,attribute,None)
                        if isinstance(value,(int,float,str,tuple,list)):
                            metadata[attribute]=value
                    self._counts[json.dumps(metadata,sort_keys=True)] += 1
                self._handles.append(module.register_forward_hook(record))

    def _describe(self,value):
        if isinstance(value,self._torch.Tensor):
            return dict(shape=list(value.shape),dtype=str(value.dtype),device=str(value.device))
        if isinstance(value,(tuple,list)):
            return [self._describe(item) for item in value]
        if value is None:
            return None
        return dict(python_type=type(value).__qualname__)

    def close(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def report(self):
        return dict(scope='Video/audio VAE leaf nn.Module calls; functional Tensor operations and native engine internals excluded',
                    runtime_operator_audit_complete=False,
                    executions=[dict(json.loads(key),calls=count) for key,count in self._counts.items()])
