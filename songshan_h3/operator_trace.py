"""Bounded ATen call metadata for the Python pipeline, without tensor values."""
from collections import Counter
import json
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class OperatorTrace(TorchDispatchMode):
    def __init__(self, max_signatures=20000,*,record_numeric_origins=False,max_origin_signatures=256):
        super().__init__()
        if max_signatures < 1:
            raise ValueError('max_signatures must be positive')
        self.max_signatures = max_signatures
        self._counts = Counter()
        self._operators = Counter()
        self._omitted = 0
        self._numeric_origins={}
        self.record_numeric_origins=record_numeric_origins
        self.max_origin_signatures=max_origin_signatures

    @staticmethod
    def _describe(value):
        if isinstance(value, torch.Tensor):
            return dict(shape=list(value.shape), stride=list(value.stride()),
                        dtype=str(value.dtype), device=str(value.device))
        if isinstance(value, (tuple, list)):
            return [OperatorTrace._describe(item) for item in value]
        if isinstance(value, dict):
            return {str(key): OperatorTrace._describe(item) for key, item in value.items()}
        # Record scalar *types*, never scalar tensors, prompt text, or data.
        return dict(python_type=type(value).__qualname__)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        name = str(func)
        self._operators[name] += 1
        signature = json.dumps(dict(operator=name, inputs=self._describe(args),
                                    kwargs=self._describe(kwargs), output=self._describe(output)),
                               sort_keys=True)
        if signature in self._counts or len(self._counts) < self.max_signatures:
            self._counts[signature] += 1
        else:
            self._omitted += 1
        numeric_prefixes=('aten.add.','aten.add_.','aten.sub.','aten.rsub.','aten.mul.','aten.div.',
            'aten.div_.','aten.pow.','aten.reciprocal.','aten.sin.','aten.cos.','aten.exp.',
            'aten.rsqrt.','aten.mean.','aten.sum.','aten.linspace.','aten.arange.',
            'aten._upsample','aten.index_put_.')
        if (self.record_numeric_origins and name.startswith(numeric_prefixes)
                and signature not in self._numeric_origins
                and len(self._numeric_origins)<self.max_origin_signatures):
            self._numeric_origins[signature]=[dict(file=frame.filename,line=frame.lineno,function=frame.name)
                for frame in traceback.extract_stack(limit=12)[:-1]]
        return output

    def report(self):
        return dict(
            scope='ATen calls visible to TorchDispatchMode during the Python generation pipeline; '
                  'native InfiniCore calls and device kernels launched directly by NineToothed are excluded',
            runtime_operator_audit_complete=False,
            includes_tensor_values=False,
            operator_calls=dict(self._operators),
            signature_limit=self.max_signatures,
            calls_with_omitted_signatures=self._omitted,
            numeric_origin_signature_limit=self.max_origin_signatures if self.record_numeric_origins else 0,
            executions=[dict(json.loads(key), calls=count,
                             **({'numeric_origin':self._numeric_origins[key]} if key in self._numeric_origins else {}))
                        for key, count in self._counts.items()])
