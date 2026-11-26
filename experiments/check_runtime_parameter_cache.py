#!/usr/bin/env python3
"""Check metadata reuse, argument rebinding, guards and tensor lifetime on CPU."""
import gc
import json
from pathlib import Path
import weakref

import torch
import ninetoothed
from ninetoothed.compiler.runtime import _runtime_wrapper,_verified_runtime_launch
from ninetoothed.ir import LaunchABI,LaunchBinding,TensorSpec


def main():
    names=('x','y','scale','out')
    abi=LaunchABI(public_args=names,outputs=('out',),kernel_args=tuple(
        LaunchBinding(name=name,kind='scalar' if name=='scale' else 'tensor',source=name)
        for name in names))
    specs=tuple(TensorSpec(name=name,ndim=2,dtype='float32') for name in ('x','y','out'))
    prepared=[]
    validated=[]
    def prepare(values,static_values,call_sources):
        # Model the Triton materializer's identity-based CallRef capture.
        sources=[]
        for value in values:
            source=next(index for index,candidate in enumerate(values) if value is candidate)
            sources.append(call_sources[source])
        scale=values[2]
        prepared.append(True)
        class Plan:
            requires_values=False
            def __call__(self,_values,args,kwargs):
                def tensor(index):
                    kind,key=sources[index]
                    return args[key] if kind=='positional' else kwargs[key]
                tensor(3).copy_((tensor(0)+tensor(1))*scale)
        return Plan()
    prepare._rebindable_metadata=True
    def unexpected(*args):
        raise AssertionError('Static invocation was bypassed')
    launch=_verified_runtime_launch(_runtime_wrapper(unexpected,abi,specs=specs,
        device_types=('cpu',),low_level=False,prepare_invocation=prepare,
        validate_bindings=lambda public:validated.append(True)))
    refs=[]
    def run(shape=(3,5),scale=2.,keyword=False,aliased=False,strided=False,parameter=False):
        x=torch.randn(shape)
        if strided:
            x=torch.randn(shape[::-1]).t()
        x=torch.nn.Parameter(x) if parameter else x
        y=x if aliased else torch.randn_like(x)
        y=torch.nn.Parameter(y) if parameter and not aliased else y
        out=torch.empty_like(x)
        expected=(x+y)*scale
        if keyword:
            result=launch(x,y,scale=scale,out=out)
        else:
            result=launch(x,y,scale,out)
        assert result is out
        torch.testing.assert_close(out,expected)
        refs.extend(weakref.ref(value) for value in (x,y,out))
    run()
    first=len(prepared)
    for _ in range(10):run()
    assert len(prepared)==first,('No metadata reuse',len(prepared))
    for options in (dict(scale=3.),dict(shape=(4,5)),dict(keyword=True),
                    dict(aliased=True),dict(strided=True)):
        before=len(prepared)
        run(**options)
        assert len(prepared)==before+1,options
        run(**options)
        assert len(prepared)==before+1,options
    before=len(prepared)
    run(parameter=True)
    assert len(prepared)==before+1
    for _ in range(5):run(parameter=True)
    assert len(prepared)==before+1
    for scale in (0.,-0.):
        before=len(prepared)
        run(scale=scale)
        assert len(prepared)==before+1
    # Scalar tensors must take the checked path on every fresh call. Changing
    # a scalar tensor's value must never reuse a plan that captured its item.
    scalar=torch.tensor(2.)
    before=len(prepared)
    run(scale=scalar)
    scalar.fill_(4.)
    run(scale=scalar)
    assert len(prepared)==before+2
    rejected=0
    for function in (
        lambda:launch(torch.ones(3,5,dtype=torch.float64),torch.ones(3,5),2.,torch.empty(3,5)),
        lambda:launch(torch.ones(3,5),torch.ones(3,5),2.,torch.empty(3,5),unknown=True),
        lambda:launch(torch.ones(3,5),torch.ones(3,5),2.,torch.empty(3,5),scale=2.),
    ):
        try:function()
        except (TypeError,ValueError):rejected+=1
    assert rejected==3
    gc.collect()
    assert all(reference() is None for reference in refs),'Cached activations are retained'
    # Bounded eviction: revisit a shape after more than 64 distinct contracts.
    for rows in range(70,140):run(shape=(rows,5))
    before=len(prepared)
    run()
    assert len(prepared)==before+1
    report=dict(passed=True,ninetoothed_source=ninetoothed.__file__,prepared_plans=len(prepared),
        validation_calls=len(validated),invalid_calls_rejected=rejected,tensor_lifetime_verified=True,
        checks=['new tensor objects','scalar changes','shape changes','keyword layout','identity aliases',
                'strided views','signed zero','scalar tensors','validation guards','bounded eviction'])
    print(json.dumps(report,indent=2))
    (Path(__file__).resolve().parents[1]/'artifacts/runtime-metadata-parameter-cpu.json').write_text(
        json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    main()
