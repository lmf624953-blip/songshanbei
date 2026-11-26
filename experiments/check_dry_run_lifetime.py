#!/usr/bin/env python3
"""Test real Triton invocation preparation without waiting for cyclic GC."""
import argparse
import gc
import json
from pathlib import Path
import weakref

import torch
import ninetoothed
from ninetoothed.backends.materializers.triton import _triton_prepare_invocation


class FakeKernel:
    def __getitem__(self,grid):
        def execute(x,out):
            out.copy_(x)
        return execute


fake_kernel=FakeKernel()


def launch(x,out):
    fake_kernel[(1,)](x,out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expect-retained',action='store_true')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    gc.collect()
    enabled=gc.isenabled()
    gc.disable()
    refs=[]
    plans=[]
    try:
        prepare=_triton_prepare_invocation(launch,fake_kernel)
        for index in range(40):
            x=torch.full((7,11),float(index))
            out=torch.empty_like(x)
            plans.append(prepare((x,out),(None,None),(('positional',0),('positional',1))))
            assert plans[-1] is not None
            refs.extend((weakref.ref(x),weakref.ref(out)))
            del x,out
        retained_before_gc=sum(reference() is not None for reference in refs)
        assert bool(retained_before_gc)==args.expect_retained,retained_before_gc
        # Prepared plans must still bind *new* input/output objects correctly.
        for index,plan in enumerate(plans):
            x=torch.full((3,5),float(index+100))
            out=torch.empty_like(x)
            plan((),(x,out),{})
            torch.testing.assert_close(out,x,rtol=0,atol=0)
        del x,out
        gc.collect()
        retained_after_gc=sum(reference() is not None for reference in refs)
        assert retained_after_gc==0
        report=dict(passed=True,source=ninetoothed.__file__,plans=len(plans),
                    tensors_retained_before_gc=retained_before_gc,tensors_retained_after_gc=retained_after_gc,
                    expected_control_retention=args.expect_retained,new_bindings_checked=True)
        print(json.dumps(report,indent=2))
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,indent=2)+'\n')
    finally:
        if enabled:
            gc.enable()


if __name__=='__main__':
    main()
