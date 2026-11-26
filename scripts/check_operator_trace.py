#!/usr/bin/env python3
"""Verify functional-call coverage, unchanged results and bounded trace storage."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
import torch.nn.functional as F
from songshan_h3.operator_trace import OperatorTrace


def main():
    torch.manual_seed(107)
    x=torch.randn(2,8,5,7)
    weight=torch.randn(8,8,3,3)
    def compute():
        return F.silu(F.group_norm(F.conv2d(x,weight,padding=1),4)).transpose(2,3)
    with torch.inference_mode():
        expected=compute()
        trace=OperatorTrace()
        with trace:
            actual=compute()
            repeated=compute()
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)
        torch.testing.assert_close(repeated,expected,rtol=0,atol=0)
        report=trace.report()
        for operator in ('aten.conv2d.default','aten.group_norm.default',
                         'aten.silu.default','aten.transpose.int'):
            assert report['operator_calls'][operator]==2,report
        assert report['calls_with_omitted_signatures']==0
        assert all(entry['calls']==2 for entry in report['executions'])
        bounded=OperatorTrace(max_signatures=1)
        with bounded:
            compute()
        assert len(bounded.report()['executions'])==1
        assert bounded.report()['calls_with_omitted_signatures']>0
        assert torch.equal(compute(),expected)
    print(json.dumps(dict(passed=True,scope='CPU functional convolution, groupnorm, activation and view',
                          operators=report['operator_calls'],bounded_storage_passed=True),indent=2))


if __name__=='__main__':
    main()
