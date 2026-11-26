#!/usr/bin/env python3
"""Check that the vendor profiler captures device work before H3 profiling."""
import json
import inspect
from pathlib import Path
import sys
import time

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from songshan_h3.kernel_profile import FirstForwardProfile
output=ROOT/'artifacts/device-profiler-check'
output.mkdir(parents=True,exist_ok=True)
torch.manual_seed(131)
input=torch.randn(1024,1024,device='cuda')
for _ in range(2):
    expected=input @ input
torch.cuda.synchronize()
started=time.perf_counter()
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as profiler:
    actual=input @ input
    torch.cuda.synchronize()
torch.testing.assert_close(actual,expected)
profiler.export_chrome_trace(str(output/'trace.json'))
events=[dict(name=event.name,device_type=str(event.device_type),
             device_time_us=event.device_time_total,device_index=event.device_index)
        for event in profiler.events() if str(event.device_type)!='DeviceType.CPU']
report=dict(passed=bool(events),events=events,wall_seconds=time.perf_counter()-started,
            kineto_available=torch.profiler.kineto_available())
(output/'check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
if not events:
    raise SystemExit('Device profiler did not capture device kernel events')

class Matmul(torch.nn.Module):
    def forward(self,input):
        return input @ input

module=Matmul()
original_signature=inspect.signature(module.forward)
profile_path=output/f'wrapper-{time.time_ns()}'
wrapper=FirstForwardProfile(module,[0],profile_path)
assert inspect.signature(module.forward)==original_signature
try:
    first=module(input)
    assert wrapper.captured and wrapper.report['device_events_captured']
    summary=(profile_path/'kernels.json').read_bytes()
    second=module(input)
    assert (profile_path/'kernels.json').read_bytes()==summary
    torch.testing.assert_close(first,expected)
    torch.testing.assert_close(second,expected)
finally:
    wrapper.close()
assert 'forward' not in module.__dict__
print('First-forward wrapper: device events captured once, outputs checked, method restored',flush=True)

profile_path=output/f'warmed-wrapper-{time.time_ns()}'
wrapper=FirstForwardProfile(module,[0],profile_path,warmup_forwards=1)
try:
    first=module(input)
    assert not wrapper.captured and not (profile_path/'kernels.json').exists()
    second=module(input)
    assert wrapper.captured and wrapper.report['device_events_captured']
    torch.testing.assert_close(first,expected)
    torch.testing.assert_close(second,expected)
finally:
    wrapper.close()
assert 'forward' not in module.__dict__
print('Warmup wrapper: first call unprofiled, second captured, outputs checked',flush=True)
