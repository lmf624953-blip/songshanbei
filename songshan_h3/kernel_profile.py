"""Optional device-kernel trace of one complete transformer prediction."""
from collections import defaultdict
from functools import wraps
import json
from pathlib import Path


class FirstForwardProfile:
    def __init__(self,module,devices,destination,*,warmup_forwards=0):
        if type(warmup_forwards) is not int or warmup_forwards<0:
            raise ValueError('warmup_forwards must be a nonnegative integer')
        self.module=module
        self.devices=tuple(devices)
        self.destination=Path(destination)
        self._original_override=module.__dict__.get('forward')
        original=module.forward
        self.captured=False
        self.report=None
        self._warmup_remaining=warmup_forwards
        def checkpoint(phase):
            self.destination.mkdir(parents=True,exist_ok=True)
            (self.destination/'status.json').write_text(json.dumps(dict(
                phase=phase,devices=list(self.devices),performance_claim=False),indent=2)+'\n')
        @wraps(original)
        def forward(*args,**kwargs):
            if self.captured:
                return original(*args,**kwargs)
            if self._warmup_remaining:
                self._warmup_remaining-=1
                checkpoint('unprofiled_warmup_prediction')
                return original(*args,**kwargs)
            import torch
            checkpoint('synchronizing_before_profile')
            for device in self.devices:
                torch.cuda.synchronize(device)
            checkpoint('initializing_profiler')
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                checkpoint('executing_prediction')
                result=original(*args,**kwargs)
                for device in self.devices:
                    torch.cuda.synchronize(device)
            checkpoint('exporting_trace')
            profiler.export_chrome_trace(str(self.destination/'trace.json'))
            totals=defaultdict(lambda:dict(calls=0,total_device_time_us=0.))
            for event in profiler.events():
                if str(event.device_type)=='DeviceType.CPU':
                    continue
                key=(event.device_index,event.name)
                totals[key]['calls']+=1
                totals[key]['total_device_time_us']+=event.device_time_total
            self.report=dict(
                scope='One full transformer prediction during a complete generated request',
                performance_claim=False,profile_overhead_included=True,
                device_events_captured=bool(totals),
                device_kernel_events=[dict(device=device,name=name,**values)
                    for (device,name),values in sorted(totals.items(),key=lambda item:
                                                       -item[1]['total_device_time_us'])])
            (self.destination/'kernels.json').write_text(json.dumps(self.report,indent=2)+'\n')
            self.captured=True
            checkpoint('completed')
            return result
        module.forward=forward

    def close(self):
        if self._original_override is None:
            del self.module.forward
        else:
            self.module.forward=self._original_override
