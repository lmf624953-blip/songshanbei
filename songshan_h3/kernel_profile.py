"""Optional device-kernel trace of one complete transformer prediction."""
from collections import defaultdict
import json
from pathlib import Path
from types import MethodType


class FirstForwardProfile:
    def __init__(self,module,devices,destination):
        self.module=module
        self.devices=tuple(devices)
        self.destination=Path(destination)
        self._original_override=module.__dict__.get('forward')
        original=module.forward
        self.captured=False
        self.report=None
        def forward(module,*args,**kwargs):
            if self.captured:
                return original(*args,**kwargs)
            import torch
            for device in self.devices:
                torch.cuda.synchronize(device)
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as profiler:
                result=original(*args,**kwargs)
                for device in self.devices:
                    torch.cuda.synchronize(device)
            self.destination.mkdir(parents=True,exist_ok=False)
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
            return result
        module.forward=MethodType(forward,module)

    def close(self):
        if self._original_override is None:
            del self.module.forward
        else:
            self.module.forward=self._original_override
