"""Summarize synchronous request windows in driver-visible memory samples."""
import json
import statistics


def summarize_memory(path, requests):
    samples=[json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    results=[]
    for request in requests:
        selected=[sample for sample in samples if
                  request['request_start_unix_seconds'] <= sample['unix_seconds'] <= request['request_end_unix_seconds']]
        peaks={}
        totals=[]
        for sample in selected:
            instant=[]
            for device,values in sample.get('devices',{}).items():
                if not isinstance(values,dict):
                    continue
                # This DTK exposes MiB, not the bytes used by upstream ROCm.
                value=values.get('vram Total Used Memory (MiB)')
                if value is not None:
                    used=float(value)
                    peaks[device]=max(peaks.get(device,0),used)
                    instant.append(used)
            if instant:
                totals.append(sum(instant))
        results.append(dict(request_index=request['request_index'],attention_policy=request['attention_policy'],
                            vae_math_policy=request.get('vae_math_policy'),
                            modulation_policy=request.get('modulation_policy'),
                            warmup_excluded=request.get('warmup_excluded'),per_device_sampled_peak_mib=peaks,
                            sampled_peak_total_mib=max(totals) if totals else None,samples=len(selected)))
    intervals=[right['unix_seconds']-left['unix_seconds'] for left,right in zip(samples,samples[1:])
               if right['unix_seconds']>left['unix_seconds']]
    return dict(sample_interval_seconds=statistics.median(intervals) if intervals else None,
                transient_peaks_may_be_missed=True,
                source='rocm-smi driver usage; includes native InfiniCore allocations',requests=results)

