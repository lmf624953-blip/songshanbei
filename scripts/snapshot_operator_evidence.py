#!/usr/bin/env python3
"""Freeze completed local operator experiments for reviewable release evidence."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
reports=('attention-candidate-device.json','rotary-cache-check.json','scheduler-kernel-check.json',
         'conv3d-kernel-check.json','ninetoothed-compiler-options-check.json',
         'video-padding-check.json','adaln-kernel-check.json','gated-residual-check.json',
         'causal-attention-check.json','modulation-bridge-eight-device.json',
         'attention-combined-eight-device.json','attention-candidate-bytecode-cache.json',
         'rotary-bytecode-cache.json','scheduler-bytecode-cache.json')
evidence=dict(scope='Local numerical operator checks; full generation and formal acceptance are separate',
              formal_acceptance_passed=False,reports={},source_sha256={})
for name in reports:
    path=ROOT/'artifacts'/name
    record=json.loads(path.read_text())
    if not record.get('passed',record.get('device_execution_passed',False)):
        raise SystemExit(f'Operator report is not passing: {path}')
    evidence['reports'][name]=record
for name in ('attention_kernel.py','attention_variants.py','attention_policy.py','rotary_cache.py',
             'scheduler_kernel.py','conv3d_kernel.py','auxiliary_adapters.py','video_padding.py',
             'adaln_kernel.py','gated_residual.py','modulation_bridge.py','modulation_bridge.cc'):
    evidence['source_sha256']['songshan_h3/'+name]=hashlib.sha256((ROOT/'songshan_h3'/name).read_bytes()).hexdigest()
evidence['source_sha256']['patches/ninetoothed/0001-hip-jit-compiler-options.patch']=hashlib.sha256(
    (ROOT/'patches/ninetoothed/0001-hip-jit-compiler-options.patch').read_bytes()).hexdigest()
for name in ('patches/ninetoothed/0002-cache-host-invocation-bytecode.patch',
             'patches/InfiniCore/0003-h3-modulation-dispatch.patch',
             'patches/InfiniLM/0004-h3-fused-modulation.patch'):
    evidence['source_sha256'][name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
destination=ROOT/'benchmarks/operator-validation-20261126.json'
destination.write_text(json.dumps(evidence,indent=2)+'\n')
sweeps=dict(scope='Synthetic operator-only experiments, including overlap with independent reference model loading',
            end_to_end_speedup_verified=False,sweeps={})
for name in ('attention-tuning-1219265.json','attention-expanded-overlap-1218994.json',
             'attention-compiler-overlap-1218994.json','attention-specialized-overlap-1218994.json',
             'attention-causal-overlap-1218994.json'):
    sweeps['sweeps'][name]=json.loads((ROOT/'artifacts'/name).read_text())
(ROOT/'benchmarks/attention-experiments-20261126.json').write_text(json.dumps(sweeps,indent=2)+'\n')
print('Snapshotted local operator evidence; full generation acceptance remains pending')
