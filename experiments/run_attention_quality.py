#!/usr/bin/env python3
"""Run the operator-validated precision candidate in an isolated full request.

Install an experiment-local policy; the normal entry points and default
dispatcher do not gain this option. Public Q/K/V and weight dtypes stay fixed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
_cache=tempfile.TemporaryDirectory(prefix='h3-quality-python-')
sys.pycache_prefix=_cache.name


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,requests=[],registered_in_default_inference=False,
                phase='preflight',performance_claim=False,reduced_work=False,generated_results_reused=False)
    destination=args.output_dir/'quality.json'
    destination.write_text(json.dumps(report,indent=2)+'\n')
    from songshan_h3 import attention_policy
    from attention_compensated_precision import kernel
    from songshan_h3.session import H3Session
    original=attention_policy.configure
    label='probability-compensated-experiment'
    def configure(policy):
        if policy!=label:
            return original(policy)
        original('restored')
        attention_policy._candidate=kernel(128)
        attention_policy._policy=label
    attention_policy.configure=configure
    monitor=subprocess.Popen([sys.executable,str(ROOT/'scripts/monitor_devices.py'),
                              '--output='+str(args.output_dir/'device-samples.jsonl')])
    try:
        import torch
        from check_attention_bridge import check_main_candidate
        from songshan_h3.attention_bridge import install
        install()
        configure(label)
        torch.manual_seed(719)
        report['preflight']={}
        for device in range(8):
            report['preflight'][str(device)]=check_main_candidate(device)
        function=kernel(128)
        report['candidate_source_sha256']=hashlib.sha256(function._artifact.primary_source.encode()).hexdigest()
        report['candidate_module_sha256']=hashlib.sha256(
            (ROOT/'experiments/attention_compensated_precision.py').read_bytes()).hexdigest()
        report['phase']='loading_weights'
        destination.write_text(json.dumps(report,indent=2)+'\n')
        with H3Session(args.model_path,range(8)) as session:
            report.update(runtime_identity=session.runtime_identity,startup_seconds=session.startup_seconds,
                          phase='generating')
            destination.write_text(json.dumps(report,indent=2)+'\n')
            request=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),height=768,width=1344,
                num_frames=124,steps=50,seed=42,output=str(args.output_dir/'video.mp4'))
            result=session.generate(request,attention_policy=label,trace_attention=True)
            assert attention_policy.current()==label
            assert any(item['query_shape'][-2]>=16384 for item in result['attention_shape_trace'])
            report['requests'].append(result)
        report.update(completed=True,phase='completed')
        return 0
    except Exception:
        report.update(error=traceback.format_exc(),phase='failed')
        print(report['error'],flush=True)
        return 1
    finally:
        original('restored')
        attention_policy.configure=original
        monitor.terminate()
        try:
            monitor.wait(timeout=20)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()
        from songshan_h3.memory_telemetry import summarize_memory
        try:
            report['device_memory']=summarize_memory(args.output_dir/'device-samples.jsonl',report['requests'])
        except Exception as error:
            report['device_memory_summary_error']=str(error)
        destination.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
