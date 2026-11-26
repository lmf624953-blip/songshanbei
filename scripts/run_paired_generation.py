#!/usr/bin/env python3
"""Run complete warmups and interleaved paired H3 requests with resident weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import traceback
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_python_cache=tempfile.TemporaryDirectory(prefix='h3-paired-python-')
sys.pycache_prefix=_python_cache.name
from songshan_h3.session import H3Session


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
                            warmup_excluded=request['warmup_excluded'],per_device_sampled_peak_mib=peaks,
                            sampled_peak_total_mib=max(totals) if totals else None,samples=len(selected)))
    return dict(sample_interval_seconds=2,transient_peaks_may_be_missed=True,
                source='rocm-smi driver usage; includes native InfiniCore allocations',requests=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--candidate', choices=('score-fp32','score-fp32-kpack2','score-fp32-kpack2-causal'), default='score-fp32-kpack2')
    parser.add_argument('--candidate-modulation',choices=('restored','ninetoothed-fused'),default='restored')
    parser.add_argument('--profile-kernels',action='store_true',
                        default=os.environ.get('H3_PROFILE_KERNELS','0')=='1',
                        help='Profile one full prediction in each excluded warmup (opt in)')
    parser.add_argument('--no-profile-kernels',dest='profile_kernels',action='store_false')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report_path = args.output_dir/'paired.json'
    request = dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                   first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),
                   height=768,width=1344,num_frames=124,steps=50,seed=42)
    report = dict(completed=False,requests=[],input=request,node=socket.gethostname(),
                  timed_scope='synchronous resident request including policy preparation and media validation; excludes weight loading',
                  generated_results_reused=False,reduced_work=False,reference_similarity_passed=False)
    def checkpoint(phase, **values):
        report.update(phase=phase,updated_unix_seconds=time.time(),**values)
        report_path.write_text(json.dumps(report,indent=2)+'\n')
        print(f'Paired phase: {phase}',flush=True)
    checkpoint('preflight',kernel_profiling_enabled=args.profile_kernels)
    monitor = subprocess.Popen([sys.executable,str(ROOT/'scripts/monitor_devices.py'),
                                '--output='+str(args.output_dir/'device-samples.jsonl')])
    try:
        preflight = args.output_dir/'candidate-preflight.json'
        subprocess.run([sys.executable,str(ROOT/'scripts/check_attention_bridge.py'),
                        '--policy='+args.candidate,'--output='+str(preflight)],check=True,cwd=ROOT)
        report['candidate_preflight'] = str(preflight)
        report['candidate_modulation']=args.candidate_modulation
        if args.candidate_modulation!='restored':
            subprocess.run([sys.executable,str(ROOT/'scripts/check_modulation_bridge.py'),
                            '--output='+str(args.output_dir/'modulation-preflight.json')],check=True,cwd=ROOT)
        if (ROOT/'.git').exists():
            report['git_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        else:
            report['base_release'] = json.loads((ROOT/'env/release.json').read_text())
            report['source_overlays'] = {path.name:json.loads(path.read_text()) for path in
                                        sorted((ROOT/'artifacts').glob('*overlay.json'))}
        report['sources'] = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'songshan_h3/attention_policy.py','songshan_h3/attention_variants.py','songshan_h3/attention_kernel.py',
            'songshan_h3/adaln_kernel.py','songshan_h3/gated_residual.py')}
        # First two are full warmups, then A/B/A/B measures both policies twice.
        plan = [('restored',True),(args.candidate,True),('restored',False),
                (args.candidate,False),('restored',False),(args.candidate,False)]
        checkpoint('loading_weights')
        with H3Session(args.model_path,range(8)) as session:
            report['runtime_identity']=session.runtime_identity
            report['model_startup_seconds'] = session.startup_seconds
            for index,(policy,warmup) in enumerate(plan):
                case = dict(request,output=str(args.output_dir/f'{index:02d}-{policy}'/'video.mp4'))
                print(f'Full request {index}: {policy}, warmup={warmup}',flush=True)
                checkpoint('generating',active_request=dict(index=index,policy=policy,warmup=warmup))
                result = session.generate(case,attention_policy=policy,trace_attention=warmup,
                    modulation_policy=args.candidate_modulation if policy!='restored' else 'restored',
                    profile_transformer_path=args.output_dir/f'kernel-profile-{index:02d}'
                        if warmup and args.profile_kernels else None)
                result['warmup_excluded'] = warmup
                report['requests'].append(result)
                report_path.write_text(json.dumps(report,indent=2)+'\n')
        medians = {policy:statistics.median(r['wall_seconds'] for r in report['requests']
                                          if not r['warmup_excluded'] and r['attention_policy']==policy)
                   for policy in ('restored',args.candidate)}
        pipeline_medians = {policy:statistics.median(r['generation_and_encode_seconds'] for r in report['requests']
                                          if not r['warmup_excluded'] and r['attention_policy']==policy)
                   for policy in ('restored',args.candidate)}
        report.update(median_request_seconds=medians,
                      median_generation_and_encode_seconds=pipeline_medians,
                      generation_and_encode_speedup=pipeline_medians['restored']/pipeline_medians[args.candidate],
                      paired_speedup=medians['restored']/medians[args.candidate],generation_completed=True)
        from compare_outputs import compare
        requests = report['requests']
        report['comparisons'] = {}
        for label,left,right in (('restored_repeat',2,4),('candidate_repeat',3,5),
                                 ('restored_vs_candidate',4,5)):
            comparison = compare(requests[left]['output'],requests[right]['output'],
                                 args.output_dir/f'{label}.json')
            report['comparisons'][label] = comparison['video']
        report['completed'] = True
        report['phase'] = 'completed'
        return 0
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        monitor.terminate()
        try:
            monitor.wait(timeout=20)
        except subprocess.TimeoutExpired:
            monitor.kill()
            monitor.wait()
        try:
            report['device_memory']=summarize_memory(args.output_dir/'device-samples.jsonl',report['requests'])
        except Exception as error:
            report['device_memory_summary_error']=str(error)
        report_path.write_text(json.dumps(report,indent=2)+'\n')
        print(f'Paired report: {report_path}',flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
