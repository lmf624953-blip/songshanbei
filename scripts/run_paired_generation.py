#!/usr/bin/env python3
"""Run complete warmups and interleaved paired H3 requests with resident weights."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from songshan_h3.session import H3Session


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--candidate', choices=('score-fp32','score-fp32-kpack2'), default='score-fp32-kpack2')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report_path = args.output_dir/'paired.json'
    request = dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                   first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),
                   height=768,width=1344,num_frames=124,steps=50,seed=42)
    report = dict(completed=False,requests=[],input=request,node=socket.gethostname(),
                  timed_scope='resident full request, inputs through synchronized encoded video; excludes weight loading',
                  generated_results_reused=False,reduced_work=False,reference_similarity_passed=False)
    try:
        preflight = args.output_dir/'candidate-preflight.json'
        subprocess.run([sys.executable,str(ROOT/'scripts/check_attention_bridge.py'),
                        '--policy='+args.candidate,'--output='+str(preflight)],check=True,cwd=ROOT)
        report['candidate_preflight'] = str(preflight)
        report['git_commit'] = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        report['sources'] = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in (
            'songshan_h3/attention_policy.py','songshan_h3/attention_variants.py','songshan_h3/attention_kernel.py')}
        # First two are full warmups, then A/B/A/B measures both policies twice.
        plan = [('restored',True),(args.candidate,True),('restored',False),
                (args.candidate,False),('restored',False),(args.candidate,False)]
        with H3Session(args.model_path,range(8)) as session:
            report['model_startup_seconds'] = session.startup_seconds
            for index,(policy,warmup) in enumerate(plan):
                case = dict(request,output=str(args.output_dir/f'{index:02d}-{policy}'/'video.mp4'))
                print(f'Full request {index}: {policy}, warmup={warmup}',flush=True)
                result = session.generate(case,attention_policy=policy,trace_attention=warmup)
                result['warmup_excluded'] = warmup
                report['requests'].append(result)
                report_path.write_text(json.dumps(report,indent=2)+'\n')
        medians = {policy:statistics.median(r['generation_and_encode_seconds'] for r in report['requests']
                                          if not r['warmup_excluded'] and r['attention_policy']==policy)
                   for policy in ('restored',args.candidate)}
        report.update(median_request_seconds=medians,
                      paired_speedup=medians['restored']/medians[args.candidate],completed=True)
        from compare_outputs import compare
        requests = report['requests']
        report['comparisons'] = {}
        for label,left,right in (('restored_repeat',2,4),('candidate_repeat',3,5),
                                 ('restored_vs_candidate',4,5)):
            comparison = compare(requests[left]['output'],requests[right]['output'],
                                 args.output_dir/f'{label}.json')
            report['comparisons'][label] = comparison['video']
        return 0
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'],flush=True)
        return 1
    finally:
        report_path.write_text(json.dumps(report,indent=2)+'\n')
        print(f'Paired report: {report_path}',flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
