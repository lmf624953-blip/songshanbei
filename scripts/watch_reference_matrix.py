#!/usr/bin/env python3
"""Compare matching completed requests to the independent local reference."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

from compare_outputs import compare


def load(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):
        return None


def eligible(reference,request,*,allow_different_gpus=False):
    fields=('num_frames','steps','seed','fps','height','width')
    for field in fields if allow_different_gpus else ('gpus',*fields):
        if request.get('configuration',{}).get(field)!=reference['configuration'].get(field):
            return False,f'configuration differs: {field}'
    if request.get('prompt_sha256')!=reference['prompt_sha256']:
        return False,'prompt differs'
    if request.get('input_image_sha256',{}).get('first_frame')!=reference['first_frame_sha256']:
        return False,'first frame differs'
    return True,None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-run',type=Path,required=True)
    parser.add_argument('--reports',type=Path,nargs='+',required=True)
    parser.add_argument('--report-list',type=Path,help='Optional JSON array of additional report paths, refreshed while watching')
    parser.add_argument('--allow-different-gpus',action='store_true',help='Quality comparison for an explicitly different device configuration')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--timeout-seconds',type=float,default=86400)
    args=parser.parse_args()
    summary=dict(completed=False,reference_kind='Independent local PyTorch MATH query-chunk output',
        organizer_acceptance_passed=False,performance_claim=False,allow_different_gpus=args.allow_different_gpus,
        reference_run=str(args.reference_run),groups={},comparisons={})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    deadline=time.monotonic()+args.timeout_seconds
    try:
        while time.monotonic()<deadline:
            reference=load(args.reference_run/'run.json')
            if reference is not None and not reference.get('generation_succeeded'):
                raise RuntimeError('Independent reference generation failed')
            all_finished=True
            additional=load(args.report_list) if args.report_list else []
            if additional is not None and not isinstance(additional,list):
                raise ValueError('--report-list must contain a JSON array')
            paths=list(dict.fromkeys([*args.reports,*(Path(value) for value in (additional or []))]))
            for path in paths:
                report=load(path)
                key=str(path)
                if report is None:
                    summary['groups'][key]=dict(status='waiting')
                    all_finished=False
                    continue
                terminal=bool(report.get('completed') or report.get('error'))
                all_finished=all_finished and terminal
                summary['groups'][key]=dict(completed=report.get('completed',False),
                    available_requests=len(report.get('requests',())),error=report.get('error'))
                if reference is None:
                    continue
                for index,request in enumerate(report.get('requests',())):
                    request_key=f'{key}#{index}'
                    if request_key in summary['comparisons']:
                        continue
                    matches,reason=eligible(reference,request,allow_different_gpus=args.allow_different_gpus)
                    if not matches:
                        summary['comparisons'][request_key]=dict(skipped=True,reason=reason)
                        continue
                    destination=Path(request['output'])
                    if not destination.is_file():
                        continue
                    output=args.output.parent/'reference-comparisons'/(
                        hashlib.sha256(request_key.encode()).hexdigest()[:20]+'.json')
                    result=compare(args.reference_run/'video.mp4',destination,output)
                    devices_match=request['configuration']['gpus']==reference['configuration']['gpus']
                    result.update(same_input_and_generation_configuration_verified=devices_match,
                        same_input_and_generation_configuration_except_devices_verified=True,
                        same_device_configuration_verified=devices_match,
                        candidate_devices=request['configuration']['gpus'],reference_devices=reference['configuration']['gpus'],
                        candidate_video_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
                        reference_kind=summary['reference_kind'])
                    output.write_text(json.dumps(result,indent=2)+'\n')
                    summary['comparisons'][request_key]=dict(output=str(destination),comparison=str(output),
                        ssim_match_percent=result['video'].get('ssim_match_percent'),
                        warmup_excluded=request.get('warmup_excluded'),
                        attention_policy=request.get('attention_policy'),modulation_policy=request.get('modulation_policy'),
                        vae_math_policy=request.get('vae_math_policy'),
                        candidate_devices=request['configuration']['gpus'],same_device_configuration_verified=devices_match,
                        generation_and_encode_seconds=request.get('generation_and_encode_seconds'))
                    print(json.dumps(summary['comparisons'][request_key]),flush=True)
            summary['reference_ready']=reference is not None
            summary['updated_unix_seconds']=time.time()
            args.output.write_text(json.dumps(summary,indent=2)+'\n')
            if reference is not None and all_finished:
                summary['completed']=True
                return 0
            time.sleep(30)
        raise TimeoutError('Timed out waiting for reference and all requested reports')
    except Exception:
        summary['error']=traceback.format_exc()
        print(summary['error'],flush=True)
        return 1
    finally:
        args.output.write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
