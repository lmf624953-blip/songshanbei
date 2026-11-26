#!/usr/bin/env python3
"""Compatible FL2VA inference and sequential requests with resident weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from songshan_h3.session import H3Session, request_arguments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('fl2va', 'batch'):
        command = commands.add_parser(name)
        command.add_argument('--model-path', required=True, type=Path)
        command.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
        command.add_argument('--report', type=Path)
        command.add_argument('--check-inputs', action='store_true')
        command.add_argument('--attention-policy',choices=('restored','score-fp32','score-fp32-kpack2','score-fp32-kpack2-causal'),
                             default='restored')
        command.add_argument('--auxiliary-math-policy',choices=('restored','ninetoothed-aux'),
                             default='restored')
        command.add_argument('--modulation-policy',choices=('restored','ninetoothed-fused'),default='restored')
        command.add_argument('--normalization-policy',choices=('restored','ninetoothed-narrow'),default='restored')
        command.add_argument('--vae-math-policy',choices=('restored','ninetoothed-video-encoder','ninetoothed-fl2va-vae',
                                                       'ninetoothed-fl2va-vae-optimized',
                                                       'ninetoothed-fl2va-vae-optimized-vision',
                                                       'ninetoothed-fl2va-vae-streaming'),default='restored')
    single = commands.choices['fl2va']
    single.add_argument('--text', required=True)
    single.add_argument('--first-frame')
    single.add_argument('--last-frame')
    single.add_argument('--num-frames', type=int, default=124)
    single.add_argument('--steps', type=int, default=50)
    single.add_argument('--seed', type=int, default=42)
    single.add_argument('--height', type=int)
    single.add_argument('--width', type=int)
    single.add_argument('--output', default='video.mp4')
    batch = commands.choices['batch']
    batch.add_argument('--cases', type=Path, required=True, help='JSON array or JSON Lines')
    batch.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    gpus = tuple(int(value) for value in args.gpus.split(','))
    if not gpus or min(gpus) < 0 or len(set(gpus)) != len(gpus):
        parser.error('gpus must be distinct nonnegative device indices')
    if args.command == 'fl2va':
        cases = [{key:getattr(args,key) for key in (
            'text','first_frame','last_frame','num_frames','steps','seed','height','width','output')}]
    else:
        text = args.cases.read_text()
        cases = json.loads(text) if text.lstrip().startswith('[') else [json.loads(line) for line in text.splitlines() if line.strip()]
        if not isinstance(cases, list) or not cases:
            parser.error('cases must contain at least one request')
        for index, case in enumerate(cases):
            if not isinstance(case, dict):
                parser.error(f'case {index} must be an object')
            for field in ('first_frame', 'last_frame'):
                if case.get(field) is not None and not Path(case[field]).is_absolute():
                    case[field] = str(args.cases.resolve().parent / case[field])
            destination = Path(case.get('output') or f'case-{index:04d}/video.mp4')
            if not destination.is_absolute():
                destination = args.output_dir.resolve() / destination
            case['output'] = str(destination.resolve())
        if len({case['output'] for case in cases}) != len(cases):
            parser.error('Each batch request must have a distinct output path')
    for case in cases:
        request_arguments(args.model_path, gpus, case)
    if args.check_inputs:
        print(json.dumps(dict(valid_requests=len(cases), model_path=str(args.model_path), gpus=gpus), indent=2))
        return 0
    report_path = args.report or ((args.output_dir / 'session.json') if args.command == 'batch'
                                  else Path(cases[0]['output']).parent / 'session.json')
    report_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    report = dict(requests=[], completed=False, generation_work_reduced=False,
                  generated_results_reused=False, input_requests=cases,phase='loading_weights')
    report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    try:
        with H3Session(args.model_path, gpus) as session:
            report['runtime_identity']=session.runtime_identity
            report['session_startup_wall_seconds'] = time.perf_counter() - started
            report['model_startup_seconds'] = session.startup_seconds
            report['model_startup_timings_seconds'] = {
                name:sum(samples) for name,samples in session.startup_timings.values.items()}
            for case in cases:
                report.update(phase='generating',active_request_index=len(report['requests']))
                report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                result = session.generate(case,attention_policy=args.attention_policy,
                                          auxiliary_math_policy=args.auxiliary_math_policy,
                                          modulation_policy=args.modulation_policy,
                                          normalization_policy=args.normalization_policy,
                                          vae_math_policy=args.vae_math_policy,
                                          trace_attention=args.command=='batch' and not report['requests'])
                report['requests'].append(result)
                report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
                print(json.dumps(result,ensure_ascii=False), flush=True)
        # Compare repeated identical requests after full execution. This checks
        # state reuse; generation always ran independently for every request.
        if args.command == 'batch':
            from compare_outputs import compare
            seen={}
            report['repeated_request_comparisons']=[]
            for index,result in enumerate(report['requests']):
                signature=dict(configuration=result['configuration'],images=result['input_image_sha256'])
                fingerprint=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
                if fingerprint in seen:
                    previous=seen[fingerprint]
                    path=report_path.parent/f'comparison-{previous:04d}-{index:04d}.json'
                    metrics=compare(report['requests'][previous]['output'],result['output'],path)
                    report['repeated_request_comparisons'].append(
                        dict(previous=previous,current=index,report=str(path),video=metrics['video']))
                else:
                    seen[fingerprint]=index
        report['completed'] = True
        report['phase']='completed'
        return 0
    except Exception:
        report['error'] = traceback.format_exc()
        print(report['error'], file=sys.stderr, flush=True)
        return 1
    finally:
        report['total_wall_seconds'] = time.perf_counter() - started
        report_path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
        print(f'Session report: {report_path}', flush=True)


if __name__ == '__main__':
    raise SystemExit(main())
