#!/usr/bin/env python3
"""Full-work A/B/A/B quality trial for the isolated overflow-safe precision path."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['H3_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(HERE))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--gpus',default='0,1,2,3')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    path=args.output_dir/'quality.json'
    report=dict(completed=False,requests=[],performance_claim=False,
        registered_in_default_inference=False,generated_results_reused=False,reduced_work=False,
        experiment_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(__file__),HERE/'preconverted_attention_values.py')})
    def save(phase):
        report.update(phase=phase,updated_unix_seconds=time.time())
        path.write_text(json.dumps(report,indent=2)+'\n')
        print('Preconverted quality phase:',phase,flush=True)
    from songshan_h3 import attention_policy
    from songshan_h3.attention_bridge import install
    from songshan_h3.session import H3Session
    from preconverted_attention_values import kernels,launch
    from compare_outputs import compare
    import torch
    original=attention_policy.configure
    label='safe-preconverted-values-experiment'
    def configure(policy):
        if policy!=label:return original(policy)
        original('score-fp32-kpack2-causal')
        attention_policy._candidate=launch
        attention_policy._policy=label
    attention_policy.configure=configure
    devices=list(map(int,args.gpus.split(',')))
    try:
        save('preflight')
        install();kernels()
        # Run through the real native callback and each selected device stream.
        from check_attention_bridge import check_main_candidate
        configure(label)
        report['preflight']={str(device):check_main_candidate(device) for device in devices}
        save('loading_weights')
        with H3Session(args.model_path,devices) as session:
            report.update(runtime_identity=session.runtime_identity,model_startup_seconds=session.startup_seconds)
            request=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),height=768,width=1344,
                num_frames=124,steps=50,seed=42)
            for index,policy in enumerate(('score-fp32-kpack2-causal',label,'score-fp32-kpack2-causal',label)):
                report['active_request']=dict(index=index,policy=policy)
                save('generating')
                result=session.generate(dict(request,output=str(args.output_dir/f'{index:02d}-{policy}/video.mp4')),
                    attention_policy=policy,modulation_policy='ninetoothed-fused',
                    auxiliary_math_policy='ninetoothed-aux',vae_math_policy='ninetoothed-fl2va-vae-streaming',
                    trace_attention=False)
                assert attention_policy.current()==policy
                assert result['vae_adapter_calls']['pipeline']['video_decode_streaming']==1
                report['requests'].append(result)
                save('request_completed')
        requests=report['requests']
        report['comparisons']={name:compare(requests[a]['output'],requests[b]['output'],
            args.output_dir/f'{name}.json')['video'] for name,a,b in
            (('base_repeat',0,2),('candidate_repeat',1,3),('base_vs_candidate',2,3))}
        report['completed']=True
        save('completed')
        return 0
    except Exception:
        report['error']=traceback.format_exc();save('failed');print(report['error'],flush=True)
        return 1
    finally:attention_policy.configure=original;original('restored')


if __name__=='__main__':raise SystemExit(main())
