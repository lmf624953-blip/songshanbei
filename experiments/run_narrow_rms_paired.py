#!/usr/bin/env python3
"""Interleave complete full-work generations, toggling only isolated narrow RMS."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import statistics
import sys
import time
import traceback

HERE=Path(__file__).resolve().parent
ROOT=Path(os.environ['H3_PROJECT_ROOT']).resolve()
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(HERE))
from narrow_rms_runtime import install
from songshan_h3.session import H3Session
from compare_outputs import compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--gpus',default='0,1,2,3')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    path=args.output_dir/'paired.json'
    report=dict(completed=False,requests=[],node=socket.gethostname(),
        generated_results_reused=False,reduced_work=False,
        timed_scope='Synchronous resident complete request including media validation; excludes model loading',
        experiment_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__),HERE/'narrow_rms_bridge.cc',HERE/'narrow_rms_runtime.py')})
    def save(phase):
        report.update(phase=phase,updated_unix_seconds=time.time())
        path.write_text(json.dumps(report,indent=2)+'\n')
        print('Narrow RMS paired phase:',phase,flush=True)
    try:
        save('initializing_dispatch')
        bridge=install()
        request=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
            first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),height=768,width=1344,
            num_frames=124,steps=50,seed=42)
        save('loading_weights')
        with H3Session(args.model_path,map(int,args.gpus.split(','))) as session:
            report.update(runtime_identity=session.runtime_identity,model_startup_seconds=session.startup_seconds)
            for index,(enabled,warmup) in enumerate(((False,True),(True,True),(False,False),
                                                    (True,False),(False,False),(True,False))):
                label='complete_narrow_rms' if enabled else 'complete_base'
                report['active_request']=dict(index=index,policy=label,warmup=warmup)
                save('generating')
                bridge.enable(enabled)
                before=bridge.counts()
                result=session.generate(dict(request,output=str(args.output_dir/f'{index:02d}-{label}/video.mp4')),
                    attention_policy='score-fp32-kpack2-causal',modulation_policy='ninetoothed-fused',
                    auxiliary_math_policy='ninetoothed-aux',vae_math_policy='ninetoothed-fl2va-vae-streaming',
                    trace_attention=False)
                after=bridge.counts()
                launches=after[0]-before[0]
                assert (launches>0) if enabled else (launches==0)
                assert result['vae_adapter_calls']['pipeline']['video_decode_streaming']==1
                result.update(narrow_rms_policy=label,narrow_rms_launches=launches,warmup_excluded=warmup)
                report['requests'].append(result)
                save('request_completed')
        medians={label:statistics.median(r['wall_seconds'] for r in report['requests']
            if not r['warmup_excluded'] and r['narrow_rms_policy']==label)
            for label in ('complete_base','complete_narrow_rms')}
        report.update(median_request_seconds=medians,
            paired_speedup=medians['complete_base']/medians['complete_narrow_rms'])
        report['comparisons']={label:compare(report['requests'][left]['output'],
            report['requests'][right]['output'],args.output_dir/f'{label}.json')['video']
            for label,left,right in (('base_repeat',2,4),('candidate_repeat',3,5),('base_vs_candidate',4,5))}
        report['completed']=True
        save('completed')
        return 0
    except Exception:
        report['error']=traceback.format_exc()
        save('failed')
        print(report['error'],flush=True)
        return 1


if __name__=='__main__':raise SystemExit(main())
