#!/usr/bin/env python3
"""Full A/B/A generation for optional NineToothed RoPE and Euler adapters."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import traceback
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
# Compute nodes share source and historical bytecode over the cluster filesystem.
# Give every regression process a fresh bytecode namespace before project imports.
_python_cache=tempfile.TemporaryDirectory(prefix='h3-regression-python-')
sys.pycache_prefix=_python_cache.name
from songshan_h3.session import H3Session
from compare_outputs import compare


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--component',choices=('auxiliary','video-encoder','full-vae'),default='auxiliary')
    parser.add_argument('--optimized-decoder',action='store_true')
    parser.add_argument('--resize-vision',action='store_true')
    parser.add_argument('--stream-video',action='store_true')
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    report=dict(completed=False,requests=[],purpose=f'{args.component} operator quality/state regression',
                performance_claim=False,organizer_acceptance_passed=False,phase='preflight')
    (args.output_dir/'regression.json').write_text(json.dumps(report,indent=2)+'\n')
    monitor=subprocess.Popen([sys.executable,str(ROOT/'scripts/monitor_devices.py'),
                              '--output='+str(args.output_dir/'device-samples.jsonl')])
    try:
        for script in (() if args.component!='auxiliary' else ('check_rotary_cache.py','check_scheduler_kernel.py')):
            subprocess.run([sys.executable,str(ROOT/'scripts'/script),
                            '--output='+str(args.output_dir/(script+'.json'))],check=True,cwd=ROOT)
        case=dict(text=(ROOT/'samples/minimax_h3_public/prompt.txt').read_text(),
                  first_frame=str(ROOT/'samples/minimax_h3_public/first_frame.png'),
                  height=768,width=1344,num_frames=124,steps=50,seed=42)
        report['phase']='loading_weights'
        (args.output_dir/'regression.json').write_text(json.dumps(report,indent=2)+'\n')
        with H3Session(args.model_path,range(8)) as session:
            report['runtime_identity']=session.runtime_identity
            report['model_startup_seconds']=session.startup_seconds
            candidate={'video-encoder':'ninetoothed-video-encoder','auxiliary':'ninetoothed-aux',
                       'full-vae':'ninetoothed-fl2va-vae'}[args.component]
            if args.optimized_decoder:
                if args.component!='full-vae':
                    raise ValueError('--optimized-decoder requires --component=full-vae')
                candidate+='-optimized'
            if args.resize_vision:
                if args.component!='full-vae' or not args.optimized_decoder:
                    raise ValueError('--resize-vision requires --component=full-vae --optimized-decoder')
                candidate+='-vision'
            if args.stream_video:
                if not args.resize_vision:
                    raise ValueError('--stream-video requires --resize-vision')
                candidate='ninetoothed-fl2va-vae-streaming'
            for index,policy in enumerate(('restored',candidate,'restored')):
                report.update(phase='generating',active_request=dict(index=index,policy=policy))
                (args.output_dir/'regression.json').write_text(json.dumps(report,indent=2)+'\n')
                request=dict(case,output=str(args.output_dir/f'{index:02d}-{policy}'/'video.mp4'))
                result=session.generate(request,
                    auxiliary_math_policy=(policy if args.component=='auxiliary' else
                                           'ninetoothed-aux' if args.component=='full-vae' and policy!='restored' else 'restored'),
                    vae_math_policy=policy if args.component!='auxiliary' else 'restored',
                    trace_attention=args.component=='full-vae' and policy!='restored')
                if args.component=='full-vae' and args.optimized_decoder and policy!='restored':
                    calls=result['vae_adapter_calls']
                    decoder=calls['video_decoder']
                    count=decoder['attention']
                    assert count>0 and decoder['packed_qkv']==count
                    assert decoder['fused_norm_rotary']==2*count and decoder['fused_linear_swiglu']==count
                    assert calls['vision_processor']['vision_pixel_affine']>0
                    if args.resize_vision:
                        assert calls['vision_processor']['vision_resize']>0
                    if args.stream_video:
                        assert calls['pipeline']['video_decode_streaming']==1
                        assert calls['pipeline']['streamed_video_frames']==case['num_frames']
                    result['optimized_vae_dispatch_verified']=True
                report['requests'].append(result)
                (args.output_dir/'regression.json').write_text(json.dumps(report,indent=2)+'\n')
        report['comparisons']={}
        for label,left,right in (('restored_repeat',0,2),('restored_vs_auxiliary',2,1)):
            item=compare(report['requests'][left]['output'],report['requests'][right]['output'],
                         args.output_dir/f'{label}.json')
            report['comparisons'][label]=item['video']
        report['completed']=True
        report['phase']='completed'
        return 0
    except Exception:
        report['error']=traceback.format_exc()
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
            from songshan_h3.memory_telemetry import summarize_memory
            report['device_memory']=summarize_memory(args.output_dir/'device-samples.jsonl',report['requests'])
        except Exception as error:
            report['device_memory_summary_error']=str(error)
        (args.output_dir/'regression.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    raise SystemExit(main())
