#!/usr/bin/env python3
"""Check early duration rejection against the unmodified upstream contract."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from songshan_h3.session import request_arguments


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream',type=Path,default=ROOT/'source-cache/diffusers/src/diffusers/modular_pipelines/minimax_h3/modular_pipeline.py')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/request-validation.json')
    args=parser.parse_args()
    tree=ast.parse(args.upstream.read_text())
    align=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='align_num_frames')
    namespace={}
    exec(compile(ast.Module(body=[align],type_ignores=[]),str(args.upstream),'exec'),namespace)
    # Read the actual fixed contract instead of importing a model or GPU stack.
    fps=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
             and any(isinstance(target,ast.Name) and target.id=='MINIMAX_H3_FPS' for target in n.targets))
    pipeline=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MiniMaxH3ModularPipeline')
    limits={n.name:ast.literal_eval(next(item.value for item in n.body if isinstance(item,ast.Return)))
            for n in pipeline.body if isinstance(n,ast.FunctionDef) and n.name in ('min_duration','max_duration')}
    assert fps==24 and limits==dict(min_duration=5.0,max_duration=15.0)
    accepted=[]
    with tempfile.TemporaryDirectory(prefix='h3-argument-check-') as directory:
        for frames in range(1,401):
            aligned=namespace['align_num_frames'](frames,17,5)
            expected=limits['min_duration']<=aligned/fps<=limits['max_duration']
            try:
                result=request_arguments(directory,(0,),dict(text='Duration contract check',num_frames=frames))
            except ValueError:
                assert not expected,f'Unexpected rejection at {frames}'
            else:
                assert expected,f'Unexpected acceptance at {frames}'
                assert result.num_frames==frames,'Validation must preserve the original request'
                accepted.append(frames)
    assert 'torch' not in sys.modules,'Argument validation must not import the GPU stack'
    report=dict(completed=True,scope='CPU input contract only; no model loading or generation',
        frame_counts_checked=400,accepted_request_range=[min(accepted),max(accepted)],
        upstream_file=str(args.upstream.resolve()),upstream_sha256=hashlib.sha256(args.upstream.read_bytes()).hexdigest(),
        invalid_duration_rejected_before_loading=True,original_frame_request_preserved=True,
        torch_imported=False)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
