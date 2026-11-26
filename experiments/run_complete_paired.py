#!/usr/bin/env python3
"""Use the standard A/B/A/B runner for the complete numerical candidate."""
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

ROOT=Path(os.environ.get('H3_PROJECT_ROOT',str(Path(__file__).resolve().parents[1]))).resolve()
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('_h3_complete_pair_driver',ROOT/'scripts/run_paired_generation.py')
paired=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=paired
spec.loader.exec_module(paired)


class CompleteSession(paired.H3Session):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.runtime_identity['complete_pair_runner_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def generate(self,*args,**kwargs):
        candidate=kwargs.get('attention_policy','restored')!='restored'
        kwargs.update(auxiliary_math_policy='ninetoothed-aux' if candidate else 'restored',
                      vae_math_policy='ninetoothed-fl2va-vae-streaming' if candidate else 'restored')
        result=super().generate(*args,**kwargs)
        if candidate:
            calls=result['vae_adapter_calls']
            assert calls['pipeline']['video_decode_streaming']==1
            assert calls['vision_processor']['vision_resize']>0
            assert calls['video_decoder']['packed_qkv']>0
            result['complete_candidate_dispatch_verified']=True
        return result


paired.H3Session=CompleteSession
if __name__=='__main__':
    raise SystemExit(paired.main())
