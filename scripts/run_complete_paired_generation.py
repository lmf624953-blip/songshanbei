#!/usr/bin/env python3
"""Use the full paired runner to measure all optimized numerical policies."""
import hashlib
import importlib.util
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts'))
spec=importlib.util.spec_from_file_location('_h3_final_complete_pair',ROOT/'scripts/run_paired_generation.py')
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
                      vae_math_policy='ninetoothed-fl2va-vae-streaming' if candidate else 'restored',
                      normalization_policy='ninetoothed-narrow' if candidate else 'restored')
        result=super().generate(*args,**kwargs)
        if candidate:
            assert result['vae_adapter_calls']['pipeline']['video_decode_streaming']==1
            assert result['vae_adapter_calls']['vision_processor']['vision_resize']>0
            assert result['normalization_calls']['ninetoothed']>0
            result['complete_candidate_dispatch_verified']=True
        else:
            assert result['normalization_calls']['ninetoothed']==0
        return result


paired.H3Session=CompleteSession
if __name__=='__main__':raise SystemExit(paired.main())
