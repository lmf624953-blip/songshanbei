#!/usr/bin/env python3
"""Inventory direct numerical API calls; this is not a runtime compliance proof."""
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORAGE = Path(os.environ['SONGSHAN_STORAGE'])
DIFFUSERS = STORAGE/'sources/diffusers/src/diffusers'
sources = {
    'native_adapter': ROOT/'sources/InfiniLM-build/python/infinilm/multimodal/minimax_h3.py',
    'video_vae': DIFFUSERS/'models/autoencoders/autoencoder_kl_minimax_h3.py',
    'audio_vae': DIFFUSERS/'models/autoencoders/autoencoder_kl_minimax_h3_audio.py',
    'scheduler': DIFFUSERS/'schedulers/scheduling_minimax_h3.py',
}
sources.update({f'pipeline.{p.stem}':p for p in sorted(
    (DIFFUSERS/'modular_pipelines/minimax_h3').glob('*.py'))})


class Calls(ast.NodeVisitor):
    def __init__(self):
        self.scope = []
        self.calls = []

    def visit_ClassDef(self, node):
        self.scope.append(node.name)
        self.generic_visit(node)
        self.scope.pop()

    visit_FunctionDef = visit_ClassDef
    visit_AsyncFunctionDef = visit_ClassDef

    def visit_Call(self, node):
        name = ast.unparse(node.func)
        if name.startswith(('torch.', 'nn.', 'F.', 'infinicore.', 'dispatch_attention_fn')):
            self.calls.append(dict(line=node.lineno,scope='.'.join(self.scope),api=name))
        self.generic_visit(node)


report = dict(method='Static direct-call inventory, including branches not necessarily executed by FL2VA',
              runtime_trace_complete=False, competition_compliance_verified=False, files={})
for label, path in sources.items():
    payload = path.read_bytes()
    collector = Calls()
    collector.visit(ast.parse(payload.decode()))
    report['files'][label] = dict(path=str(path),sha256=hashlib.sha256(payload).hexdigest(),
                                 api_counts=dict(Counter(x['api'] for x in collector.calls)),
                                 callsites=collector.calls)
report['review_findings'] = [
    'Native condition encoder and denoiser dispatch to InfiniLM/InfiniCore; exact allowed foundational capabilities need explicit evidence.',
    'Dense/varlen native attention and video VAE attention use the project NineToothed operator.',
    'The native adapter still builds continuous rotary cache through Torch arithmetic/trigonometry; a NineToothed candidate is under test.',
    'Video VAE retains Torch convolutions, projections, normalization, activations, rotary arithmetic and latent blending.',
    'Audio VAE retains Torch convolutions, attention/MLP, nonlinearities and sampling filters.',
    'Scheduler and pipeline retain Torch latent updates, conditioning transforms and numerical preprocessing.',
    'No full operator-boundary compliance claim can be made from deployment success or this static inventory.',
]
destination = ROOT/'artifacts/operator-boundary-audit.json'
destination.parent.mkdir(exist_ok=True)
destination.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(report=str(destination),files=len(sources),
                      direct_calls=sum(len(x['callsites']) for x in report['files'].values()),
                      competition_compliance_verified=False),indent=2))
