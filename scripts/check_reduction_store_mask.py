#!/usr/bin/env python3
"""Check the scalar-store fix and unchanged existing numerical kernel sources."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from ninetoothed.backends.emitters.triton import TARGET
from ninetoothed.backends.emitters import ssa as patched
from ninetoothed.compiler import DEFAULT_COMPILER
from songshan_h3.attention_kernel import kernel as attention
from songshan_h3.attention_variants import make_variant
from songshan_h3.adaln_kernel import kernel as adaln
from songshan_h3.gated_residual import kernel as gate
from songshan_h3.rotary_cache import kernel as rotary
from songshan_h3.scheduler_kernel import kernel as scheduler
from songshan_h3.video_group_norm import kernels as groupnorm


def main():
    original=Path(os.environ['SONGSHAN_STORAGE'])/'sources/ninetoothed/src/ninetoothed/backends/emitters/ssa.py'
    name='ninetoothed.backends.emitters._h3_pristine_ssa'
    spec=importlib.util.spec_from_file_location(name,original)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    checks=[]
    def render(emitter,handle):
        # Compile the same frozen request through both versions. Compilation
        # includes the scheduling passes that precede initial emission.
        original_operation=patched._emit_operation
        patched._emit_operation=emitter._emit_operation
        try:
            return DEFAULT_COMPILER.compile(handle._compilation.request).artifact.primary_source
        finally:
            patched._emit_operation=original_operation
    handles=[('attention_restored',attention()),('attention_fp32',make_variant(128,score_scaling=True,kpack=2)),
             ('attention_causal',make_variant(128,bounded_causal=True,ungroup_single_kv=True,query_heads=5,kpack=2)),
             ('adaln_attention',adaln(5376,6,32256,0)),('adaln_mlp',adaln(5376,6,32256,3)),
             ('gate_attention',gate(5376,6,2)),('gate_mlp',gate(5376,6,5)),('scheduler',scheduler()),
             ('rotary',rotary())]
    for label,handle in handles:
        before=render(module,handle)
        after=render(patched,handle)
        if before!=after:
            import difflib
            (ROOT/f'artifacts/reduction-compat-{label}.diff').write_text(''.join(
                difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='pristine',tofile='patched')))
        assert before==after,label
        checks.append(dict(kernel=label,source_identical=True))
    for label,handle in (('partial',groupnorm(4,2,77)[0]),):
        before=render(module,handle)
        after=render(patched,handle)
        if label=='partial':
            assert before!=after,label
        stores=[node for node in ast.walk(ast.parse(after)) if isinstance(node,ast.Call)
                and isinstance(node.func,ast.Attribute) and node.func.attr=='store']
        assert stores
        for store in stores:
            mask=next(item.value for item in store.keywords if item.arg=='mask')
            assert not any(isinstance(node,ast.Name) and node.id in ('mask','offsets') for node in ast.walk(mask))
        checks.append(dict(kernel=label,scalar_store_mask=True,source_changed=before!=after))
    report=dict(passed=True,checks=checks,device_execution_pending=True)
    (ROOT/'artifacts/reduction-store-mask-check.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
