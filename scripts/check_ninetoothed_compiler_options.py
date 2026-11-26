#!/usr/bin/env python3
"""Check unchanged default emission and validated Hygon compiler option flow."""
import ast
from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import ninetoothed
from ninetoothed.compiler import DEFAULT_COMPILER, CompileRequest
from songshan_h3.attention_variants import arrangement
from songshan_h3.attention_kernel import application, definition

original = Path(os.environ['SONGSHAN_STORAGE'])/'sources/ninetoothed/src/ninetoothed/backends/emitters/triton.py'
name = 'ninetoothed.backends.emitters._h3_original_triton'
spec = importlib.util.spec_from_file_location(name,original)
module = importlib.util.module_from_spec(spec)
sys.modules[name] = module
spec.loader.exec_module(module)
checks = []
for dimension in (64,128):
    arguments = dict(arrangement=partial(arrangement,block_m=64,block_n=64,head_tile=128),
                     application=application,
                     tensors=definition(head_dim=dimension,dtype=ninetoothed.bfloat16)[2],
                     backend='triton',platform='hygon-bw1000',num_warps=4,num_stages=1,
                     max_num_configs=1,kernel_name=f'h3_compat_default_{dimension}')
    compiled = DEFAULT_COMPILER.compile(CompileRequest(**arguments))
    before = module.emit(compiled.kernel)
    assert before.primary_source == compiled.artifact.primary_source
    options = dict(waves_per_eu=2,matrix_instr_nonkdim=32,kpack=2,schedule_hint='attention',
                   enable_fp_fusion=False)
    tuned = DEFAULT_COMPILER.compile(CompileRequest(**arguments,backend_options=options))
    tree=ast.parse(tuned.artifact.primary_source)
    calls=[node for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Subscript)]
    passed={item.arg:ast.literal_eval(item.value) for item in calls[0].keywords if item.arg in options}
    assert passed == options,passed
    checks.append(dict(head_dim=dimension,default_source_identical=True,forwarded_options=passed))
for invalid in (dict(waves_per_eu=True),dict(waves_per_eu=-1),dict(matrix_instr_nonkdim=7),
                dict(kpack=3),dict(schedule_hint='invalid'),dict(unknown_option=1),
                dict(enable_fp_fusion=0),dict(enable_fp_fusion='false')):
    try:
        DEFAULT_COMPILER.compile(CompileRequest(**arguments,backend_options=invalid))
    except (TypeError,ValueError):
        pass
    else:
        raise AssertionError(f'Invalid compiler options accepted: {invalid}')
report=dict(passed=True,checks=checks,invalid_option_cases_rejected=8,
            ninetoothed_source=ninetoothed.__file__,device_execution_pending=True)
(ROOT/'artifacts/ninetoothed-compiler-options-check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
