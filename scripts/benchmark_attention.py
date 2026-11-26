#!/usr/bin/env python3
"""Compare NineToothed variants on representative H3 shapes and math oracles."""
import argparse
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from songshan_h3.attention_kernel import kernel
from songshan_h3.attention_variants import make_variant


def run_case(function, shape, repeats):
    torch.manual_seed(42)
    batch, nq, nk, hq, hk, dimension, causal = shape
    q = torch.randn(batch, nq, hq, dimension, device='cuda', dtype=torch.bfloat16).permute(0, 2, 1, 3)
    k = torch.randn(batch, nk, hk, dimension, device='cuda', dtype=torch.bfloat16).permute(0, 2, 1, 3)
    v = torch.randn_like(k)
    output = torch.empty_like(q)
    scale = dimension ** -0.5
    function(q, k, v, causal, scale, output)
    torch.cuda.synchronize()
    indices = torch.linspace(0, nq-1, min(nq, 16), device='cuda').long().unique()
    mask = (indices[:, None] + nk - nq >= torch.arange(nk, device='cuda')[None, :]) if causal else None
    with sdpa_kernel(SDPBackend.MATH):
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.index_select(-2, indices), k, v, attn_mask=mask, scale=scale, enable_gqa=hq != hk)
    actual = output.index_select(-2, indices)
    torch.testing.assert_close(actual, expected, rtol=0.04, atol=0.03)
    error = float(torch.linalg.vector_norm(actual.float()-expected.float()) /
                  torch.linalg.vector_norm(expected.float()).clamp_min(1e-12))
    if not error < 0.02:
        raise ValueError(f'Attention relative L2 error exceeds 0.02: {error}')
    if not bool(torch.isfinite(output).all()):
        raise ValueError('Nonfinite attention output')
    for _ in range(2):
        function(q, k, v, causal, scale, output)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        function(q, k, v, causal, scale, output)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return dict(shape=list(shape), milliseconds=statistics.median(samples),
                timing_samples_ms=samples, sampled_relative_l2_error=error,
                sampled_max_abs_error=float((actual.float()-expected.float()).abs().max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shape', choices=('main', 'vision', 'text', 'vae', 'all'), default='main')
    parser.add_argument('--repeats', type=int, default=7)
    parser.add_argument('--suite', choices=('initial', 'expanded', 'compiler', 'specialized','causal'), default='initial')
    args = parser.parse_args()
    torch.manual_seed(42)
    from triton.runtime import driver
    driver.active.get_current_target()
    shapes = dict(main=(1, 40653, 40653, 7, 7, 128, False),
                  vision=(1, 2040, 2040, 2, 2, 72, False),
                  text=(1, 3072, 3072, 5, 1, 128, True),
                  vae=(2, 4096, 4096, 4, 4, 64, False))
    selected = shapes if args.shape == 'all' else {args.shape: shapes[args.shape]}
    configurations = [dict(name='restored_baseline')]
    for block_m, block_n, warps, stages in (
            (64,64,4,1), (128,64,4,1), (64,128,4,1), (128,128,4,1),
            (32,64,4,1), (64,32,4,1), (64,64,8,1), (128,64,8,1),
            (64,128,8,1), (128,128,8,1), (128,64,4,2), (64,128,4,2)):
        configurations.append(dict(block_m=block_m, block_n=block_n,
                                   num_warps=warps, num_stages=stages))
    configurations.extend([
        dict(block_m=64,block_n=64,num_warps=4,num_stages=1,score_scaling=True),
        dict(block_m=128,block_n=64,num_warps=4,num_stages=1,score_scaling=True),
        dict(block_m=64,block_n=64,num_warps=4,num_stages=1,compact_head=True)])
    if args.suite == 'expanded':
        configurations = [dict(name='restored_baseline')]
        for block_m,block_n,warps,stages in (
                (64,64,4,1), (64,64,2,1), (64,64,1,1),
                (64,64,4,2), (64,64,4,3), (64,64,2,2),
                (32,128,4,1), (32,128,2,1), (32,64,2,1),
                (64,128,2,1), (128,64,2,1), (128,32,4,1), (256,32,8,1)):
            configurations.append(dict(block_m=block_m,block_n=block_n,num_warps=warps,
                                       num_stages=stages,score_scaling=True))
    if args.suite == 'compiler':
        configurations = [dict(name='restored_baseline')]
        base = dict(block_m=64, block_n=64, num_warps=4, num_stages=1,
                    score_scaling=True)
        configurations.append(base)
        for options in (
                dict(waves_per_eu=1), dict(waves_per_eu=2), dict(waves_per_eu=3),
                dict(waves_per_eu=4), dict(waves_per_eu=8),
                dict(schedule_hint='attention'), dict(kpack=2), dict(kpack=4),
                dict(matrix_instr_nonkdim=16), dict(matrix_instr_nonkdim=32),
                dict(waves_per_eu=2, schedule_hint='attention'),
                dict(waves_per_eu=2, kpack=2),
                dict(matrix_instr_nonkdim=32, kpack=2),
                dict(matrix_instr_nonkdim=32, schedule_hint='attention')):
            configurations.append(dict(base, **options))
    if args.suite == 'specialized':
        configurations = [dict(name='restored_baseline')]
        for block_m,block_n,warps,stages,kpack in (
                (64,64,4,1,1),(64,64,4,1,2),(64,128,4,1,2),
                (128,64,4,1,2),(128,128,4,1,2),(64,64,4,2,2),
                (64,128,4,2,2),(128,64,8,1,2),(32,64,4,1,2)):
            configurations.append(dict(block_m=block_m,block_n=block_n,num_warps=warps,
                                       num_stages=stages,kpack=kpack,score_scaling=True,
                                       specialize_shape=True))
    if args.suite == 'causal':
        configurations=[dict(name='restored_baseline')]
        for bounded,ungroup,block_m,block_n,kpack in (
                (True,False,64,64,1),(False,True,64,64,1),
                (True,True,64,64,1),(True,True,64,64,2),
                (True,True,32,64,2),(True,True,64,32,2),
                (True,True,128,64,2)):
            configurations.append(dict(bounded_causal=bounded,ungroup_single_kv=ungroup,
                                       block_m=block_m,block_n=block_n,kpack=kpack))
    report = dict(device=str(torch.cuda.get_device_properties(0)), results=[],
                  suite=args.suite, slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  visible_devices=os.environ.get('HIP_VISIBLE_DEVICES'),
                  benchmark_kind='operator experiment; not end-to-end generation')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for label, shape in selected.items():
            for configuration in configurations:
                record = dict(workload=label, configuration=configuration, passed=False)
                try:
                    options = {k:v for k,v in configuration.items() if k != 'name'}
                    if options.get('specialize_shape'):
                        options['specialize_shape'] = shape
                    if options.get('ungroup_single_kv'):
                        if shape[4]!=1:
                            raise ValueError('Single-KV ungrouping requires exactly one KV head')
                        options['query_heads']=shape[3]
                    function = kernel() if configuration.get('name') else make_variant(shape[5], **options)
                    record.update(run_case(function, shape, args.repeats), passed=True)
                    print(label, configuration, record['milliseconds'], 'ms', flush=True)
                except Exception:
                    record['error'] = traceback.format_exc()
                    print(label, configuration, record['error'], flush=True)
                report['results'].append(record)
                args.output.write_text(json.dumps(report,indent=2)+'\n')
                torch.cuda.empty_cache()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
