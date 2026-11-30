"""Build Q128/K32 attention with an equivalent AMD LLVM lane shuffle."""

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import sys


STANDARD_LOCATION = re.compile(r'loc\("([^"]*/triton/language/standard\.py)":')
# This spelling is part of the repository's existing layout guard digest.
REFERENCE_STANDARD_LOCATION = ("/public/home/acvduipmem/xsh/songshanbei/runtime/.venv/"
                               "lib/python3.11/site-packages/triton/language/standard.py")

PROBABILITY_SUB = re.compile(r"(  %o(?:93[5-9]|94\d|950) = )fsub float (%o\d+), (%o\d+)(, !dbg !63)")


def preserve_probability_rounding(source):
    """Keep the original separately rounded score multiplication and subtraction."""
    lowered, count = PROBABILITY_SUB.subn(
        r'\1call float @llvm.experimental.constrained.fsub.f32(float \2, float \3, '
        r'metadata !"round.tonearest", metadata !"fpexcept.ignore")\4', source)
    if count != 16:
        raise ValueError(f"Unexpected number of complete-tile probability subtractions: {count}")
    return lowered + "\ndeclare float @llvm.experimental.constrained.fsub.f32(float, float, metadata, metadata)\n"


def interleave_row_sum(source):
    """Fuse and retire each online-softmax row sum as its reduction completes."""
    for lane in range(8):
        product, previous, scale = 1390 + lane, 509 + lane, 863 + lane
        reduced, output = 1423 + 18 * lane, 1550 + lane
        mul = f"  %o{product} = fmul float %o{previous}, %o{scale}, !dbg !69\n"
        add = f"  %o{output} = fadd float %o{product}, %o{reduced}, !dbg !73\n"
        reducer = re.search(rf"^  %o{reduced} = fadd float [^\n]+\n", source, re.M)
        if not reducer or source.count(mul) != 1 or source.count(add) != 1:
            raise ValueError("Unexpected online-softmax row sum")
        fma = (f"  %o{output} = call float @llvm.fma.f32("
               f"float %o{previous}, float %o{scale}, float %o{reduced}), !dbg !73\n")
        source = source.replace(mul, "").replace(add, "").replace(reducer[0], reducer[0] + fma)
    return source + "\n" + "declare float @llvm.fma.f32(float, float, float)\n"


def build(project, output, guard_bf16=False, carry_kv=False, joint_loads=None, unit_scale=False,
          direct_tiles=None, preserve_rounding=False, early_row_sum=False, dpp_combine=False, matrix_schedule=None,
          dpp_width=None, skip_value_fence=False, specialize_prefetch_grid=False, stagger_value_wait=False):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    from triton.backends.amd.compiler import HIPBackend

    adaln = project / "optimization/adaln"
    sys.path.insert(0, str(adaln))
    import attention_codegen

    configure_hygon_compiler()
    transform_path = (project / "optimization/dcu-kernel-autotune/candidates/pv-v-lds-layout"
                      / "build-softmax-xor.py")
    transform = runpy.run_path(str(transform_path))["transform"]
    fuse_dpp = (runpy.run_path(str(Path(__file__).with_name("h3-nine-dpp-arithmetic.py")))["fuse_dpp"]
                if dpp_width else None)
    bundle_dpp = (runpy.run_path(str(transform_path.with_name("build-softmax-dpp-arithmetic.py")))["bundle_reductions"]
                  if dpp_width else None)
    pair_multiplies = runpy.run_path(str(Path(__file__).with_name("h3-nine-fp32-pairs.py")))["pair_multiplies"]
    guard_full_tile = (runpy.run_path(str(Path(__file__).with_name("h3-nine-bf16-guard.py")))["guard_full_tile"]
                       if guard_bf16 else None)
    carry_kv_offsets = (runpy.run_path(str(Path(__file__).with_name("h3-nine-kv-induction.py")))["carry_kv_offsets"]
                        if carry_kv else None)
    joint_complete_block_loads = (runpy.run_path(str(Path(__file__).with_name("h3-nine-kv-induction.py")))
                                  ["joint_complete_block_loads"] if joint_loads else None)
    skip_unit_scale = (runpy.run_path(str(Path(__file__).with_name("h3-nine-unit-scale.py")))["skip_unit_scale"]
                       if unit_scale else None)
    tile_passes = (runpy.run_path(str(Path(__file__).with_name("h3-nine-direct-lds.py")))
                   if direct_tiles else {})
    schedule_matrix_products = (runpy.run_path(str(Path(__file__).with_name("h3-nine-mmac-schedule.py")))
                                ["schedule_matrix_products"] if matrix_schedule else None)
    swizzle = attention_codegen.swizzle_attention_pv
    counts = {}
    pairs = 0

    def swizzle_with_llvm_reduction(compiled, image_name, target, options, **kwargs):
        cached_ir = compiled.asm["ttgir"]
        if kwargs.get("coalesce_value"):
            # The repository layout guard hashes source locations as well as operations.
            compiled.asm["ttgir"] = STANDARD_LOCATION.sub(
                lambda match: match[0].replace(match[1], REFERENCE_STANDARD_LOCATION), cached_ir)
        packed = kwargs.get("packed_strides")
        make_llir = HIPBackend.make_llir
        make_amdgcn = HIPBackend.make_amdgcn

        def lower_with_reduction(module, metadata, options):
            nonlocal pairs
            original = str(make_llir(module, metadata, options))
            try:
                candidate, modified = transform(original, "rotate", "original", "both", dpp_combine)
            except ValueError:
                image_name.with_suffix(".input.llir").write_text(original, encoding="utf-8")
                raise
            if counts:
                raise RuntimeError("Expected one packed LLVM lowering")
            counts.update(modified)
            candidate, pairs = pair_multiplies(candidate, preserve_fusion=True)
            if carry_kv_offsets:
                candidate = carry_kv_offsets(candidate)
            if joint_complete_block_loads:
                candidate = joint_complete_block_loads(candidate, early_value=joint_loads == "early-value")
            if direct_tiles:
                include_value = direct_tiles != "key"
                candidate = tile_passes["lower_tiles"](candidate, include_value=include_value)
                if include_value:
                    if metadata["shared"] != 8192:
                        raise ValueError("Unexpected packed-attention LDS size")
                    metadata["shared"] = 16384
                if direct_tiles == "prefetch":
                    candidate = tile_passes["prefetch_tiles"](
                        candidate, skip_value_fence=skip_value_fence, specialize_grid=specialize_prefetch_grid,
                        stagger_value_wait=stagger_value_wait)
            if skip_unit_scale:
                candidate = skip_unit_scale(candidate)
            if preserve_rounding:
                candidate = preserve_probability_rounding(candidate)
            if schedule_matrix_products:
                candidate = schedule_matrix_products(candidate, matrix_schedule)
            if early_row_sum:
                candidate = interleave_row_sum(candidate)
            if fuse_dpp:
                candidate, _ = bundle_dpp(fuse_dpp(candidate), "both", dpp_width)
            return guard_full_tile(candidate) if guard_full_tile else candidate

        def lower_with_dpp_combine(source, metadata, options):
            from triton._C.libtriton import amd, llvm

            (metadata["name"],) = re.findall(r"define amdgpu_kernel void @(\w+)\(", source)
            if os.environ.get("DPA4_TRITON_LLVM17_COMPAT") == "1":
                source = re.sub(r"(getelementptr(?: inbounds)?) (?:nuw|nusw)\b", r"\1", source)
            flags = ["amdgpu-dpp-combine"]
            if options.schedule_hint == "attention":
                flags.append("sink-insts-to-avoid-spills")
            return llvm.translate_to_asm(source, amd.TARGET_TRIPLE, options.arch, "", flags,
                                         options.enable_fp_fusion, False)

        if packed:
            HIPBackend.make_llir = staticmethod(lower_with_reduction)
            if dpp_combine:
                HIPBackend.make_amdgcn = staticmethod(lower_with_dpp_combine)
        try:
            return swizzle(compiled, image_name, target, options, **kwargs)
        except RuntimeError:
            image_name.with_suffix(".input.ttgir").write_text(cached_ir, encoding="utf-8")
            raise
        finally:
            compiled.asm["ttgir"] = cached_ir
            if packed:
                HIPBackend.make_llir = staticmethod(make_llir)
                if dpp_combine:
                    HIPBackend.make_amdgcn = staticmethod(make_amdgcn)

    entry = adaln / "build-attention-aot.py"
    old_args = sys.argv
    sys.argv = [str(entry), str(output), "--query-block", "128", "--key-block", "32", "--warps", "4",
                "--kpack", "2", "--fp32-scale", "--aligned-strides", "--optimize-long-attention",
                "--split-kv-tail", "--elide-full-kv-load-mask", "--guarded-buffer-ops",
                "--coalesce-pv-value", "--direct-attention-query", "--packed-attention-strides"]
    os.environ["H3_AOT_SAVE_IR"] = "1"
    attention_codegen.swizzle_attention_pv = swizzle_with_llvm_reduction
    try:
        runpy.run_path(str(entry), run_name="__main__")
    finally:
        sys.argv = old_args
        attention_codegen.swizzle_attention_pv = swizzle
    expected = {"max_xor8": 16, "sum_xor8": 16}
    if dpp_combine:
        expected.update(max_quad_mov=32, sum_quad_mov=32)
    if counts != expected:
        raise RuntimeError(f"Unexpected LLVM reduction lowering counts: {counts}")
    if pairs != 72:
        raise RuntimeError(f"Unexpected LLVM FP32 multiply pair count: {pairs}")

    manifest = output / "dense-attention-aot-build.json"
    record = json.loads(manifest.read_text())
    record["codegen_passes"].extend(("amd_llvm_xor8_rotate", "amd_llvm_strict_fp32_pairs"))
    record["amd_llvm_xor8_rotate"] = counts
    record["amd_llvm_strict_fp32_pairs"] = pairs
    if guard_bf16:
        record["codegen_passes"].append("amd_llvm_full_tile_bf16_guard")
    if carry_kv:
        record["codegen_passes"].append("amd_llvm_full_tile_kv_offset_induction")
    if joint_loads:
        record["codegen_passes"].append("amd_llvm_full_tile_joint_loads")
        record["amd_llvm_full_tile_joint_loads"] = joint_loads
    if unit_scale:
        record["codegen_passes"].append("amd_llvm_wave_unit_rescale")
    if direct_tiles:
        record["codegen_passes"].append("amd_llvm_direct_lds_tiles")
        record["amd_llvm_direct_lds_tiles"] = direct_tiles
    if preserve_rounding:
        record["codegen_passes"].append("amd_llvm_separate_probability_rounding")
    if early_row_sum:
        record["codegen_passes"].append("amd_llvm_fused_row_sum")
    if dpp_combine:
        record["codegen_passes"].append("amd_llvm_dpp_combine")
    if matrix_schedule:
        record["codegen_passes"].append("amd_llvm_grouped_matrix_products")
        record["amd_llvm_grouped_matrix_products"] = matrix_schedule
    if dpp_width:
        record["codegen_passes"].append("amd_llvm_fused_dpp_arithmetic")
        record["amd_llvm_fused_dpp_width"] = dpp_width
    if skip_value_fence:
        record["codegen_passes"].append("amd_llvm_prefetched_value_fence_elision")
    if specialize_prefetch_grid:
        record["codegen_passes"].append("amd_llvm_packed_grid_prefetch")
    if stagger_value_wait:
        record["codegen_passes"].append("amd_llvm_staggered_prefetch_wait")
    manifest.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--guard-bf16", action="store_true")
    parser.add_argument("--carry-kv", action="store_true")
    parser.add_argument("--joint-loads", choices=("separate-kv", "early-value"))
    parser.add_argument("--unit-scale", action="store_true")
    parser.add_argument("--direct-tiles", choices=("key", "key-value", "prefetch"))
    parser.add_argument("--preserve-probability-rounding", action="store_true")
    parser.add_argument("--interleave-row-sum", action="store_true")
    parser.add_argument("--dpp-combine", action="store_true")
    parser.add_argument("--matrix-schedule", choices=("qk", "pv", "both"))
    parser.add_argument("--fused-dpp-width", type=int, choices=(1, 2, 4))
    parser.add_argument("--skip-prefetched-value-fence", action="store_true")
    parser.add_argument("--specialize-prefetch-grid", action="store_true")
    parser.add_argument("--stagger-value-wait", action="store_true")
    args = parser.parse_args()
    if args.joint_loads and (args.carry_kv or args.guard_bf16):
        parser.error("Screen joint loads independently of the other experimental passes")
    if args.dpp_combine and args.fused_dpp_width:
        parser.error("Choose either LLVM's DPP combiner or the explicit DPP lowering")
    if args.skip_prefetched_value_fence and args.direct_tiles != "prefetch":
        parser.error("Value fence elision requires pipelined K/V prefetch")
    if args.specialize_prefetch_grid and args.direct_tiles != "prefetch":
        parser.error("Packed grid specialization requires pipelined K/V prefetch")
    if args.stagger_value_wait and not (args.specialize_prefetch_grid and args.skip_prefetched_value_fence):
        parser.error("Staggered waits require the packed grid and the shortened value fence sequence")
    build(args.project.resolve(strict=True), args.output.resolve(), args.guard_bf16, args.carry_kv,
          args.joint_loads, args.unit_scale, args.direct_tiles, args.preserve_probability_rounding,
          args.interleave_row_sum, args.dpp_combine, args.matrix_schedule, args.fused_dpp_width,
          args.skip_prefetched_value_fence, args.specialize_prefetch_grid, args.stagger_value_wait)
