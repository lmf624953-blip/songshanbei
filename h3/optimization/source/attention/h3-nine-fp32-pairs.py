"""Screen strict FP32 multiply pairing in the AMD LLVM lowering stage."""

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path


VALUE = r"%o?\d+"
MULTIPLY = re.compile(rf"^  ({VALUE}) = fmul float ({VALUE}), ({VALUE})(, !dbg !\d+)?$", re.M)
GROUP = re.compile(rf"(?:^  {VALUE} = fmul float {VALUE}, {VALUE}(?:, !dbg !\d+)?\n){{8,}}", re.M)


def pair_multiplies(source, preserve_fusion=False):
    pairs = 0
    fused_operands = set()
    if preserve_fusion:
        for line in source.splitlines():
            if re.search(r" = f(?:add|sub)\b", line):
                fused_operands.update(re.findall(VALUE, line.split(" = ", 1)[1]))

    def combine(group):
        nonlocal pairs
        rows = list(MULTIPLY.finditer(group[0]))
        if len(rows) != len(group[0].splitlines()):
            raise ValueError("Unexpected fmul group")
        output = []
        for i in range(0, len(rows) - 1, 2):
            first, second = rows[i:i + 2]
            if (first[1] in (second[2], second[3]) or first[4] != second[4]
                    or first[1] in fused_operands or second[1] in fused_operands):
                output.extend((first[0], second[0]))
                continue
            prefix = f"%nt_fmul_pair_{pairs}"
            a, b, mul = f"{prefix}_a", f"{prefix}_b", f"{prefix}_mul"
            output.extend((f"  {a}0 = insertelement <2 x float> poison, float {first[2]}, i32 0",
                           f"  {a} = insertelement <2 x float> {a}0, float {second[2]}, i32 1",
                           f"  {b}0 = insertelement <2 x float> poison, float {first[3]}, i32 0",
                           f"  {b} = insertelement <2 x float> {b}0, float {second[3]}, i32 1",
                           f"  {mul} = fmul <2 x float> {a}, {b}{first[4] or ''}",
                           f"  {first[1]} = extractelement <2 x float> {mul}, i32 0",
                           f"  {second[1]} = extractelement <2 x float> {mul}, i32 1"))
            pairs += 1
        if len(rows) % 2:
            output.append(rows[-1][0])
        return "\n".join(output) + "\n"

    result = GROUP.sub(combine, source)
    if not pairs:
        raise ValueError("No independent FP32 multiply pairs found")
    return result, pairs


def build(reference, output, mode, dpp_pass):
    import triton
    import runpy
    from songshan_h3.compiler_compat import configure_hygon_compiler
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget

    reference_metadata = json.loads((reference / "dense-attention-aot-build.json").read_text())
    if (reference_metadata["query_block"], reference_metadata["key_block"], reference_metadata["warps"]) != (128, 32, 4):
        raise ValueError("The screen expects the standard Q128/K32 attention")
    configure_hygon_compiler()
    output.mkdir()
    source = reference / "dense-attention-packed-pv-swizzle.ttgir"
    make_llir = HIPBackend.make_llir
    pairs = 0
    reductions = {}
    transform = runpy.run_path(str(dpp_pass))["transform"] if dpp_pass else None

    def lower_with_pairs(module, metadata, options):
        nonlocal pairs
        original = str(make_llir(module, metadata, options))
        if transform:
            original, counts = transform(original, "rotate", "original", "both", False)
            reductions.update(counts)
        if mode == "control":
            result = str(original)
        else:
            result, pairs = pair_multiplies(str(original), preserve_fusion=mode == "preserve-fusion")
        (output / "dense-attention-packed.llir").write_text(result, encoding="utf-8")
        return result

    HIPBackend.make_llir = staticmethod(lower_with_pairs)
    try:
        compiled = triton.compile(str(source), target=GPUTarget("hip", "gfx936", 64),
                                  options=dict(num_warps=4, num_stages=1, kpack=2))
    finally:
        HIPBackend.make_llir = staticmethod(make_llir)
    if compiled.metadata.shared != reference_metadata["packed_strides"]["shared"]:
        raise ValueError("Packed attention shared-memory requirement changed")
    image, assembly = compiled.asm["hsaco"], compiled.asm["amdgcn"]
    count = len(re.findall(r"^\s*v_pk_mul_f32\b", assembly, flags=re.M))
    for name in ("dense-attention-aot.so", "dense-attention-aot.hsaco", "dense-attention-fallback.hsaco"):
        shutil.copy2(reference / name, output / name)
    (output / "dense-attention-packed.amdgcn").write_text(assembly, encoding="utf-8")
    (output / "dense-attention-packed.hsaco").write_bytes(image)
    reference_metadata["packed_strides"]["hsaco_sha256"] = hashlib.sha256(image).hexdigest()
    reference_metadata["experiment"] = dict(mode=mode, llvm_fp32_pairs=pairs, native_packed_multiply=count,
                                            amd_llvm_reductions=reductions,
                                            source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (output / "dense-attention-aot-build.json").write_text(json.dumps(reference_metadata, indent=2) + "\n")
    print(json.dumps(reference_metadata["experiment"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--mode", choices=("control", "pairs", "preserve-fusion"), default="pairs")
    parser.add_argument("--dpp-pass", type=Path)
    args = parser.parse_args()
    build(args.reference, args.output, args.mode, args.dpp_pass)
