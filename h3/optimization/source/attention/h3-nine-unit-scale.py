"""Skip unit rescaling with a wave-uniform AMD LLVM branch."""

import re


def skip_unit_scale(source):
    begin = source.index("  %nt_fmul_pair_0_a0 = ")
    end = source.index("  %o935 = fsub", begin)
    block = re.findall(r"^([\w.]+):", source[:begin], re.M)[-1]
    if block not in {"o508", "o605", "nt_value_join"} or '"denormal-fp-math-f32"="ieee"' not in source:
        raise ValueError("Unexpected complete-tile rescaling block")
    rescale = source[begin:end]
    original, merge = [], []
    for pair in range(32):
        prefix = f"%nt_fmul_pair_{pair}"
        inputs = re.findall(rf"^  {prefix}_a0? = insertelement <2 x float> [^,]+, float (%o\d+), i32 [01]$", rescale, re.M)
        outputs = re.findall(rf"^  (%o\d+) = extractelement <2 x float> {prefix}_mul, i32 [01]$", rescale, re.M)
        if len(inputs) != 2 or len(outputs) != 2:
            raise ValueError("Unexpected rescaling operand layout")
        for src, dst in zip(inputs, outputs, strict=True):
            rescale = rescale.replace(f"  {dst} =", f"  {dst}.scaled =")
            merge.append(f"  {dst} = phi float [ {src}, %{block} ], [ {dst}.scaled, %nt_unit_scale_slow ]\n")

    original.extend(f"  %nt_alpha_diff_{i} = fcmp une float %o{863 + i}, 1.000000e+00\n" for i in range(8))
    lane = "%nt_alpha_diff_0"
    for i in range(1, 8):
        flag = f"%nt_alpha_any_{i}"
        original.append(f"  {flag} = or i1 {lane}, %nt_alpha_diff_{i}\n")
        lane = flag
    original.extend((f"  %nt_alpha_wave = call i64 @llvm.amdgcn.ballot.i64(i1 {lane})\n",
                     "  %nt_alpha_scale = icmp ne i64 %nt_alpha_wave, 0\n",
                     "  br i1 %nt_alpha_scale, label %nt_unit_scale_slow, label %nt_unit_scale_done\n\n"))
    suffix = re.sub(rf"(,\s*)%{block}(\s*\])", r"\1%nt_unit_scale_done\2", source[end:])
    lowered = (source[:begin] + "".join(original) + "nt_unit_scale_slow:\n" + rescale
               + "  br label %nt_unit_scale_done\n\nnt_unit_scale_done:\n" + "".join(merge) + suffix)
    if "declare i64 @llvm.amdgcn.ballot.i64" not in lowered:
        lowered += "\ndeclare i64 @llvm.amdgcn.ballot.i64(i1)\n"
    return lowered
