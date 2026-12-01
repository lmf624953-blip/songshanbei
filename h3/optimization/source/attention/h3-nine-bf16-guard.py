"""Lower a wave-uniform guard for the full-tile BF16 conversion group."""

import re


CAST = re.compile(
    r"  (?P<bits>%o\d+) = bitcast float (?P<value>%o\d+) to i32, !dbg !65\n"
    r"  (?P<nan>%o\d+) = fcmp uno float (?P=value), 0\.000000e\+00, !dbg !65\n"
    r"(?P<rounding>(?:  %o\d+ = [^\n]+\n){7})"
    r"  (?P<result>%o\d+) = select i1 (?P=nan), bfloat 0xR7FFF, bfloat (?P<rounded>%o\d+), !dbg !65\n"
)


def guard_full_tile(source):
    casts = list(CAST.finditer(source))
    if len(casts) != 16 or any(a.end() != b.start() for a, b in zip(casts, casts[1:])):
        raise ValueError("Expected the original contiguous group of 16 probability conversions")
    begin, end = casts[0].start(), casts[-1].end()
    original_block = re.findall(r"^([\w.]+):", source[:begin], re.M)[-1]
    if original_block not in {"o508", "o605", "nt_value_join", "nt_unit_scale_done"}:
        raise ValueError("Unexpected probability conversion block")
    leading, original, merge = [], [], []
    for cast in casts:
        if not cast["rounding"].splitlines()[-1].startswith(f'  {cast["rounded"]} = bitcast i16 '):
            raise ValueError("Unexpected rounding result")
        leading.append(cast[0].splitlines()[0] + "\n" + cast["rounding"])
        original.append(cast[0].splitlines()[1] + "\n"
                        + cast[0].splitlines()[-1].replace(cast["result"] + " =", cast["result"] + ".checked =") + "\n")
        merge.append(f'  {cast["result"]} = phi bfloat [ {cast["rounded"]}, %{original_block} ], '
                     f'[ {cast["result"]}.checked, %nt_bf16_check ]\n')

    values = [cast["bits"] for cast in casts]
    level = 0
    while len(values) > 1:
        updated = []
        for index in range(0, len(values), 2):
            name = f"%nt_bf16_or_{level}_{index // 2}"
            leading.append(f"  {name} = or i32 {values[index]}, {values[index + 1]}\n")
            updated.append(name)
        values = updated
        level += 1
    # Any NaN has bit 30 set. The extra exceptional encodings take the same
    # checked path. Bounded probabilities keep this bit clear.
    leading.extend((f"  %nt_bf16_high_exponent = and i32 {values[0]}, 1073741824\n",
                    "  %nt_bf16_check_lane = icmp ne i32 %nt_bf16_high_exponent, 0\n",
                    "  %nt_bf16_check_wave = call i64 @llvm.amdgcn.ballot.i64(i1 %nt_bf16_check_lane)\n",
                    "  %nt_bf16_check_any = icmp ne i64 %nt_bf16_check_wave, 0\n",
                    "  br i1 %nt_bf16_check_any, label %nt_bf16_check, label %nt_bf16_join\n\n"))
    suffix = re.sub(rf"(,\s*)%{original_block}(\s*\])", r"\1%nt_bf16_join\2", source[end:])
    result = (source[:begin] + "".join(leading) + "nt_bf16_check:\n" + "".join(original)
              + "  br label %nt_bf16_join\n\nnt_bf16_join:\n" + "".join(merge) + suffix)
    if "declare i64 @llvm.amdgcn.ballot.i64" not in result:
        result += "\ndeclare i64 @llvm.amdgcn.ballot.i64(i1)\n"
    return result
