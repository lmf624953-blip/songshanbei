"""Select gfx936 DPP arithmetic for the verified NineToothed softmax tree."""

import re
from collections import Counter


UPDATE = re.compile(
    r"  (%o\d+) = tail call i32 @llvm\.amdgcn\.update\.dpp\.i32\("
    r"i32 (%o\d+), i32 (%o\d+), i32 (\d+), i32 15, i32 (\d+), i1 false\), !dbg !(\d+)"
)
CONTROLS = {296: "row_ror:8", 78: "quad_perm:[2,3,0,1]", 177: "quad_perm:[1,0,3,2]"}
STAGES = {58: "max", 89: "max", 72: "sum", 107: "sum"}


def fuse_dpp(source):
    lines = source.splitlines()
    counts = Counter()
    for index in reversed(range(1, len(lines) - 2)):
        exchange = UPDATE.fullmatch(lines[index])
        if not exchange:
            continue
        control = int(exchange[4])
        if control not in (*CONTROLS, 260):
            continue
        stage = STAGES[int(exchange[6])]
        start = index - 1
        if control == 260:
            first = UPDATE.fullmatch(lines[start])
            if (not first or first[1] != exchange[2] or first[2] != first[3]
                    or first[3] != exchange[3] or (first[4], first[5], exchange[5]) != ("276", "10", "5")):
                raise ValueError("Unexpected masked XOR4 exchange")
            start -= 1
        elif exchange[2] != exchange[3] or exchange[5] != "15":
            raise ValueError("Unexpected full-bank DPP exchange")

        base = re.fullmatch(rf"  {exchange[3]} = bitcast float (%o\d+) to i32, !dbg !\d+", lines[start])
        moved = re.fullmatch(rf"  (%o\d+) = bitcast i32 {exchange[1]} to float, !dbg !\d+", lines[index + 1])
        if not base or not moved:
            raise ValueError("Unexpected DPP operands")
        if stage == "max":
            operation = rf"tail call float @llvm\.maxnum\.f32\(float {base[1]}, float {moved[1]}\)"
            opcode = "v_max_f32_dpp"
        else:
            operation = rf"fadd float {base[1]}, {moved[1]}"
            opcode = "v_add_f32_dpp"
        result = re.fullmatch(rf"  (%o\d+) = {operation}, (!dbg !\d+)", lines[index + 2])
        if not result:
            raise ValueError("Unexpected DPP arithmetic")

        # The register allocator cannot see the inline DPP hazards.
        constraints = "=v,v"
        if control == 260:
            instruction = (rf"s_nop 1\0A\09{opcode} $0, $1, $1 row_shr:4 row_mask:0xf bank_mask:0xa"
                           rf"\0A\09s_nop 1\0A\09{opcode} $0, $1, $1 row_shl:4 row_mask:0xf bank_mask:0x5")
            constraints = "=&v,v"
        else:
            instruction = rf"s_nop 1\0A\09{opcode} $0, $1, $1 {CONTROLS[control]} row_mask:0xf bank_mask:0xf"
        if control != 177:
            instruction += r"\0A\09s_nop 1"
        lines[start:index + 3] = [
            f'  {result[1]} = call float asm sideeffect "{instruction}", "{constraints}"(float {base[1]}), {result[2]}'
        ]
        counts[stage, control] += 1

    expected = {(stage, control): 16 for stage in ("max", "sum") for control in (*CONTROLS, 260)}
    if counts != expected:
        raise ValueError(f"Unexpected DPP reduction coverage: {counts}")
    return "\n".join(lines) + "\n"
