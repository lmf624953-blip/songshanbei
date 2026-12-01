"""Group independent matrix products by their shared-memory operand loads."""

import re


FENCE = "  call void @llvm.amdgcn.sched.barrier(i32 0)\n"
MMAC = re.compile(
    r"  (%o\d+) = tail call <4 x float> @llvm\.amdgcn\.mmac\.f32\.16x16x16bf16"
    r"\(<4 x i16> (%o\d+), <4 x i16> %o\d+, <4 x float> (%o\d+|zeroinitializer)\), !dbg !\d+\n"
)


def group_products(source, start, end, operand_groups, batch):
    begin = source.index(start)
    stop = source.index(end, begin)
    lines = source[begin:stop].splitlines(keepends=True)
    inputs, results = [], []
    pending, issued = [], set()
    groups = [[] for _ in range(max(operand_groups.values()) // batch + 1)]
    for line in lines:
        operation = MMAC.fullmatch(line)
        if operation:
            pending.append(operation)
        elif " = extractelement <4 x float>" in line:
            results.append(line)
        elif " = insertelement <4 x float>" in line:
            inputs.append(line)
        else:
            raise ValueError(f"Unexpected instruction in matrix product: {line.rstrip()}")
    if len(pending) != 32:
        raise ValueError("Unexpected number of matrix products")
    for operation in pending:
        destination, operand, accumulator = operation.groups()
        groups[operand_groups[operand] // batch].append(operation)
        issued.add(destination)
    ordered = set()
    for group in groups:
        for operation in group:
            if operation[3] in issued and operation[3] not in ordered:
                raise ValueError("Matrix schedule would reorder dependent additions")
            ordered.add(operation[1])
    scheduled = FENCE + FENCE.join("".join(item[0] for item in group) for group in groups)
    return source[:begin] + "".join(inputs) + scheduled + "".join(results) + source[stop:]


def schedule_matrix_products(source, mode):
    if mode in {"qk", "both"}:
        operand_groups = {f"%o{615 + step + 8 * half}": (step & ~1) + half
                          for half in range(2) for step in range(8)}
        source = group_products(source, "  %o631 = tail call", "  %o679 = fmul", operand_groups, 2)
    if mode in {"pv", "both"}:
        operand_groups = {f"%o{1202 + index}": index for index in range(16)}
        source = group_products(source, "  %o1230 = insertelement", "  %o1390 = fmul", operand_groups, 4)
    return source + "\ndeclare void @llvm.amdgcn.sched.barrier(i32 immarg)\n"
