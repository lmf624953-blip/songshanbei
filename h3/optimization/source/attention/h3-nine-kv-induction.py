"""Express complete-block K and V offsets as LLVM induction variables."""

import re


def carry_kv_offsets(source):
    loop_index = "  %o589 = phi i32 [ 0, %.lr.ph ], [ %o1558, %o1148 ]\n"
    loop_latch = "  %o1558 = add nuw nsw i32 %o589, 1, !dbg !42\n"
    if source.count(loop_index) != 1 or source.count(loop_latch) != 1:
        raise ValueError("Unexpected complete-block attention loop")

    for name, result, stride, location in (("key", "%o594", 28672, "!50"),
                                            ("value", "%o1127", 86016, "!66")):
        old = f"  {result} = mul i32 %o589, {stride}, !dbg {location}\n"
        if source.count(old) != 1:
            raise ValueError(f"Unexpected {name} offset")
        new = f"%nt_{name}_offset"
        phi = f"  {new} = phi i32 [ 0, %.lr.ph ], [ {new}.next, %o1148 ]\n"
        advance = f"  {new}.next = add i32 {new}, {stride}\n"
        source = source.replace(loop_index, phi + loop_index)
        source = source.replace(loop_latch, advance + loop_latch)
        source = source.replace(old, "")
        source, uses = re.subn(rf"{result}(?![\w.])", new, source)
        if uses != 1:
            raise ValueError(f"Untranslated use of {name} offset")
    return source


def joint_complete_block_loads(source, early_value):
    key_begin = source.index("  br i1 %.reass, label %o598, label %o601, !dbg !51\n")
    key_end = source.index('  fence syncscope("workgroup") release, !dbg !51\n', key_begin)
    value_begin = source.index("  %o1127 = mul i32 %o589, 86016, !dbg !66\n")
    value_end = source.index('  fence syncscope("workgroup") release, !dbg !65\n', value_begin)

    old_key, old_value = source[key_begin:key_end], source[value_begin:value_end]
    definitions = re.compile(r"^  (%o\d+) = (?:getelementptr|load) [^\n]+\n", re.M)
    key_reads = list(definitions.finditer(old_key))
    value_reads = list(definitions.finditer(old_value[old_value.index("\no1133:"):]))
    if [m[1] for m in key_reads] != ["%o599", "%o600", "%o604"]:
        raise ValueError("Unexpected full-block K reads")
    if [m[1] for m in value_reads] != ["%o1134", "%o1135", "%o1139", "%o1143", "%o1147"]:
        raise ValueError("Unexpected full-block V reads")
    value_offsets = old_value[:old_value.index("  br i1 %.reass,")]
    value_phis = {1137: 1135, 1141: 1139, 1145: 1143, 1149: 1147}

    def phi(number, loaded, width, active, skipped):
        return f"  %o{number} = phi <{width} x bfloat> [ %o{loaded}, %{active} ], [ zeroinitializer, %{skipped} ]\n"

    reads = "".join(m[0] for m in key_reads)
    phis = phi(602, 600, 8, "o598", "o508") + phi(606, 604, 8, "o598", "o508")
    opening = ""
    if early_value:
        opening = value_offsets
        reads += "".join(m[0] for m in value_reads)
        phis += "".join(phi(out, value, 4, "o598", "o508") for out, value in value_phis.items())
        value = "  br label %o1148\n\no1148:\n"
    else:
        value = (value_offsets + "  br i1 %.reass, label %o1133, label %o1148\n\no1133:\n"
                 + "".join(m[0] for m in value_reads) + "  br label %o1148\n\no1148:\n"
                 + "".join(phi(out, loaded, 4, "o1133", "o605") for out, loaded in value_phis.items()))
    key = (opening + "  br i1 %.reass, label %o598, label %o605\n\no598:\n"
           + reads + "  br label %o605\n\no605:\n" + phis)
    return source[:key_begin] + key + source[key_end:value_begin] + value + source[value_end:]
