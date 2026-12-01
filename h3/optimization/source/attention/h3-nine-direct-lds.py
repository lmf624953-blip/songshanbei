"""Select AMD buffer-to-LDS intrinsics for complete attention tiles."""

import re


COPY = "llvm.amdgcn.raw.buffer.load.lds"
FENCE = '  fence syncscope("workgroup") release, !dbg !{0}\n' \
        '  tail call void @llvm.amdgcn.s.barrier(), !dbg !{0}\n' \
        '  fence syncscope("workgroup") acquire, !dbg !{0}\n'


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected complete-block instruction {old!r}")
    return source.replace(old, new)


def buffer_descriptor(prefix, base):
    return (f"  {prefix}.ptr = ptrtoint ptr addrspace(1) {base} to i64\n"
            f"  {prefix}.hi64 = lshr i64 {prefix}.ptr, 32\n"
            f"  {prefix}.lo = trunc i64 {prefix}.ptr to i32\n"
            f"  {prefix}.hi = trunc i64 {prefix}.hi64 to i32\n"
            f"  {prefix}.rsrc0 = insertelement <4 x i32> poison, i32 {prefix}.lo, i32 0\n"
            f"  {prefix}.rsrc1 = insertelement <4 x i32> {prefix}.rsrc0, i32 {prefix}.hi, i32 1\n"
            f"  {prefix}.rsrc2 = insertelement <4 x i32> {prefix}.rsrc1, i32 2147483647, i32 2\n"
            f"  {prefix}.rsrc = insertelement <4 x i32> {prefix}.rsrc2, i32 159744, i32 3\n")


def copy_parts(name, base, stride, lds_offset, *, wave_lds="%nt_wave_lds", key=False, offset="0", descriptor=None):
    prefix = f"%nt_{name}"
    index = (f"  {prefix}.row_bytes = mul i32 %o123, {stride}\n"
             f"  {prefix}.column = {'xor i32 %o26, %o123' if key else 'and i32 %o26, 15'}\n"
             f"  {prefix}.column_bytes = shl i32 {prefix}.column, 4\n"
             f"  {prefix}.offset = add i32 {prefix}.row_bytes, {prefix}.column_bytes\n"
             f"  {prefix}.offset2 = add i32 {prefix}.offset, {16 * stride}\n")
    setup = "" if descriptor else buffer_descriptor(prefix, base)
    descriptor = descriptor or f"{prefix}.rsrc"
    loads = []
    for suffix, displacement in (("", lds_offset), ("2", lds_offset + 4096)):
        loads.extend((f"  {prefix}.lds_bytes{suffix} = add i32 {wave_lds}, {displacement}\n",
                      f"  {prefix}.lds{suffix} = getelementptr i8, ptr addrspace(3) @global_smem, i32 {prefix}.lds_bytes{suffix}\n",
                      f"  call void @{COPY}(<4 x i32> {descriptor}, ptr addrspace(3) {prefix}.lds{suffix}, i32 16, "
                      f"i32 {prefix}.offset{suffix}, i32 {offset}, i32 0, i32 0)\n"))
    return index + setup + "".join(loads)


def lower_tiles(source, include_value):
    key_start = source.index("  br i1 %.reass, label %o598, label %o601, !dbg !51\n")
    k_store = ("  store <8 x bfloat> %o602, ptr addrspace(3) %o140, align 16, !dbg !51\n"
               "  store <8 x bfloat> %o606, ptr addrspace(3) %o141, align 16, !dbg !51\n")
    key_stop = source.index(k_store, key_start) + len(k_store)
    key_publish = (FENCE.format(51) + "  br i1 %.reass, label %nt_key_read, label %nt_key_clear\n\nnt_key_read:\n"
                   "  %nt_wave_lanes = and i32 %o20, 192\n"
                   "  %nt_wave_bytes = shl i32 %nt_wave_lanes, 4\n"
                   "  %nt_wave_lds = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %nt_wave_bytes)\n"
                   + copy_parts("key", "%o596", 1792, 0, key=True)
                   + "  call void @llvm.amdgcn.s.waitcnt(i32 0)\n"
                   + "  br label %o605\n\nnt_key_clear:\n"
                   "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %o140, align 16\n"
                   "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %o141, align 16\n"
                   "  br label %o605\n\no605:\n")
    source = source[:key_start] + key_publish + source[key_stop:]
    if include_value:
        value_start = source.index("  %o1127 = mul i32 %o589, 86016, !dbg !66\n")
        value_stores = source.index("  %o1190 = shufflevector", value_start)
        value_stop = source.index(FENCE.format(67), value_stores)
        first_probability_fence = source.index(FENCE.format(65), value_start)
        probability_publish = source[first_probability_fence:value_stores]
        if probability_publish.count(FENCE.format(67)) != 1:
            raise ValueError("Unexpected probability publication fences")
        last_probability_fence = probability_publish.rindex(FENCE.format(65))
        probability_publish = (probability_publish[:last_probability_fence]
                               + "  call void @llvm.amdgcn.s.waitcnt(i32 0)\n"
                               + probability_publish[last_probability_fence:])
        value_end = source.index("  %o1218 = shufflevector", value_stop)
        value_reads = source[value_stop:value_end]
        addresses = sorted(set(re.findall(r"ptr addrspace\(3\) (%o\d+), align 8", value_reads)), key=lambda v: int(v[2:]))
        if len(addresses) != 16:
            raise ValueError("Unexpected value layout for direct-to-LDS reads")
        value_bases = []
        for number, address in enumerate(addresses):
            new = f"%nt_value_lds_operand_{number}"
            value_bases.append(f"  {new} = getelementptr i8, ptr addrspace(3) {address}, i32 8192\n")
            value_reads = value_reads.replace(f"ptr addrspace(3) {address},", f"ptr addrspace(3) {new},")
        source = (source[:value_start] + "  br label %o1148\n\no1148:\n"
                  + probability_publish.replace(FENCE.format(67), "")
                  + "".join(value_bases) + value_reads + source[value_end:])

        after_key = FENCE.format(51) + "  %o607 = load"
        offsets = ("  %nt_value_tile = mul i32 %o589, 86016\n"
                   "  %nt_value_global = getelementptr bfloat, ptr addrspace(1) %o127, i32 %nt_value_tile\n"
                   "  %nt_value_wave_lanes = and i32 %o20, 192\n"
                   "  %nt_value_wave_bytes = shl i32 %nt_value_wave_lanes, 4\n"
                   "  %nt_value_wave_lds = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %nt_value_wave_bytes)\n")
        value_publish = (FENCE.format(51) + "  br i1 %.reass, label %nt_value_read, label %nt_value_clear\n\nnt_value_read:\n"
                         + offsets + copy_parts("value", "%nt_value_global", 5376, 8192, wave_lds="%nt_value_wave_lds")
                         + "  br label %nt_value_join\n\nnt_value_clear:\n"
                         "  %nt_value_zero_index = shl i32 %o20, 4\n"
                         "  %nt_value_zero_base0 = getelementptr i8, ptr addrspace(3) @global_smem, i32 %nt_value_zero_index\n"
                         "  %nt_value_zero_base1 = getelementptr i8, ptr addrspace(3) %nt_value_zero_base0, i32 8192\n"
                         "  %nt_value_zero_base2 = getelementptr i8, ptr addrspace(3) %nt_value_zero_base0, i32 12288\n"
                         "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %nt_value_zero_base1, align 16\n"
                         "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %nt_value_zero_base2, align 16\n"
                         "  br label %nt_value_join\n\nnt_value_join:\n"
                         "  %o607 = load")
        source = replace_once(source, after_key, value_publish)

    declarations = {"llvm.amdgcn.readfirstlane.i32": "declare i32 @llvm.amdgcn.readfirstlane.i32(i32)",
                    "llvm.amdgcn.s.waitcnt": "declare void @llvm.amdgcn.s.waitcnt(i32 immarg)",
                    COPY: f"declare void @{COPY}(<4 x i32>, ptr addrspace(3), i32 immarg, i32, i32, i32 immarg, i32 immarg)"}
    for name, declaration in declarations.items():
        if not re.search(rf"^declare .*@{re.escape(name)}\(", source, re.M):
            source += "\n" + declaration + "\n"
    return source


def issue_pair(label, tile, join):
    prefix = f"%{label}"
    guard = (f"  {prefix}.limit = icmp sle i32 {tile}, %o18\n"
             f"  {prefix}.row = shl i32 {tile}, 5\n"
             f"  {prefix}.checked_row = or i32 {prefix}.row, %invariant.op\n"
             f"  {prefix}.valid_row = icmp sgt i32 {prefix}.checked_row, -1\n"
             f"  {prefix}.bounds = and i1 {prefix}.limit, {prefix}.valid_row\n"
             f"  {prefix}.active = and i1 {prefix}.bounds, %o79\n"
             f"  br i1 {prefix}.active, label %{label}_read, label %{label}_clear\n\n"
             f"{label}_read:\n"
             f"  {prefix}.k_index = mul i32 {tile}, 28672\n"
             f"  {prefix}.k_index64 = sext i32 {prefix}.k_index to i64\n"
             f"  {prefix}.k = getelementptr bfloat, ptr addrspace(1) %o125, i64 {prefix}.k_index64\n"
             f"  {prefix}.v_index = mul i32 {tile}, 86016\n"
             f"  {prefix}.v_index64 = sext i32 {prefix}.v_index to i64\n"
             f"  {prefix}.v = getelementptr bfloat, ptr addrspace(1) %o127, i64 {prefix}.v_index64\n")
    key = copy_parts(label + "_k", f"{prefix}.k", 1792, 0, key=True)
    value = copy_parts(label + "_v", f"{prefix}.v", 5376, 8192)
    clear = (f"  br label %{join}\n\n{label}_clear:\n"
             "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %o140, align 16\n"
             "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %o141, align 16\n"
             "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %nt_v_clear0, align 16\n"
             "  store <8 x bfloat> zeroinitializer, ptr addrspace(3) %nt_v_clear1, align 16\n"
             f"  br label %{join}\n\n{join}:\n")
    return guard + key + value + clear


def issue_packed_pair(label, tile, join):
    # The packed launcher uses equal lengths and exactly 7 * ceil(rows / 128)
    # workgroups. Here tile is below floor(rows / 32) by the loop latch.
    prefix = f"%{label}"
    offsets = f"  {prefix}.key_bytes = mul i32 {tile}, 57344\n  {prefix}.value_bytes = mul i32 {tile}, 172032\n"
    key = copy_parts(label + "_k", None, 1792, 0, key=True, offset=f"{prefix}.key_bytes",
                     descriptor="%nt_packed_k.rsrc")
    value = copy_parts(label + "_v", None, 5376, 8192, offset=f"{prefix}.value_bytes",
                       descriptor="%nt_packed_v.rsrc")
    return offsets + key + value + f"  br label %{join}\n\n{join}:\n"


def prefetch_tiles(source, skip_value_fence=False, specialize_grid=False, stagger_value_wait=False):
    """Pipeline full K/V tiles across the PV matrix products and row reductions."""
    wait = "  call void @llvm.amdgcn.s.waitcnt(i32 0)\n"
    setup = ("  %nt_wave_lanes = and i32 %o20, 192\n"
             "  %nt_wave_bytes = shl i32 %nt_wave_lanes, 4\n"
             "  %nt_wave_lds = call i32 @llvm.amdgcn.readfirstlane.i32(i32 %nt_wave_bytes)\n"
             "  %nt_v_clear_index = shl i32 %o20, 4\n"
             "  %nt_v_clear_base = getelementptr i8, ptr addrspace(3) @global_smem, i32 %nt_v_clear_index\n"
             "  %nt_v_clear0 = getelementptr i8, ptr addrspace(3) %nt_v_clear_base, i32 8192\n"
             "  %nt_v_clear1 = getelementptr i8, ptr addrspace(3) %nt_v_clear_base, i32 12288\n")
    issue = issue_pair
    if specialize_grid:
        setup = setup[:setup.index("  %nt_v_clear_index")]
        setup += buffer_descriptor("%nt_packed_k", "%o125") + buffer_descriptor("%nt_packed_v", "%o127")
        issue = issue_packed_pair
    enter = "  br label %o508, !dbg !42\n"
    source = replace_once(source, enter, setup + issue("nt_first", "0", "nt_first_join") + enter)
    header_start = source.index("\no508:")
    key_start = source.index("  %o590 = ", header_start)
    key_end = source.index("  %o607 = load", key_start)
    phis = re.sub(r"(,\s*)%\.lr\.ph(\s*\])", r"\1%nt_first_join\2", source[header_start:key_start])
    # The packed path issues two K copies followed by two V copies on the same
    # GFX9 VMEM queue. Publish K first and retire V before the existing P fence.
    key_wait = "  call void @llvm.amdgcn.s.waitcnt(i32 114)\n" if stagger_value_wait else wait
    source = source[:header_start] + phis + key_wait + FENCE.format(51) + source[key_end:]

    old_latch = ("  %o1558 = add nuw nsw i32 %o589, 1, !dbg !42\n"
                 "  %o1559 = icmp slt i32 %o1558, %o16, !dbg !42\n")
    source = replace_once(source, old_latch, "")
    value_begin = source.index("\no1148:\n")
    value_loaded = source.index("  %o1218 = shufflevector", value_begin)
    probability_wait = source.index(wait, value_begin, value_loaded)
    probability_and_value = source[probability_wait + len(wait):value_loaded]
    if stagger_value_wait:
        probability_and_value = wait + probability_and_value
    if skip_value_fence:
        # The loop-entry barrier has already published the prefetched V region.
        # The reuse barrier below still retires all P and V reads before rewriting LDS.
        probability_and_value = replace_once(probability_and_value, FENCE.format(67), "")
    # The wait and barrier at the next loop header publish both prefetched tiles.
    prefetch = (old_latch + "  br i1 %o1559, label %nt_next, label %nt_next_join\n\nnt_next:\n"
                + wait + FENCE.format(67) + issue("nt_next", "%o1558", "nt_next_join"))
    source = source[:probability_wait] + probability_and_value + prefetch + source[value_loaded:]
    return re.sub(r"(,\s*)%o1148(\s*\])", r"\1%nt_next_join\2", source)
