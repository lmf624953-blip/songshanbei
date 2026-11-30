"""Tune prefetch in the verified gfx936 packed attention image."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil


STEM = "dense-attention-packed"
MANIFEST = "dense-attention-aot-build.json"
REFERENCE = "e9e6ab4574b52751a9d259a8021db25b18cbd3f6ddbf4595925191715e75112e"
REFERENCE_WITHOUT_DEBUG_DIRECTORIES = "605598889d3cd62a92a7ed2e4d2227bfd9cac2021440347a29525efc207904a4"
DEBUG_DIRECTORY = re.compile(rb'(?m)^([ \t]*\.file[ \t]+\d+[ \t]+)"[^"\r\n]+"(?=[ \t]+")[ \t]*')
PROB_WRITE = re.compile(r"\tds_write_b16_d16_hi (v\d+), (v\d+)(?: offset:(\d+))?\n")
PROB_READ = re.compile(r"\tds_read_u16 (v\d+), (v\d+)(?: offset:(\d+))?\n")
PROB_PACK = re.compile(r"\tv_perm_b32 (v\d+), (v\d+), (v\d+), s43\n")


def block(source, start, end):
    begin = source.index(start)
    return source[begin:source.index(end, begin)]


def tune(source, compact, early):
    latch = block(source, "\ts_waitcnt lgkmcnt(0)\n\ts_add_i32 s46, s46, 1\n", ".Lh3_next_k_ready:\n")
    updated = latch
    if compact:
        # The packed host launches exactly 7 * ceil(rows / 128) workgroups
        # with equal Q/K/V lengths. K and V are in range on the full-tile edge.
        check = block(updated, "\t.loc\t1 63 1386", ".Lh3_next_k_load:\n")
        value_check = block(updated, ".Lh3_next_value:\n", ".Lh3_next_value_load:\n")
        updated = updated.replace(check, "").replace(value_check, "")
        updated = updated.replace("\ts_add_i32 s45, s45, 32\n", "")
        first = block(source, ".LBB0_14:\n", ".LBB0_16:\n")
        first_key = block(first, ".Lh3_first_k_load:\n", ".Lh3_v_guard:\n")
        first_value = first[first.index(".Lh3_full_value_load:\n"):]
        source = source.replace(first, ".LBB0_14:\n" + first_key + first_value)
    if early:
        pv = block(source, "\ts_waitcnt lgkmcnt(4)\n\tv_mmac_f32_16x16x16_bf16 v[61:64], v[97:98]", latch)
        if len(re.findall(r"^\tv_mmac_", pv, re.M)) != 16:
            raise ValueError("Unexpected first half of the PV product")
        ready = ".Lh3_next_k_ready:\n"
        return source.replace(pv + latch + ready, updated + ready + pv, 1)
    return source.replace(latch, updated, 1)


def tune_scale_check(source):
    original = ("\ts_mov_b64 s[2:3], exec\n"
                + "".join(f"\tv_cmpx_eq_u32_e32 1.0, v{register}\n" for register in range(188, 196))
                + "\ts_cmp_eq_u64 exec, s[2:3]\n\ts_mov_b64 exec, s[2:3]\n")
    replacement = (
        "\tv_min3_u32 v217, v188, v189, v190\n"
        "\tv_max3_u32 v218, v188, v189, v190\n"
        "\tv_min3_u32 v219, v191, v192, v193\n"
        "\tv_max3_u32 v220, v191, v192, v193\n"
        "\tv_min3_u32 v217, v217, v194, v195\n"
        "\tv_max3_u32 v218, v218, v194, v195\n"
        "\tv_min_u32_e32 v217, v217, v219\n"
        "\tv_max_u32_e32 v218, v218, v220\n"
        "\tv_cmp_eq_u32_e64 s[2:3], 1.0, v217\n"
        "\tv_cmp_eq_u32_e32 vcc, 1.0, v218\n"
        "\ts_and_b64 vcc, vcc, s[2:3]\n"
        "\ts_cmp_eq_u64 vcc, exec\n"
        "\ts_mov_b64 s[2:3], exec\n"
    )
    if source.count(original) != 1:
        raise ValueError("Unexpected packed rescaling check")
    return (source.replace(original, replacement)
            .replace(".amdhsa_next_free_vgpr 218", ".amdhsa_next_free_vgpr 221")
            .replace(".vgpr_count:     218", ".vgpr_count:     221"))


def probabilities_by_address(source, start, operation, reading):
    match = re.search(rf"(?:{operation.pattern}){{16}}", source[start:])
    if not match:
        raise ValueError("Expected sixteen probability LDS operations")
    tensors = {}
    for first, second, offset in operation.findall(match[0]):
        base, data = (second, first) if reading else (first, second)
        tensors.setdefault(base, {})[int(offset or 0)] = data
    if len(tensors) != 2 or any(len(registers) != 8 for registers in tensors.values()):
        raise ValueError("Unexpected packed probability layout")
    return match[0], tensors


def address_remap(base, bit):
    # Swap byte-address bit 1 with one of the shared writer/reader offset bits.
    return (f"\tv_lshrrev_b32_e32 v218, {bit - 1}, {base}\n"
            f"\tv_xor_b32_e32 v218, v218, {base}\n"
            "\tv_and_b32_e32 v218, 2, v218\n"
            f"\tv_lshl_or_b32 v217, v218, {bit - 1}, v218\n"
            f"\tv_xor_b32_e32 v217, v217, {base}\n")


def load_pv_probabilities_directly(source, wave_local=False, paired_reads=False, wide_reads=False,
                                  swizzle_banks=False):
    begin = source.index(".Lh3_prob_rounding_complete:\n")
    end = source.index(".Lh3_next_k_load:\n", begin)
    region = source[begin:end]
    old_reads, reads = probabilities_by_address(region, 0, PROB_READ, True)
    packs = re.search(rf"(?:{PROB_PACK.pattern}){{8}}", region)
    if packs is None:
        raise ValueError("Expected eight full-block probability packs")
    operands = {reg: (base, offset) for base, slots in reads.items() for offset, reg in slots.items()}
    packed_operands = {}
    for dest, high, low in PROB_PACK.findall(packs[0]):
        base, offset = operands[low]
        if offset & 256 or operands[high] != (base, offset | 256):
            raise ValueError("Unexpected low/high probability operand pairing")
        packed_operands[dest] = ("v133" if base == "v122" else base, offset)

    direct = []
    if wide_reads:
        direct.extend(("\tds_read_b128 v[206:209], v133\n",
                       "\tds_read_b128 v[182:185], v133 offset:4096\n"))
    elif paired_reads:
        for first, offset in ((122, 0), (184, 128), (186, 4096), (182, 4224)):
            if (packed_operands[f"v{first}"] != ("v133", offset) or
                    packed_operands[f"v{first + 1}"] != ("v147", offset)):
                raise ValueError("Unexpected paired PV operand registers")
            if offset == 4096:
                direct.append("\tv_add_u32_e32 v217, 4096, v133\n")
            address = "v217" if offset >= 4096 else "v133"
            slot = offset % 4096 // 4
            direct.append(f"\tds_read2_b32 v[{first}:{first + 1}], {address} offset0:{slot} offset1:{slot + 128}\n")
    else:
        direct.extend(f"\tds_read_b32 {dest}, {base} offset:{offset}\n"
                      for dest, (base, offset) in packed_operands.items())

    # Swap the BF16 halfword address bit with the bit that separates paired
    # operands. Full-block writes still cover every halfword exactly once.
    region = region.replace(packs[0], "")
    region = region.replace(old_reads + "\ts_waitcnt lgkmcnt(7)\n", "".join(direct))
    for copy in ("\tv_add_u32_e32 v172, 0, v132\n", "\tv_add_u32_e32 v122, 0, v133\n",
                 "\tv_add_u32_e32 v122, 0, v135\n"):
        if region.count(copy) != 1:
            raise ValueError("Unexpected probability LDS base copy")
        region = region.replace(copy, "")
    region = region.replace("ds_write_b16_d16_hi v172,", "ds_write_b16_d16_hi v132,")
    region = re.sub(r"(\tds_read2st64_b64 v\[\d+:\d+\], )v122 ", r"\g<1>v135 ", region)
    if wide_reads:
        def wide_store(match):
            base, value, raw = match.groups()
            offset = int(raw or 0)
            if offset & ~(4096 | 128 | 8):
                raise ValueError("Unexpected probability store offset")
            offset = (offset & 4096) | ((offset & 128) >> 4) | ((offset & 8) << 4)
            return f"\tds_write_b16_d16_hi {base}, {value} offset:{offset}\n"

        region = PROB_WRITE.sub(wide_store, region)
        region = region.replace(", v[122:123],", ", v[206:207],").replace(", v[184:185],", ", v[208:209],")
        first = source.index(".Lh3_next_k_ready:\n", end)
        last = source.index(".Ltmp2:\n", first)
        second = source[first:last]
        registers = {"182:183": "184:185", "186:187": "182:183"}
        second = re.sub(r", v\[(182:183|186:187)\],", lambda m: f", v[{registers[m[1]]}],", second)
        source = source[:first] + second + source[last:]
    if wave_local:
        wave_fence = "\ts_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)\n\tds_read_b32"
        if region.count(wave_fence) != 1:
            raise ValueError("Unexpected probability LDS publication fence")
        # Every PV read is within its writer wave. Keep the earlier workgroup
        # barrier, since QK may still be reading the K tile across waves.
        region = region.replace(wave_fence, "\ts_waitcnt lgkmcnt(0)\n\tds_read_b32")
    source = source[:begin] + region + source[end:]
    init = "\ts_mov_b32 s43, 0x5040100\n"
    prep = ""
    for base in ("v132", "v146", "v133", "v147"):
        prep += address_remap(base, 8).replace(f"\tv_xor_b32_e32 v217, v217, {base}\n",
                                                f"\tv_xor_b32_e32 {base}, v217, {base}\n")
        if swizzle_banks:
            # Full-block offsets leave these bits clear. Spread adjacent
            # lane groups without separating halves of the same operand.
            prep += (f"\tv_lshrrev_b32_e32 v217, 6, {base}\n"
                     "\tv_and_b32_e32 v217, 4, v217\n"
                     "\tv_lshl_or_b32 v217, v217, 4, v217\n"
                     f"\tv_xor_b32_e32 {base}, v217, {base}\n")
        if paired_reads or wide_reads:
            # The two read bases originally differ by XOR 0x210. Cancel its
            # bit 4 using bit 9, leaving an encodable positive byte offset.
            prep += (f"\tv_lshrrev_b32_e32 v217, 5, {base}\n"
                     "\tv_and_b32_e32 v217, 16, v217\n"
                     f"\tv_xor_b32_e32 {base}, v217, {base}\n")
        if wide_reads:
            # Exchange bits 2/3 with bits 9/7 to place each group of four
            # probability operands in an aligned contiguous 16-byte slot.
            for low, high in ((2, 9), (3, 7)):
                for instruction in address_remap(base, high - low + 1).splitlines(keepends=True):
                    if "v_and_b32" in instruction:
                        instruction = instruction.replace(", 2,", f", {1 << low},")
                    prep += instruction.replace(f"v217, v217, {base}", f"{base}, v217, {base}")
    return source.replace(init, init + prep, 1)


def overlap_pv_value_reads(source):
    start = source.index(".Lh3_prob_rounding_complete:\n")
    end = source.index(".Lh3_pv_rescale_complete:\n", start)
    region = source[start:end]
    first_read = region.index("\tds_read2st64_b64 v[97:100], v135")
    last_read = region.index("\tds_read2st64_b64 v[166:169], v149", first_read)
    first_half = region[first_read:last_read]
    if first_half.count("\tds_read2st64_b64 ") != 4:
        raise ValueError("Unexpected first half of the V tile reads")
    fence = "\ts_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)\n\tds_read_b32"
    if region.count(fence) != 1:
        raise ValueError("Unexpected probability publication sequence")
    # The preceding workgroup barrier published V. Issue its first four
    # loads while the disjoint probability stores drain, before reading P.
    region = region[:first_read] + region[last_read:]
    region = region.replace(fence, first_half + "\ts_waitcnt lgkmcnt(4)\n\ts_barrier\n\tds_read_b32")
    ready = "\ts_waitcnt lgkmcnt(8)\n\ts_waitcnt lgkmcnt(4)\n"
    suffix = source[end:]
    if suffix.count(ready) != 1:
        raise ValueError("Unexpected probability consumption waits")
    # The second half of V follows P, so four pending reads are safe.
    return source[:start] + region + suffix.replace(ready, "\ts_waitcnt lgkmcnt(4)\n")


def stage_next_tile_in_registers(source, include_value):
    source = tune(source, compact=True, early=False)
    setup = "\tv_add_u32_e32 v144, 8192, v144\n"
    if source.count(setup) != 1:
        raise ValueError("Unexpected full-tile LDS setup")
    source = source.replace(setup, setup + "\tv_lshlrev_b32_e32 v234, 4, v0\n")
    start = source.index(".Lh3_prob_rounding_complete:\n")
    fence = "\ts_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier\n"
    position = source.index(fence, start) + len(fence)
    preload = (
        "\ts_add_i32 s1, s46, 1\n"
        "\ts_cmp_eq_u32 s1, s41\n"
        "\ts_cbranch_scc1 .Lh3_next_registers_ready\n"
        "\ts_add_u32 s52, s22, 0xe000\n"
        "\ts_addc_u32 s53, s23, 0\n"
        "\tbuffer_load_dwordx4 v[218:221], v137, s[52:55], 0 offen\n"
        "\tbuffer_load_dwordx4 v[222:225], v136, s[52:55], 0 offen\n"
    )
    if include_value:
        preload += (
            "\ts_add_i32 s2, s24, 0x15000\n"
            "\ts_ashr_i32 s3, s2, 31\n"
            "\ts_lshl_b64 s[52:53], s[2:3], 1\n"
            "\ts_add_u32 s52, s39, s52\n"
            "\ts_addc_u32 s53, s40, s53\n"
            "\tbuffer_load_dwordx4 v[226:229], v142, s[52:55], 0 offen\n"
            "\tbuffer_load_dwordx4 v[230:233], v143, s[52:55], 0 offen\n"
        )
    source = source[:position] + preload + ".Lh3_next_registers_ready:\n" + source[position:]
    start = source.index(".Lh3_next_k_load:\n", position)
    end = source.index(".Lh3_next_value_load:\n", start)
    publish = ("\ts_waitcnt vmcnt(0)\n"
               "\tds_write_b128 v234, v[218:221]\n"
               "\tds_write_b128 v234, v[222:225] offset:4096\n")
    if include_value:
        end = source.index(".Lh3_next_value_ready:\n", end)
        publish += ("\tds_write_b128 v144, v[226:229]\n"
                    "\tds_write_b128 v144, v[230:233] offset:4096\n")
    source = source[:start] + publish + source[end:]
    return (source.replace(".amdhsa_next_free_vgpr 218", ".amdhsa_next_free_vgpr 235")
            .replace(".vgpr_count:     218", ".vgpr_count:     235"))


def tune_probability_layout(source, bit, hoist=False, dual=False, swizzle_bits=(), early_pack=False):
    begin = source.index(".Lh3_prob_rounding_complete:\n")
    end = source.index(".Lh3_next_k_load:\n", begin)
    region = source[begin:end]
    old_writes, writes = probabilities_by_address(region, 0, PROB_WRITE, False)
    old_reads, reads = probabilities_by_address(region, region.index(old_writes), PROB_READ, True)
    mask = 1 << bit
    address_bases = {"v172": "v132", "v146": "v146", "v122": "v133", "v147": "v147"}

    packed_writes, before_fence = [], []
    for base, registers in writes.items():
        if dual:
            for page in (0, 4096):
                address = address_bases[base]
                if page:
                    packed_writes.append(f"\tv_add_u32_e32 v219, {page}, {address}\n")
                    address = "v219"
                payloads = []
                for target, offset in ((218, page), (217, page + 8)):
                    low, high = registers[offset], registers[offset | mask]
                    payload = low if early_pack else f"v{target}"
                    pack = f"\tv_perm_b32 {payload}, {high}, {low}, s51\n"
                    (before_fence if early_pack else packed_writes).append(pack)
                    payloads.append(payload)
                packed_writes.append(f"\tds_write2_b32 {address}, {payloads[0]}, {payloads[1]} offset0:0 offset1:2\n")
            continue
        if not hoist:
            packed_writes.append(address_remap(base, bit))
        address = address_bases[base] if hoist else "v217"
        for offset, low in registers.items():
            if not offset & mask:
                high = registers[offset | mask]
                packed_writes.append(f"\tv_perm_b32 v218, {high}, {low}, s51\n"
                                     f"\tds_write_b32 {address}, v218 offset:{offset}\n")
    region = region.replace(old_writes, "".join(packed_writes))
    if early_pack:
        rounding_complete = ".Lh3_prob_rounding_complete:\n"
        region = region.replace(rounding_complete, rounding_complete + "".join(before_fence))

    packed_reads, inputs = [], {}
    for bank, (base, registers) in enumerate(reads.items()):
        if dual:
            for page in (0, 4096):
                first = 208 + 4 * bank + 2 * (page != 0)
                for index, offset in enumerate((page, page + 256)):
                    reg = f"v{first + index}"
                    inputs[registers[offset]] = (reg, 0)
                    inputs[registers[offset | mask]] = (reg, 1)
                packed_reads.append(f"\tds_read2st64_b32 v[{first}:{first + 1}], {address_bases[base]}"
                                    f" offset0:{page // 256} offset1:{page // 256 + 1}\n")
            continue
        if not hoist:
            packed_reads.append(address_remap(base, bit))
        address = address_bases[base] if hoist else "v217"
        for offset, low in registers.items():
            if not offset & mask:
                high = registers[offset | mask]
                inputs[low], inputs[high] = (low, 0), (low, 1)
                packed_reads.append(f"\tds_read_b32 {low}, {address} offset:{offset}\n")
    region = region.replace(old_reads + "\ts_waitcnt lgkmcnt(7)\n", "".join(packed_reads))

    packs = re.search(rf"(?:{PROB_PACK.pattern}){{8}}", region)
    if not packs:
        raise ValueError("Expected eight probability operand permutations")
    new_packs = []
    pending = [(dst, inputs[high], inputs[low]) for dst, high, low in PROB_PACK.findall(packs[0])]
    while pending:
        for index, (dst, high, low) in enumerate(pending):
            remaining = {reg for i, (_, a, b) in enumerate(pending) if i != index for reg in (a[0], b[0])}
            if dst not in remaining:
                if high[1] != low[1]:
                    raise ValueError("A probability operand crosses unlike packed halfwords")
                selector = "s51" if high[1] else "s43"
                new_packs.append(f"\tv_perm_b32 {dst}, {high[0]}, {low[0]}, {selector}\n")
                pending.pop(index)
                break
        else:
            raise ValueError("The packed probability operands would clobber an input")
    region = region.replace(packs[0], "".join(new_packs))
    if hoist:
        for instruction in ("\tv_add_u32_e32 v172, 0, v132\n", "\tv_add_u32_e32 v122, 0, v133\n"):
            if region.count(instruction) != 1:
                raise ValueError("Unexpected probability LDS base copy")
            region = region.replace(instruction, "")
    source = source[:begin] + region + source[end:]
    init = "\ts_mov_b32 s43, 0x5040100\n"
    prep = "\ts_mov_b32 s51, 0x7060302\n"
    if hoist:
        for base in address_bases.values():
            prep += address_remap(base, bit).replace(f"\tv_xor_b32_e32 v217, v217, {base}\n",
                                                    f"\tv_xor_b32_e32 {base}, v217, {base}\n")
            if swizzle_bits:
                # Paired offsets have bit 7 clear, so this XOR changes only the bases.
                low, *extra = swizzle_bits
                prep += (f"\tv_lshrrev_b32_e32 v218, {7 - low}, {base}\n"
                         f"\tv_and_b32_e32 v218, {1 << low}, v218\n")
                offset = "v218"
                if extra:
                    prep += f"\tv_lshl_or_b32 v217, v218, {extra[0] - low}, v218\n"
                    offset = "v217"
                prep += f"\tv_xor_b32_e32 {base}, {base}, {offset}\n"
    source = source.replace(init, init + prep)
    vgprs = 220 if dual else 219
    return (source.replace(".amdhsa_next_free_vgpr 218", f".amdhsa_next_free_vgpr {vgprs}")
            .replace(".vgpr_count:     218", f".vgpr_count:     {vgprs}"))


def remove_redundant_waits(source):
    first = source.index(".LBB0_16:\n")
    last = source.index(".Lh3_next_k_load:\n", first)
    prefix, region, suffix = source[:first], source[first:last], source[last:]
    contiguous = re.compile(r"(\ts_waitcnt [^\n]*lgkmcnt\(0\)\n\ts_barrier\n)\ts_waitcnt lgkmcnt\(0\)\n")
    region, count = contiguous.subn(r"\1", region)
    if count != 3:
        raise ValueError("Unexpected placement of full-block LDS waits")
    return prefix + region + suffix


def tune_copy_cache(source, group, flags):
    registers = {"k": (136, 137), "v": (142, 143), "kv": (136, 137, 142, 143)}
    selected = "|".join(map(str, registers[group]))
    load = re.compile(rf"^(\tbuffer_load_dwordx4 v(?:{selected}), s\[52:55\], 0 offen) lds$", re.M)
    source, count = load.subn(r"\1 " + flags.replace("-", " ") + " lds", source)
    if count != 2 * len(registers[group]):
        raise ValueError("Unexpected number of complete-block K/V copies")
    return source


def tune_rounding_schedule(source, interleave):
    start = source.index(".LBB0_18:\n")
    classify = source.index("\tv_or3_b32 v217, v116, v118, v120\n", start)
    branch = "\ts_cbranch_scc0 .Lh3_prob_rounding_original\n"
    fast = source.index(branch, classify) + len(branch)
    fallback = source.index(".Lh3_prob_rounding_original:\n", fast)
    complete = source.index(".Lh3_prob_rounding_complete:\n", fallback)
    jump = "\ts_branch .Lh3_prob_rounding_complete\n"
    if source[fallback - len(jump):fallback] != jump:
        raise ValueError("Unexpected probability rounding branch")
    exceptional = source[fallback:complete] + jump
    regular = source[fast:fallback - len(jump)]
    if interleave:
        math = source[start:classify].splitlines(keepends=True)
        check = source[classify:fast]
        rounding = re.compile(r"\tv_bfe_u32 (v\d+), (v\d+), 16, 1\n"
                              r"\tv_add3_u32 \1, \2, \1, s31\n")
        pairs = list(rounding.finditer(regular))
        if len(pairs) != 16 or regular[pairs[-1].end():] != "\tv_mov_b32_e32 v123, v172\n":
            raise ValueError("Unexpected integer BF16 rounding sequence")
        after = {}
        for pair in pairs:
            destination, operand = pair.groups()
            if re.search(rf"\b{destination}\b", check):
                raise ValueError("Rounding would clobber a probability check input")
            register = re.compile(rf"\b(?:{destination}|{operand})\b")
            last = max(i for i, line in enumerate(math) if register.search(line))
            after.setdefault(last, []).append(pair[0])
        regular = regular[pairs[-1].end():]
        prefix = source[:start] + "".join(line + "".join(after.get(i, ())) for i, line in enumerate(math)) + check
    else:
        prefix = source[:fast]
    lowered = prefix + regular + source[complete:]
    end = lowered.rindex("\ts_endpgm\n") + len("\ts_endpgm\n")
    return lowered[:end] + exceptional + lowered[end:]


def tune_pv_issue(source):
    start = source.index("\tv_add_u32_e32 v122, 0, v133\n", source.index(".Lh3_prob_rounding_complete:"))
    after_reads = source.index("\t.loc\t1 74 71", start)
    wait = "\ts_waitcnt lgkmcnt(7)\n"
    probabilities, values = source[start:after_reads].split(wait)
    value_lines = values.splitlines(keepends=True)
    if len(value_lines) != 9 or len(PROB_READ.findall(probabilities)) != 16:
        raise ValueError("Unexpected full-block PV operand loads")
    first = "".join(value_lines[:5])
    second = "".join(value_lines[5:])
    source = source[:start] + first + probabilities + wait + second + source[after_reads:]
    ready = source.index(".Lh3_pv_rescale_complete:\n", start)
    next_tile = source.index(".Lh3_next_k_load:\n", ready)
    pv = source[ready:next_tile]
    if pv.count("\ts_waitcnt lgkmcnt(8)\n") != 1 or pv.count("\ts_waitcnt lgkmcnt(4)\n") != 1:
        raise ValueError("Unexpected full-block PV operand waits")
    # Four V requests follow the last probability read. Retire probabilities
    # and the first four V reads before packing and issuing the first PV group.
    pv = pv.replace("\ts_waitcnt lgkmcnt(4)\n", "").replace("\ts_waitcnt lgkmcnt(8)\n", "\ts_waitcnt lgkmcnt(4)\n")
    return source[:ready] + pv + source[next_tile:]


def tune_qk_group(source):
    start = source.index("\ts_waitcnt lgkmcnt(6)\n", source.index(".LBB0_16:"))
    finish = source.index(".LBB0_18:\n", start)
    qk = source[start:finish]
    waits = list(re.finditer(r"\ts_waitcnt lgkmcnt\((\d+)\)\n", qk))
    if [int(x[1]) for x in waits] != [6, 4, 2, 0]:
        raise ValueError("Unexpected full-block QK operand waits")
    for before, after in ((waits[2], waits[3]), (waits[0], waits[1])):
        qk = qk[:before.start()] + after[0] + qk[before.end():after.start()] + qk[after.end():]
    return source[:start] + qk + source[finish:]


def tune_unit_exponent(source):
    start = source.index(".LBB0_18:\n")
    end = source.index("\tv_or3_b32 v217, v116, v118, v120\n", start)
    math = source[start:end].splitlines(keepends=True)
    alpha = re.compile(r"\tv_exp_f32_e32 (v18[89]|v19[0-5]), (v\d+)\n")
    replaced = []
    for index, line in enumerate(math):
        operation = alpha.fullmatch(line)
        if not operation:
            continue
        result, operand = operation.groups()
        sub = next(i for i in range(index - 1, -1, -1) if math[i].startswith(f"\tv_sub_f32_e32 {operand}, "))
        if any(re.search(rf"\b{operand}\b", item) for item in math[sub + 1:index]):
            raise ValueError("Exponent difference has another reader")
        math[sub] = math[sub].replace(f"e32 {operand}, ", f"e32 {result}, ", 1)
        math[index] = ""
        replaced.append(result)
    if replaced != [f"v{reg}" for reg in range(188, 196)]:
        raise ValueError("Unexpected complete-tile alpha exponents")
    guard = ("\tv_or3_b32 v217, v188, v189, v190\n"
             "\tv_or3_b32 v217, v217, v191, v192\n"
             "\tv_or3_b32 v217, v217, v193, v194\n"
             "\tv_or_b32_e32 v217, v217, v195\n"
             "\tv_and_b32_e32 v217, 0x7fffffff, v217\n"
             "\tv_cmp_eq_u32_e32 vcc, 0, v217\n"
             "\ts_cmp_eq_u64 vcc, exec\n"
             "\ts_cselect_b32 s51, 1, 0\n"
             "\ts_cbranch_scc0 .Lh3_nonzero_alpha_exponent\n")
    common = "".join(f"\tv_mov_b32_e32 {reg}, 1.0\n" for reg in replaced)
    exceptional = "".join(f"\tv_exp_f32_e32 {reg}, {reg}\n" for reg in replaced)
    raised = (source[:start] + "".join(math) + guard + common + "\ts_branch .Lh3_alpha_exponent_done\n"
              + ".Lh3_nonzero_alpha_exponent:\n" + exceptional + ".Lh3_alpha_exponent_done:\n" + source[end:])
    branch = "\ts_mov_b64 s[2:3], exec\n\tv_cmpx_eq_u32_e32 1.0, v188\n"
    if raised.count(branch) != 1:
        raise ValueError("Unexpected full-block unit rescaling guard")
    return raised.replace(branch, "\ts_cmp_eq_u32 s51, 1\n"
                                  "\ts_cbranch_scc1 .Lh3_pv_rescale_complete\n" + branch)


def prioritize_matrix_waves(source, stage):
    changes = []
    if stage in {"qk", "both"}:
        region = source.index(".LBB0_16:\n")
        first = source.index("\ts_waitcnt lgkmcnt(6)\n", region)
        last = source.index(".LBB0_18:\n", first)
        changes.append((first, last))
    if stage in {"pv", "both"}:
        region = source.index(".Lh3_pv_rescale_complete:\n")
        first = source.index("\ts_waitcnt lgkmcnt(4)\n", region)
        last = source.index(".Ltmp2:\n", first)
        changes.append((first, last))
    for first, last in reversed(changes):
        source = source[:first] + "\ts_setprio 1\n" + source[first:last] + "\ts_setprio 0\n" + source[last:]
    return source


def reuse_qk_zero_accumulator(source):
    start = source.index(".LBB0_16:\n")
    first_product = source.index("\tv_mmac_f32_16x16x16_bf16", start)
    prologue = source[start:first_product]
    clear_accumulators = re.compile(
        r"\ts_mov_b32 s[123], s0\n|\tv_mov_b64_e32 v\[(?:18[2468]|19[0246]):\d+\], [sv]\[\d+:\d+\]\n"
    )
    prologue, count = clear_accumulators.subn("", prologue)
    if count != 11:
        raise ValueError("Unexpected QK zero initialization")
    products = source[first_product:].splitlines(keepends=True)
    for index, first in enumerate((186, 190, 194, 182)):
        accumulator = f"v[{first}:{first + 3}]"
        if not products[index].startswith(f"\tv_mmac_f32_16x16x16_bf16 {accumulator},") or not products[index].endswith(f", {accumulator}\n"):
            raise ValueError("Unexpected first QK matrix products")
        products[index] = products[index].removesuffix(f", {accumulator}\n") + ", v[218:221]\n"
    source = source[:start] + prologue + "".join(products)
    setup = "\ts_mov_b32 s43, 0x5040100\n"
    source = source.replace(setup, setup + "\tv_mov_b64_e32 v[218:219], 0\n\tv_mov_b64_e32 v[220:221], 0\n", 1)
    return (source.replace(".amdhsa_next_free_vgpr 218", ".amdhsa_next_free_vgpr 222")
            .replace(".vgpr_count:     218", ".vgpr_count:     222"))


def pair_pv_row_additions(source):
    for dest, low, high in ((101, 198, 202), (103, 200, 204)):
        original = (f"\tv_add_f32_e32 v{dest}, v{low}, v{high}\n"
                    f"\tv_add_f32_e32 v{dest + 1}, v{low + 1}, v{high + 1}\n")
        replacement = f"\tv_pk_add_f32 v[{dest}:{dest + 1}], v[{low}:{low + 1}], v[{high}:{high + 1}]\n"
        if source.count(original) != 1:
            raise ValueError("Unexpected PV row-sum add sequence")
        source = source.replace(original, replacement)
    return source


def skip_unchanged_row_maximum(source, unit_alpha=False):
    start = source.index(".Ltmp0:\n")
    reduction = source.index("\t;;#ASMSTART\n", start)
    end = source.index(".Ltmp1:\n", reduction)
    original = source[reduction:end]
    if original.count("v_max_f32_dpp") != 40:
        raise ValueError("Unexpected full-tile row maximum reduction")
    old_maxima = (116, 118, 120, 122, 123, 126, 128, 130)
    reduced = (117, 119, 121, 125, 127, 129, 131, 124)
    guard = "\ts_mov_b64 s[2:3], exec\n"
    if unit_alpha:
        guard += ("\tv_max3_f32 v217, v116, v118, v120\n"
                  "\tv_max3_f32 v216, v122, v123, v126\n"
                  "\tv_max3_f32 v217, v217, v128, v130\n"
                  "\tv_max_f32_e32 v217, v217, v216\n"
                  "\tv_cmpx_gt_f32_e32 0x7f800000, v217\n")
    guard += "".join(f"\tv_cmpx_lt_f32_e32 v{local}, v{old}\n"
                     for local, old in zip(range(97, 105), old_maxima, strict=True))
    guard += ("\ts_cmp_eq_u64 exec, s[2:3]\n"
              "\ts_mov_b64 exec, s[2:3]\n"
              "\ts_cbranch_scc0 .Lh3_reduce_changed_maximum\n")
    # Each local maximum is already strictly below the replicated prior
    # maximum, so the following max operations produce the same prior values.
    if unit_alpha:
        math_start = source.index("\tv_max_f32_e32 v117, v116, v117\n", end)
        math_end = source.index("\tv_or3_b32 v217, v116, v118, v120\n", math_start)
        math = source[math_start:math_end]
        fast = math
        for old, new in zip(old_maxima, reduced, strict=True):
            maximum = f"\tv_max_f32_e32 v{new}, v{old}, v{new}\n"
            difference = f"\tv_sub_f32_e32 v{old}, v{old}, v{new}\n"
            if fast.count(maximum) != 1 or fast.count(difference) != 1:
                raise ValueError("Unexpected online maximum and rescale operations")
            fast = fast.replace(maximum, f"\tv_mov_b32_e32 v{new}, v{old}\n").replace(difference, "")
        fast, count = re.subn(r"\tv_exp_f32_e32 v(?:18[89]|19[0-5]), v\d+\n", "", fast)
        if count != 8:
            raise ValueError("Unexpected online rescale exponent count")
        unit = "".join(f"\tv_mov_b32_e32 v{reg}, 1.0\n" for reg in range(188, 196))
        bypass = unit + fast + "\ts_mov_b32 s51, 1\n\ts_branch .Lh3_probability_values_ready\n"
        fallback = ".Lh3_reduce_changed_maximum:\n\ts_mov_b32 s51, 0\n"
        branch = "\ts_mov_b64 s[2:3], exec\n\tv_cmpx_eq_u32_e32 1.0, v188\n"
        suffix = source[math_end:]
        if suffix.count(branch) != 1:
            raise ValueError("Unexpected matrix rescale branch")
        suffix = suffix.replace(branch, "\ts_cmp_eq_u32 s51, 1\n"
                                "\ts_cbranch_scc1 .Lh3_pv_rescale_complete\n" + branch)
        return (source[:reduction] + guard + bypass + fallback + original + source[end:math_end]
                + ".Lh3_probability_values_ready:\n" + suffix)
    bypass = "".join(f"\tv_mov_b32_e32 v{dest}, v{local}\n"
                     for local, dest in zip(range(97, 105), reduced, strict=True))
    return (source[:reduction] + guard + bypass + "\ts_branch .Ltmp1\n"
            + ".Lh3_reduce_changed_maximum:\n" + original + source[end:])


def defer_row_sum_reduction(source):
    start = source.index(".Ltmp2:\n")
    end = source.index(".Ltmp3:\n", start)
    region = source[start:end]
    accumulators = (150, 152, 153, 154, 155, 156, 157, 151)
    totals = (130, 128, 126, 123, 122, 120, 118, 116)
    accumulator_by_input = dict(zip(range(97, 105), accumulators, strict=True))
    blocks = re.findall(r"\t;;#ASMSTART\n.*?\t;;#ASMEND\n", region, re.S)
    if len(blocks) != 2 or sum(block.count("v_add_f32_dpp") for block in blocks) != 40:
        raise ValueError("Unexpected full-tile row sum reduction")
    initial_exchange = re.compile(r"(\tv_add_f32_dpp v\d+, )v(\d+), v\2( row_ror:8 .+\n)")

    def use_partial_accumulator(match):
        accumulator = accumulator_by_input[int(match[2])]
        return f"{match[1]}v{accumulator}, v{accumulator}{match[3]}"

    final_reduction, count = initial_exchange.subn(use_partial_accumulator, "".join(blocks))
    if count != 8:
        raise ValueError("Unexpected initial lane exchanges")
    for block in blocks:
        region = region.replace(block, "")
    source = source[:start] + region + source[end:]

    transfers = []
    for index, (accumulator, total) in enumerate(zip(accumulators, totals, strict=True)):
        init = f"\tv_mov_b32_e32 v{accumulator}, 1.0\n"
        full_tile_update = f"\tv_fma_f32 v{accumulator}, v{accumulator}, v{188 + index}, v{total}\n"
        if source.count(init) != 1 or source.count(full_tile_update) != 1:
            raise ValueError("Unexpected full-tile row sum state")
        # A logical row spans 16 lanes. Divide its initial mass over them.
        source = source.replace(init, f"\tv_mov_b32_e32 v{accumulator}, 0x3d800000\n")
        source = source.replace(full_tile_update, full_tile_update.replace(f", v{total}\n", f", v{97 + index}\n"))
        transfers.append(f"\tv_mov_b32_e32 v{total}, v{accumulator}\n")

    exit_label = ".Lh3_folded_sum_exit:\n"
    exit_start = source.index(exit_label) + len(exit_label)
    transfer = "".join(transfers)
    if not source.startswith(transfer, exit_start):
        raise ValueError("Unexpected handoff to the masked tail")
    return source[:exit_start] + final_reduction + source[exit_start + len(transfer):]


def build(reference, package, output, mode):
    from songshan_h3.compiler_compat import configure_hygon_compiler
    from triton.backends.amd.compiler import HIPBackend
    from triton.backends.compiler import GPUTarget

    data = (reference / f"{STEM}.amdgcn").read_bytes()
    upstream_sha = hashlib.sha256(data).hexdigest()
    normalized = DEBUG_DIRECTORY.sub(rb'\1"<directory>" ', data)
    if upstream_sha != REFERENCE and hashlib.sha256(normalized).hexdigest() != REFERENCE_WITHOUT_DEBUG_DIRECTORIES:
        raise ValueError("Unexpected upstream packed attention assembly")
    record = json.loads((package / MANIFEST).read_text())
    image = (package / f"{STEM}.hsaco").read_bytes()
    if hashlib.sha256(image).hexdigest() != record["packed_strides"]["hsaco_sha256"]:
        raise ValueError("Packed host package does not match its build record")
    if (reference / f"{STEM}.hsaco").read_bytes() != image:
        raise ValueError("Packed host package does not match the upstream image")
    if ".Lh3_prob_rounding_complete:" not in data.decode():
        raise ValueError("Missing probability rounding guard")
    if mode == "scale":
        source = tune_scale_check(data.decode())
    elif mode == "waits":
        source = remove_redundant_waits(data.decode())
    elif mode.startswith("cache-"):
        _, group, flags = mode.split("-", 2)
        source = tune_copy_cache(data.decode(), group, flags)
    elif mode in {"round-outline", "round-interleave"}:
        source = tune_rounding_schedule(data.decode(), interleave=mode == "round-interleave")
    elif mode == "pv-issue":
        source = tune_pv_issue(data.decode())
    elif mode == "qk-group4":
        source = tune_qk_group(data.decode())
    elif mode == "unit-exp":
        source = tune_unit_exponent(data.decode())
    elif mode in {"pv-overlap-v", "pv-overlap-kv", "pv-overlap-both"}:
        source = load_pv_probabilities_directly(data.decode())
        if mode in {"pv-overlap-v", "pv-overlap-both"}:
            source = overlap_pv_value_reads(source)
        if mode in {"pv-overlap-kv", "pv-overlap-both"}:
            source = tune(source, compact=True, early=True)
    elif mode in {"pv-register-k", "pv-register-kv"}:
        source = stage_next_tile_in_registers(load_pv_probabilities_directly(data.decode()),
                                              include_value=mode == "pv-register-kv")
    elif mode in {"pv-reuse-zero", "pv-pair-add", "pv-reuse-zero-and-pair-add"}:
        source = load_pv_probabilities_directly(data.decode(), swizzle_banks=True)
        if mode != "pv-pair-add":
            source = reuse_qk_zero_accumulator(source)
        if mode != "pv-reuse-zero":
            source = pair_pv_row_additions(source)
    elif mode in {"pv-unchanged-max", "pv-unchanged-max-unit", "pv-deferred-sum"}:
        source = load_pv_probabilities_directly(data.decode(), swizzle_banks=True)
        source = pair_pv_row_additions(reuse_qk_zero_accumulator(source))
        source = skip_unchanged_row_maximum(source, unit_alpha=mode != "pv-unchanged-max")
        if mode == "pv-deferred-sum":
            source = defer_row_sum_reduction(source)
    elif mode in {"pv-prob-direct", "pv-prob-wave", "pv-prob-read2", "pv-prob-read128", "pv-prob-swizzle"}:
        source = load_pv_probabilities_directly(data.decode(), wave_local=mode == "pv-prob-wave",
                                               paired_reads=mode == "pv-prob-read2",
                                               wide_reads=mode == "pv-prob-read128",
                                               swizzle_banks=mode == "pv-prob-swizzle")
    elif mode.startswith("prio-"):
        source = prioritize_matrix_waves(data.decode(), mode[5:])
    elif mode.startswith("p"):
        bit, _, placement = mode[1:].partition("-")
        swizzle_bits = {"swizzle": (2, 6), "early-pack": (2, 6), "pack-only": (2, 6),
                        "bank6": (6,)}.get(placement, ())
        source = tune_probability_layout(data.decode(), int(bit), hoist=bool(placement),
                                         dual=placement == "dual" or bool(swizzle_bits),
                                         swizzle_bits=swizzle_bits,
                                         early_pack=placement in {"early-pack", "pack-only", "bank6"})
        if placement == "early-pack":
            source = remove_redundant_waits(source)
    else:
        source = tune(data.decode(), compact=mode != "early", early=mode != "compact")
    configure_hygon_compiler()
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    options = backend.parse_options(dict(num_warps=4, num_stages=1, kpack=2))
    image = backend.make_hsaco(source, {}, options)
    record["packed_strides"]["hsaco_sha256"] = hashlib.sha256(image).hexdigest()
    record["experiment"]["packed_prefetch_retune"] = {"mode": mode, "upstream_assembly": upstream_sha}
    output.mkdir()
    for file in package.iterdir():
        if file.is_file() and file.name not in {f"{STEM}.hsaco", MANIFEST, f"{STEM}.amdgcn"}:
            shutil.copy2(file, output / file.name)
    (output / f"{STEM}.hsaco").write_bytes(image)
    (output / f"{STEM}.amdgcn").write_text(source)
    (output / MANIFEST).write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("compact", "early", "both", "scale", "waits", "p7", "p12", "p7-hoist",
                                         "p12-hoist", "p7-dual", "p7-swizzle", "p7-early-pack", "p7-pack-only",
                                         "p7-bank6", "cache-k-glc", "cache-v-glc", "cache-kv-glc", "cache-kv-slc",
                                         "round-outline", "round-interleave", "pv-issue", "qk-group4", "unit-exp",
                                         "prio-qk", "prio-pv", "prio-both", "pv-prob-direct", "pv-prob-wave",
                                         "pv-prob-read2", "pv-prob-read128", "pv-prob-swizzle", "pv-overlap-v",
                                         "pv-overlap-kv", "pv-overlap-both", "pv-register-k", "pv-register-kv",
                                         "pv-reuse-zero", "pv-pair-add", "pv-reuse-zero-and-pair-add",
                                         "pv-unchanged-max", "pv-unchanged-max-unit", "pv-deferred-sum"))
    args = parser.parse_args()
    build(args.reference, args.package, args.output, args.mode)
