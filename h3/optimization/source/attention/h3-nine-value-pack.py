"""Materialize the packed attention V layout through NineToothed."""

import ninetoothed as nt
import ninetoothed.language as ntl


def arrange(source, output):
    return source.tile((1, 32, 128)), output.tile((1, 32, 128))


def pack(source, output):
    head = output.offsets(0)[:, None, None]
    row = output.offsets(1)[None, :, None]
    col = output.offsets(2)[None, None, :]
    rows = source.source.shape[1]
    group = row % 32
    upper = (col >> 6) & 1
    feature = group * 4 + 2 * upper + ((col >> 5) & 1)
    token = (col & 31) ^ ((group & 3) * 8) ^ (upper * 4)
    covered = row < (rows // 32) * 32
    src_row = ntl.where(covered, row - group + token, row)
    src_col = ntl.where(covered, feature, col)
    address = (source.source.data_ptr() + head * source.source.stride(0)
               + src_row * source.source.stride(1) + src_col * source.source.stride(2))
    output = ntl.load(address, mask=row < rows, other=0)


def scatter(source, output):
    head = source.offsets(0)[:, None, None]
    row = source.offsets(1)[None, :, None]
    col = source.offsets(2)[None, None, :]
    rows = source.source.shape[1]
    group = col >> 2
    upper = (col >> 1) & 1
    token = row % 32
    packed_col = upper * 64 + (col & 1) * 32 + (token ^ ((group & 3) * 8) ^ (upper * 4))
    covered = row < (rows // 32) * 32
    packed_row = ntl.where(covered, row - token + group, row)
    output.source[head, packed_row, ntl.where(covered, packed_col, col)] = source


def make(scatter_order=False):
    from songshan_h3.compiler_compat import configure_hygon_compiler

    configure_hygon_compiler()
    tensors = tuple(nt.Tensor(shape=(7, None, 128), dtype=nt.bfloat16) for _ in range(2))
    return nt.make(arrange, scatter if scatter_order else pack, tensors,
                   kernel_name="h3_packed_value_scatter" if scatter_order else "h3_packed_value",
                   num_warps=4, num_stages=1, max_num_configs=1,
                   backend="triton", platform="hygon-bw1000")
