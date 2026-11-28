#!/usr/bin/env python3
"""九齿冻结注意力后端实验：重排P生产者并使用原生矩阵LDS读；默认只输出待编译源码。"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil


REFERENCE = 'a00cc85245e936216531503c3c1dfb57293d00d907dd517b4b1b6c8932f8a3cd'
OFFSETS = (0,8,256,264,4096,4104,4352,4360,768,776,512,520,4864,4872,4608,4616)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(source):
    lines=source.splitlines()
    first=lines.index('\tv_and_b32_e32 v132, 15, v0')
    last=lines.index('\tv_xor_b32_e32 v218, 0x310, v132',first)+1
    assert last-first==23
    lines[first:last]=[
        '\tv_and_b32_e32 v132, 15, v0',
        '\tv_lshlrev_b32_e32 v132, 4, v132',
        '\tv_and_b32_e32 v146, 48, v0',
        '\tv_lshrrev_b32_e32 v146, 3, v146',
        '\tv_or_b32_e32 v132, v132, v146',
        '\tv_and_b32_e32 v146, 0xc0, v0',
        '\tv_lshl_or_b32 v132, v146, 4, v132',
        '\tv_and_b32_e32 v133, 60, v0',
        '\tv_lshlrev_b32_e32 v133, 2, v133',
        '\tv_and_b32_e32 v147, 0xc0, v0',
        '\tv_lshl_or_b32 v133, v147, 4, v133',
        '\tv_and_b32_e32 v147, 1, v0',
        '\tv_lshl_or_b32 v133, v147, 9, v133',
        '\tv_lshrrev_b32_e32 v147, 1, v0',
        '\tv_xor_b32_e32 v147, v0, v147',
        '\tv_and_b32_e32 v147, 1, v147',
        '\tv_lshl_or_b32 v133, v147, 8, v133',
        '\tv_add_u32_e32 v147, 4096, v133',
    ]
    stores=[i for i,line in enumerate(lines) if line.startswith('\tds_write_b16_d16_hi ')]
    assert len(stores)==32 and stores[:16]==list(range(stores[0],stores[0]+16))
    for index,position in enumerate(stores[:16]):
        match=re.fullmatch(r'\tds_write_b16_d16_hi v\d+, (v\d+)(?: offset:\d+)?',lines[position])
        assert match
        suffix=f' offset:{OFFSETS[index]}' if OFFSETS[index] else ''
        lines[position]=f'\tds_write_b16_d16_hi v132, {match[1]}{suffix}'
    first=lines.index('\tds_read_b64 v[122:123], v133')
    assert lines[first:first+4]==[
        '\tds_read_b64 v[122:123], v133','\tds_read_b64 v[182:183], v147',
        '\tds_read_b64 v[184:185], v133 offset:4096','\tds_read_b64 v[186:187], v147 offset:4096']
    end=lines.index('.LBB0_20:',first)
    renamed=0
    for position in range(first,end):
        if lines[position].startswith('\tv_mmac_f32_16x16x16_bf16 ') and 'v[182:183]' in lines[position]:
            lines[position]=lines[position].replace('v[182:183]','v[124:125]')
            renamed+=1
    assert renamed==8
    lines[first:first+4]=['\tds_read_m32x16_b16 v[122:125], v133',
                          '\tds_read_m32x16_b16 v[184:187], v147']
    result='\n'.join(lines)+'\n'
    assert result[result.index('.LBB0_20:'):]==source[source.index('.LBB0_20:'):]
    old=[line for line in source.splitlines() if line.startswith('\tv_mmac_')]
    new=[line for line in result.splitlines() if line.startswith('\tv_mmac_')]
    assert len(old)==len(new)==128
    differences=[(left,right) for left,right in zip(old,new) if left!=right]
    assert len(differences)==8 and all(left.replace('v[182:183]','v[124:125]')==right for left,right in differences)
    assert source.count('\ts_barrier\n')==result.count('\ts_barrier\n')==8
    # 不改变FP32/BF16算术或其次序，只改变地址、存取方式和上述同值寄存器名。
    floating=re.compile(r'\tv_(?:pk_|)(?:add|sub|mul|fma|max|min|exp|rcp|cvt|cmp)[^\s]*_f(?:32|16)\b')
    assert [line for line in source.splitlines() if floating.match(line)]==[line for line in result.splitlines() if floating.match(line)]
    assert not re.search(r'\bv(?:217|218)\b',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('proof',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--compile',action='store_true')
    args=parser.parse_args()
    assert not args.output.exists()
    assert digest(args.reference/'dense-attention-packed.hsaco')==REFERENCE
    proof=json.loads(args.proof.read_text())
    assert proof['allocated_bf16_elements']==4096 and proof['producer_address_variants']==1
    source=(args.reference/'dense-attention-packed.amdgcn').read_text()
    changed=transform(source)
    args.output.mkdir()
    (args.output/'candidate.amdgcn').write_text(changed)
    result=dict(scope='九齿编译后端P生产者布局实验；未通过数值校验前禁止进入模型',
        reference_packed_sha256=REFERENCE,proof_sha256=digest(args.proof),
        builder_sha256=digest(Path(__file__).resolve()),assembly_sha256=digest(args.output/'candidate.amdgcn'),
        shared_bytes=16384,producer_address_registers=1,full_p_reads_before=4,full_p_reads_after=2,
        retained_mmacs=128,retained_barriers=8,numerical_verification=False,performance_measured=False,
        destination_note='v124/v125在full P阶段覆盖前已死，tail入口前恢复/重定义；MMAC中原v182:183改名到同值v124:125',
        compiled=False)
    if args.compile:
        from songshan_h3.compiler_compat import configure_hygon_compiler
        from triton.backends.amd.compiler import HIPBackend
        from triton.backends.compiler import GPUTarget
        configure_hygon_compiler()
        backend=HIPBackend(GPUTarget('hip','gfx936',64))
        image=backend.make_hsaco(changed,{},backend.parse_options(dict(num_warps=4,num_stages=1,kpack=2)))
        for path in args.reference.iterdir():
            if path.is_file():shutil.copy2(path,args.output/path.name)
        (args.output/'dense-attention-packed.amdgcn').write_text(changed)
        (args.output/'dense-attention-packed.hsaco').write_bytes(image)
        record=json.loads((args.reference/'dense-attention-aot-build.json').read_text())
        record['packed_strides']['hsaco_sha256']=hashlib.sha256(image).hexdigest()
        result.update(compiled=True,hsaco_sha256=hashlib.sha256(image).hexdigest())
        record['experiment']['p_matrix_read']=result
        (args.output/'dense-attention-aot-build.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    (args.output/'transform.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
