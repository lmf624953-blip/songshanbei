#!/usr/bin/env python3
"""只读已捕获矩阵读取映射，求原PV寄存器对对应的无别名P生产者布局。"""
import hashlib
import itertools
import json
from pathlib import Path
import sys


class Equations:
    def __init__(self):
        self.parent, self.offset = {}, {}

    def root(self, key):
        if key not in self.parent:
            self.parent[key], self.offset[key] = key, 0
        parent = self.parent[key]
        if parent != key:
            root, delta = self.root(parent)
            self.parent[key] = root
            self.offset[key] += delta
        return self.parent[key], self.offset[key]

    def add(self, left, right, difference):
        a, da = self.root(left)
        b, db = self.root(right)
        if a == b:
            return da - db == difference
        self.parent[a], self.offset[a] = b, difference - da + db
        return True


def target(tid):
    base = ((tid & 15) << 6) | ((tid & 192) << 4)
    base |= ((tid & 14) << 2) ^ ((tid & 48) >> 1)
    result = []
    for address in (base, base ^ 32, base + 4096, (base ^ 32) + 4096):
        result.extend([(address // 2, address // 2 + 1), (address // 2 + 2, address // 2 + 3)])
    return result


def solve(capture, groups):
    equations = Equations()
    labels = set()
    for tid in range(256):
        values = target(tid)
        for instruction, group in enumerate(groups):
            for slot, word in enumerate(group):
                for half in range(2):
                    item = slot * 2 + half
                    source = capture['source_lanes'][tid % 64][item] + (tid // 64) * 64
                    delta = capture['element_offsets'][tid % 64][item]
                    label = values[word][half]
                    labels.add(label)
                    if not equations.add(('value', label), ('base', instruction, source), delta):
                        return dict(status='contradictory-equations')
    components = {}
    for label in labels:
        root, offset = equations.root(('value', label))
        components.setdefault(root, []).append((label, offset))
    mapping, cursor = {}, 0
    for entries in sorted(components.values(), key=lambda group: min(label for label, _ in group)):
        offsets = [offset for _, offset in entries]
        if len(set(offsets)) != len(offsets):
            return dict(status='distinct-values-alias')
        minimum, maximum = min(offsets), max(offsets)
        cursor = (cursor + 7) // 8 * 8
        for label, offset in entries:
            mapping[label] = cursor + offset - minimum
        cursor += maximum - minimum + 1
    assert len(set(mapping.values())) == len(mapping)
    bases = {}
    for tid in range(256):
        values = target(tid)
        for instruction, group in enumerate(groups):
            for slot, word in enumerate(group):
                for half in range(2):
                    item = slot * 2 + half
                    source = capture['source_lanes'][tid % 64][item] + (tid // 64) * 64
                    delta = capture['element_offsets'][tid % 64][item]
                    base = mapping[values[word][half]] - delta
                    key = (instruction, source)
                    assert key not in bases or bases[key] == base
                    bases[key] = base
    assert labels == set(range(4096))
    zero = mapping[0]
    basis = [mapping[1 << bit] ^ zero for bit in range(12)]
    def affine(value):
        result = zero
        for bit in range(12):
            if value & (1 << bit):
                result ^= basis[bit]
        return result
    affine_ok = all(affine(label) == address for label, address in mapping.items())
    return dict(status='layout-solved', allocated_bf16_elements=cursor, unique_values=len(mapping),
                components=len(components), affine_binary_mapping=affine_ok,
                affine_zero=zero, affine_basis=basis if affine_ok else None,
                mapping=[mapping[index] for index in range(4096)],
                source_bases=[dict(instruction=i, lane=lane, bf16_address=address)
                              for (i, lane), address in sorted(bases.items())])


def main():
    source, output = map(Path, sys.argv[1:])
    assert not output.exists()
    data = json.loads(source.read_text())['matrix_analysis']['records']
    results, solutions = [], []
    for capture in data:
        for other in (1, 2, 3):
            first = (0, other)
            second = tuple(pair for pair in range(4) if pair not in first)
            words = [tuple(word for pair in group for word in (pair * 2, pair * 2 + 1))
                     for group in (first, second)]
            for permutation in itertools.permutations(range(4)):
                groups = [tuple(group[index] for index in permutation) for group in words]
                answer = solve(capture, groups)
                summary = dict(opcode=capture['opcode'], register_word_groups=groups,
                               **{key: value for key, value in answer.items() if key not in ('mapping', 'source_bases')})
                results.append(summary)
                if answer['status'] == 'layout-solved':
                    solutions.append(dict(opcode=capture['opcode'], register_word_groups=groups, **answer))
    result = dict(scope='CPU地址约束：两次矩阵读取、保留PV的32位寄存器对，仅同序4词排列；不代表所有布局搜索',
                  source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  solver_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  kernel_launched=False, model_changed=False, measured_speedup=False,
                  variants=len(results), results=results, solutions=solutions)
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(variants=len(results),solutions=len(solutions),
        statuses={status:sum(row['status']==status for row in results) for status in set(row['status'] for row in results)})))


if __name__ == '__main__':main()
