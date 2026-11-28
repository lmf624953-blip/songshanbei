#!/usr/bin/env python3
"""从重建的行分片组件创建七进程待验发布；无需原账号实验或生成结果。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    reference=args.reference.resolve(strict=True);output=args.output.resolve()
    assert not output.exists()
    base=json.loads((reference/'release.json').read_text())
    assert base['kind']=='h3-peer-sharded-norm-v1'
    assert all(os.environ.get(key)==value for key,value in base['components'].items())
    expected=dict(H3_PY_ATTENTION_FP32_SCALE='1',H3_VAE_DEVICES='0,1',H3_VAE_DETERMINISTIC_ENCODE='1',
                  H3_ENCODER_INITIAL_CACHE='512',H3_ENCODER_TP_COUNT='4')
    assert all(os.environ.get(key)==value for key,value in expected.items())
    assert os.environ.get('H3_VAE_BATCH') in (None,'','1')
    assert not any(os.environ.get(key) for key in ('H3_VAE_PROCESS_WORKERS','H3_BENCH_JIT_CACHE','H3_VAE_CACHE_REPLICAS'))
    here=Path(__file__).resolve().parent;code=here.parents[3]
    subprocess.run([sys.executable,str(here.parent/'peer-sharded-norm-model/package-runtime.py'),str(output)],check=True)
    record=json.loads((output/'release.json').read_text())
    assert record['identity']==base['identity']
    binaries={}
    for component,folder in record['components'].items():
        for path in Path(folder).iterdir():
            if path.suffix in ('.so','.hsaco'):
                sha=digest(path)
                assert sha==digest(Path(base['components'][component])/path.name)
                binaries[component+'/'+path.name]=sha
    config=output/'candidate.env'
    config.write_text(config.read_text()+'export H3_VAE_PROCESS_WORKERS=7\n'
                      +'export H3_VAE_PROCESS_LOG_DIR='+shlex.quote(str(output/'workers'))+'\n')
    runtime_files=[here/name for name in ('bench.py','process_runtime.py','worker-entry.py')]
    runtime_files += [code/'optimization'/name for name in ('adaln/launch.py','adaln/accurate_attention.py',
                     'video_decode_parallel.py','run-optimized.sh','load-candidate-config.sh')]
    record.update(kind='h3-vae-process-v1',qualified=False,selected=False,
        comparison='accepted-sharded-vs-vae-process',reference_release=str(reference),base_identity=base['identity'],
        binary_sha256=binaries,runtime_source_sha256={str(path.relative_to(code)):digest(path) for path in runtime_files},
        candidate_config_sha256=digest(config),evidence={},wall=None,
        qualification_gates=dict(build_identity=True,resident=False,ordinary_default=False,multi_case_media=False,
            numeric=False,resource_stability=False,independent_trace=False,independent_pmc=False,
            packaged_runtime=False,unified_measurement_entry=False),
        bootstrap_source_sha256=digest(Path(__file__).resolve()),
        note='从源码重建组件组合而来；未复制原实验的资格、生成结果或计时，不自动选版。请先执行统一resident及普通入口验证。')
    (output/'qualification').mkdir()
    (output/'release.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(release=str(output),qualified=False,binary_artifacts=len(binaries)),ensure_ascii=False))


if __name__=='__main__':main()
