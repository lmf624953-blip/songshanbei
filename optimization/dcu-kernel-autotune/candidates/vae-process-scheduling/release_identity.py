"""只读核对VAE发布配置、执行源码与全套设备二进制。"""
import hashlib
import json
import os
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(release, code=None):
    release = Path(release).resolve(strict=True)
    code = Path(code).resolve(strict=True) if code else Path(__file__).resolve().parents[4]
    record = json.loads((release / 'release.json').read_text())
    if record['kind'] != 'h3-vae-process-v1':
        raise ValueError('需要VAE七进程发布目录')
    if digest(release / 'candidate.env') != record['candidate_config_sha256']:
        raise ValueError('发布配置发生变化')
    if not all(os.environ.get(key) == value for key, value in record['components'].items()):
        raise ValueError('加载的运行组件与发布目录不一致')
    expected = dict(H3_VAE_PROCESS_WORKERS='7', H3_PY_ATTENTION_FP32_SCALE='1', H3_VAE_DEVICES='0,1',
                    H3_VAE_DETERMINISTIC_ENCODE='1', H3_ENCODER_INITIAL_CACHE='512', H3_ENCODER_TP_COUNT='4')
    if not all(os.environ.get(key) == value for key, value in expected.items()):
        raise ValueError('进程调度、attention或编码器配置不符')
    if os.environ.get('H3_BENCH_JIT_CACHE') or os.environ.get('H3_VAE_CACHE_REPLICAS'):
        raise ValueError('本发布未启用额外缓存优化')
    sys.path.insert(0,str(code/'optimization/dcu-kernel-autotune/candidates/peer-sharded-norm-model'))
    from model_identity import check as model_check
    identity = model_check(*(record['components'][name] for name in (
        'H3_PEER_SHARDED_NORM_BUILD','H3_ADALN_BUILD','H3_PEER_GATE_BUILD','H3_WIDE_NORM_INDEXED_BUILD')))
    if identity != record['identity']:
        raise ValueError('实际native、模型桥或设备镜像身份不符')
    for key, expected in record['binary_sha256'].items():
        component,name=key.split('/',1)
        if digest(Path(record['components'][component])/name) != expected:
            raise ValueError('设备组件变化：'+key)
    for name,expected in record['runtime_source_sha256'].items():
        if digest(code/name) != expected:
            raise ValueError('执行源码变化：'+name)
    return dict(identity=identity, binary_artifacts_checked=len(record['binary_sha256']),
                runtime_sources_checked=len(record['runtime_source_sha256']),
                qualified=record['qualified'], selected=record['selected'])
