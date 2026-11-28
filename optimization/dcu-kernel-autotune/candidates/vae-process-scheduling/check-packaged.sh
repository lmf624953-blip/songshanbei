#!/usr/bin/env bash
# 从新目录实际加载，连续生成两次完整公开A，检查进程调度未在包装中丢失。
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=$(cd -- "$here/../../../.." && pwd)
release=$(realpath -- "${1:?需要新发布目录}")
model=$(realpath -- "${2:?需要原模型目录}")
out=$(realpath -m -- "${3:?需要新输出目录}")
test ! -e "$out"
mkdir -- "$out"
trap 'printf "%s\n" "$?" > "$out/exit-code"' EXIT
export IFAB_AFS_HOME="$code/runtime" H3_AUTOTUNE_CODE_ROOT="$code"
source "$IFAB_AFS_HOME/scripts/unified_dog_env.sh"
source "$code/optimization/load-candidate-config.sh" "$release/candidate.env"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4
test "$H3_VAE_PROCESS_WORKERS" = 7
test -z "${H3_BENCH_JIT_CACHE:-}"
python - "$here" "$release" <<'PYCHECK'
from pathlib import Path
import hashlib,json,os,sys
here,release=map(Path,sys.argv[1:])
sys.path.insert(0,str(here.parent/'peer-sharded-norm-model'))
from model_identity import check
record=json.loads((release/'release.json').read_text())
assert record['kind']=='h3-vae-process-v1'
assert hashlib.sha256((release/'candidate.env').read_bytes()).hexdigest()==record['candidate_config_sha256']
assert all(os.environ.get(key)==value for key,value in record['components'].items())
identity=check(*(record['components'][name] for name in ('H3_PEER_SHARDED_NORM_BUILD','H3_ADALN_BUILD','H3_PEER_GATE_BUILD','H3_WIDE_NORM_INDEXED_BUILD')))
assert identity==record['identity']
for key,expected in record['binary_sha256'].items():
    component,name=key.split('/',1)
    assert hashlib.sha256((Path(record['components'][component])/name).read_bytes()).hexdigest()==expected,key
code=here.parents[3]
for name,expected in record['runtime_source_sha256'].items():
    assert hashlib.sha256((code/name).read_bytes()).hexdigest()==expected,name
print('发布配置、执行源码及所有已记录SO/HSACO身份通过')
PYCHECK
python "$here/check-imports.py" "$out/import-preflight.json"
python "$here/check-ipc.py" "$out/ipc-preflight.json" > "$out/ipc-preflight.log" 2>&1
bash "$code/optimization/run-resident-measurement.sh" indexed "$out/sequence" \
    --model "$model" --sequence A,A --vae-process-variants on,on
python "$here/check-packaged.py" "$release" "$out"
