#!/usr/bin/env bash
# 同实例八次完整A，只切换VAE；预热、三组配对和首次进程时间分别保留。
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=${H3_AUTOTUNE_CODE_ROOT:-$(cd -- "$here/../../../.." && pwd)}
release=$(realpath -- "${1:?需要VAE发布目录}")
model=$(realpath -- "${2:?需要原权重目录}")
out=$(realpath -m -- "${3:?需要新输出目录}")
test ! -e "$out"
test -r "$model/model_index.json"
export IFAB_AFS_HOME="$code/runtime" H3_AUTOTUNE_CODE_ROOT="$code"
source "$IFAB_AFS_HOME/scripts/unified_dog_env.sh"
source "$code/optimization/load-candidate-config.sh" "$release/candidate.env"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4
python - "$here" "$release" <<'PYIDENTITY'
import json,sys
sys.path.insert(0,sys.argv[1])
from release_identity import check
print(json.dumps(check(sys.argv[2]),ensure_ascii=False))
PYIDENTITY
mkdir -- "$out"
trap 'printf "%s\n" "$?" > "$out/exit-code"' EXIT
python "$here/check-imports.py" "$out/import-preflight.json"
python "$here/check-ipc.py" "$out/ipc-preflight.json" > "$out/ipc-preflight.log" 2>&1
cp -- "$release/release.json" "$out/release.json"
cp -- "$release/candidate.env" "$out/candidate.env"
bash "$code/optimization/run-resident-measurement.sh" indexed "$out/sequence" \
    --model "$model" --sequence A,A,A,A,A,A,A,A \
    --vae-process-variants off,on,off,on,on,off,off,on
python "$here/report-benchmark.py" "$out/sequence" "$out/benchmark.json"
