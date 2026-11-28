#!/usr/bin/env bash
# 只复制已验收组件并补入进程调度，独立资格与选版分开处理。
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=$(cd -- "$here/../../../.." && pwd)
reference=$(realpath -- "${1:?需要稳定发布目录}")
experiment=$(realpath -- "${2:?需要完整资格实验目录}")
output=$(realpath -m -- "${3:?需要新发布目录}")
export IFAB_AFS_HOME="$code/runtime" H3_AUTOTUNE_CODE_ROOT="$code"
source "$IFAB_AFS_HOME/scripts/unified_dog_env.sh"
source "$code/optimization/load-candidate-config.sh" "$reference/candidate.env"
python "$here/package-release.py" "$reference" "$experiment" "$output"
