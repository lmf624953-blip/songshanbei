#!/usr/bin/env bash
# 从重建的行分片组件创建待验七进程发布；不需要本账号历史视频或资格目录。
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
code=$(cd -- "$here/../../../.." && pwd)
reference=$(realpath -- "${1:?需要行分片发布目录}")
output=$(realpath -m -- "${2:?需要新发布目录}")
export IFAB_AFS_HOME="$code/runtime" H3_AUTOTUNE_CODE_ROOT="$code"
source "$IFAB_AFS_HOME/scripts/unified_dog_env.sh"
source "$code/optimization/load-candidate-config.sh" "$reference/candidate.env"
python "$here/bootstrap-release.py" "$reference" "$output"
