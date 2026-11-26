#!/usr/bin/env bash
# Run after configure_release.py in a freshly extracted release.
set -eo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
source env/machine.local.sh
mkdir -p logs artifacts
export PIP_NO_INDEX=1
export PIP_FIND_LINKS="$project_root/downloads/wheelhouse"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
bash scripts/restore_dependencies.sh
bash scripts/restore_xmake.sh
bash scripts/build_frameworks.sh --check
bash scripts/build_frameworks.sh
source scripts/activate.sh
python scripts/verify_local_model.py "$SONGSHAN_STORAGE/models/MiniMax-H3"
python scripts/prepare_public_sample.py --check
python scripts/check_model_components.py
python scripts/check_request_validation.py
python - <<'PY'
import json,sys
from pathlib import Path
Path('artifacts/offline-rebuild.json').write_text(json.dumps(dict(
    cpu_build_passed=True, model_hashes_passed=True, preprocessing_passed=True,
    input_validation_passed=True,device_execution_pending=True, python=sys.version),indent=2)+'\n')
PY
