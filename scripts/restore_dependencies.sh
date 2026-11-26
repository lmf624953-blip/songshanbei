#!/usr/bin/env bash
# Restore the pinned runtime from the retained sources and local vendor wheels.
set -eo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$project_root/env/machine.local.sh"
cd "$project_root"
mkdir -p logs artifacts
python_base="${SONGSHAN_PYTHON_BASE:-$SONGSHAN_STORAGE/runtime/python311/bin/python}"
if [[ ! -x "$python_base" ]]; then
    echo "Create the project Python 3.11.17 base environment first" >&2
    exit 1
fi
if [[ ! -x .venv/bin/python ]]; then
    "$python_base" -m venv .venv
fi
export PIP_CACHE_DIR="$project_root/.cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
.venv/bin/python scripts/prepare_native_runtime.py
.venv/bin/python scripts/prepare_native_headers.py
.venv/bin/python -m pip install -c env/inference-constraints.txt \
    -r env/deployment-requirements.txt \
    ./downloads/vendor/torch-2.9.0+das.opt1.dtk2604-cp311-cp311-manylinux_2_28_x86_64.whl \
    ./downloads/vendor/triton-3.5.1+das.opt1.dtk2604.torch290-cp311-cp311-manylinux_2_28_x86_64.whl
source scripts/activate.sh
python scripts/prepare_triton_compat.py --apply
python scripts/prepare_triton_compat.py --check
python - <<'PY'
import json, os, subprocess
from pathlib import Path
root = Path(os.environ['SONGSHAN_ROOT'])
base = Path(os.environ['SONGSHAN_STORAGE']) / 'sources'
for name, pin in json.loads((root / 'env/source-pins.json').read_text()).items():
    actual = subprocess.check_output(['git', '-C', str(base / name), 'rev-parse', 'HEAD'], text=True).strip()
    if actual != pin['commit']:
        raise SystemExit(f'{name}: source revision mismatch; retained for inspection')
PY
python scripts/prepare_ninetoothed.py
python -m pip install --no-build-isolation -c env/inference-constraints.txt \
    -e "$project_root/sources/ninetoothed-build" \
    -e "$SONGSHAN_STORAGE/sources/ntops" \
    -e "$SONGSHAN_STORAGE/sources/diffusers"
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu \
    'torchvision==0.24.0+cpu'
python -m pip check
python scripts/check_inference_dependencies.py
