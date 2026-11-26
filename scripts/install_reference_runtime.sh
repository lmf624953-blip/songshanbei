#!/usr/bin/env bash
set -eo pipefail
main_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$main_root/env/machine.local.sh"
reference_root="$SONGSHAN_STORAGE/runtime/reference-project"
reference_python="$SONGSHAN_STORAGE/runtime/reference-python310/bin/python"
cd "$reference_root"
if [[ ! -x .venv/bin/python ]]; then
    "$reference_python" -m venv .venv
fi
export PIP_CACHE_DIR="$main_root/.cache/pip"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PATH="$main_root/.local/bin:$PATH"
.venv/bin/python scripts/prepare_native_runtime.py
.venv/bin/python -m pip install --no-compile -c env/inference-constraints.txt \
    -r env/deployment-requirements.txt downloads/vendor/*.whl
source scripts/activate.sh
python scripts/prepare_triton_compat.py --apply
python -m pip install --no-compile --no-build-isolation -c env/inference-constraints.txt \
    -e "$SONGSHAN_STORAGE/sources/ninetoothed" \
    -e "$SONGSHAN_STORAGE/sources/ntops" \
    -e "$SONGSHAN_STORAGE/sources/diffusers"
python -m pip install --no-compile --no-deps --index-url https://download.pytorch.org/whl/cpu \
    'torchvision==0.24.0+cpu'
python -m pip check
python scripts/check_inference_dependencies.py
python -m pip freeze > "$main_root/artifacts/reference-python310-freeze.txt"
