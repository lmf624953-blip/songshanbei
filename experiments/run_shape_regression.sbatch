#!/usr/bin/env bash
# Additional configuration coverage, never a reduced-work performance baseline.
#SBATCH --job-name=h3-shape-regression
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=dcu:4
#SBATCH --mem=225G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/shape-regression-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Use the clean rebuilt project}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-shape-regression.XXXXXXXX)"
output="$PWD/outputs/shape_regression/${SLURM_JOB_ID}"
mkdir -p "$output"
export TRITON_CACHE_DIR="$output/backend-cache"
export H3_KERNEL_FACTORY_REPORT="$output/factories.json"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/h3_optimized.py batch --gpus=0,1,2,3 --model-path="$model_path" \
    --cases=/public/home/zhanghengyu2/songshan/samples/shape_regression/cases.json --output-dir="$output"
python - "$output" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
output=Path(sys.argv[1])
session=output/'session.json'
report=json.loads(session.read_text())
assert report['completed'] and len(report['requests'])==3
assert all(r['video_specs_passed'] and not r['generated_results_reused'] for r in report['requests'])
assert all(r['normalization_policy']=='ninetoothed-narrow' for r in report['requests'])
validation=dict(completed=True,source_session=str(session),
    source_session_sha256=hashlib.sha256(session.read_bytes()).hexdigest(),
    scope='Additional canvases, durations, seeds and prompts; no quality reference for these configurations',
    performance_claim=False,official_acceptance=False)
(output/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
PY
