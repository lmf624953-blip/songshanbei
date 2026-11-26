#!/usr/bin/env bash
#SBATCH --job-name=h3-final-clean-candidate
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/final-candidate-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Run against a freshly rebuilt extracted release}"
# The real optimized CLI first runs public / square / public with clean-release
# checks, all-device native preflight, independent outputs and dispatch counts.
bash scripts/run_submission_candidate.sbatch
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-final-candidate.XXXXXXXX)"
runtime="$(python -c 'from pathlib import Path; from songshan_h3.runtime_profile import prepare; print(prepare(Path.cwd()))')"
export PYTHONPATH="$runtime/src${PYTHONPATH:+:$PYTHONPATH}"
output="$PWD/outputs/final_candidate/${SLURM_JOB_ID}"
mkdir -p "$output"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
# Fresh process and resident A/B/A/B: complete warmups, then four full requests.
python -u scripts/with_stable_kernel_names.py --report="$output/factories.json" \
    scripts/run_complete_paired_generation.py --model-path="$model_path" \
    --output-dir="$output/paired" --candidate=score-fp32-kpack2-causal \
    --candidate-modulation=ninetoothed-fused --no-profile-kernels
python - "$output" <<'PY'
import json
import os
from pathlib import Path
import sys
output=Path(sys.argv[1])
entry=Path('outputs/submission_candidate')/os.environ['SLURM_JOB_ID']
integration=json.loads((entry/'validation.json').read_text())
paired=json.loads((output/'paired/paired.json').read_text())
assert integration['completed'] and paired['completed']
assert len(paired['requests'])==6 and all(r['video_specs_passed'] for r in paired['requests'])
report=dict(completed=True,clean_release_build_verified=True,official_acceptance=False,
    integration_report=str((entry/'session.json').resolve()),
    paired_report=str((output/'paired/paired.json').resolve()),
    median_request_seconds=paired['median_request_seconds'],paired_speedup=paired['paired_speedup'])
(output/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
PY
