#!/usr/bin/env bash
#SBATCH --job-name=h3-complete-paired
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/complete-paired-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-complete-paired.XXXXXXXX)"
runtime="$(python -c 'from pathlib import Path; from songshan_h3.runtime_profile import prepare; print(prepare(Path.cwd()))')"
export PYTHONPATH="$runtime/src${PYTHONPATH:+:$PYTHONPATH}"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
output="$PWD/outputs/complete_paired/${SLURM_JOB_ID}"
driver="${H3_COMPLETE_DRIVER:-$PWD/experiments/run_complete_paired.py}"
python -u scripts/with_stable_kernel_names.py --report="$output/factories.json" \
    "$driver" --model-path="$model_path" --output-dir="$output" \
    --candidate=score-fp32-kpack2-causal --candidate-modulation=ninetoothed-fused
