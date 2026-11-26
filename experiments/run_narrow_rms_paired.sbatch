#!/usr/bin/env bash
#SBATCH --job-name=h3-narrow-rms-paired-tp4
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=dcu:4
#SBATCH --mem=225G
#SBATCH --time=03:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/narrow-rms-paired-tp4-%j.log
set -eo pipefail
project="${H3_PROJECT_ROOT:?Set the frozen full candidate project}"
experiment=/public/home/zhanghengyu2/songshan/experiments
cd "$project"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-narrow-rms-paired.XXXXXXXX)"
runtime="$(python -c 'from pathlib import Path; from songshan_h3.runtime_profile import prepare; print(prepare(Path.cwd()))')"
export PYTHONPATH="$runtime/src${PYTHONPATH:+:$PYTHONPATH}"
output="$PWD/outputs/narrow_rms_paired/${SLURM_JOB_ID}"
mkdir -p "$output"
python -u "$experiment/check_narrow_rms_bridge.py" --devices=0,1,2,3 --output="$output/preflight.json"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/with_stable_kernel_names.py --report="$output/factories.json" \
    "$experiment/run_narrow_rms_paired.py" --model-path="$model_path" \
    --output-dir="$output/generation" --gpus=0,1,2,3
