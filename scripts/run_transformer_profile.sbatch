#!/usr/bin/env bash
#SBATCH --job-name=h3-warmed-kernel-profile
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/warmed-kernel-profile-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -u scripts/check_device_profiler.py
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/run_transformer_profile.py --model-path="$model_path" \
    --output-dir="outputs/warmed_kernel_profile/${SLURM_JOB_ID}"
