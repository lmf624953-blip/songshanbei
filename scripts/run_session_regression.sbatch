#!/usr/bin/env bash
#SBATCH --job-name=h3-session-regression
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/session-regression-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/h3_infer.py batch --model-path="$model_path" \
    --cases=samples/session_regression/cases.json \
    --output-dir="outputs/session_regression/${SLURM_JOB_ID}"
