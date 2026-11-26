#!/usr/bin/env bash
#SBATCH --job-name=h3-video-encoder-regression
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/video-encoder-regression-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/run_auxiliary_regression.py --component=video-encoder --model-path="$model_path" \
    --output-dir="outputs/video_encoder_regression/${SLURM_JOB_ID}"
