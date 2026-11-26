#!/usr/bin/env bash
#SBATCH --job-name=h3-video-encoder-canvas
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/video-encoder-canvas-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-video-encoder-canvas.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-lifetime/src${PYTHONPATH:+:$PYTHONPATH}"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u experiments/benchmark_video_encoder_canvas.py --model-path="$model_path" \
    --output="outputs/video_encoder_canvas/${SLURM_JOB_ID}/report.json"
