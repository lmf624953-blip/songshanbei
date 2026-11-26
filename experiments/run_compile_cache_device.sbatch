#!/usr/bin/env bash
#SBATCH --job-name=h3-compile-cache-device
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/compile-cache-device-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-compile-cache-device.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-compile-cache/src${PYTHONPATH:+:$PYTHONPATH}"
output="outputs/compile_cache_device/${SLURM_JOB_ID}"
mkdir -p "$output"
python -u scripts/check_attention_bridge.py --devices=0 --policy=score-fp32-kpack2-causal --output="$output/attention.json"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/check_full_vae_math.py --optimized-decoder --resize-vision --stream-video \
    --operations video_decode vision_condition --model-path="$model_path" --output="$output/vae.json"
