#!/usr/bin/env bash
#SBATCH --job-name=h3-cached-entry-tp4
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=dcu:4
#SBATCH --mem=225G
#SBATCH --time=02:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/cached-entry-tp4-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Set the clean rebuilt candidate project}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-cached-entry.XXXXXXXX)"
output="$PWD/outputs/cached_entry/${SLURM_JOB_ID}"
mkdir -p "$output"
# Separate backend publication from simultaneously running release validation.
# Both fresh processes of this experiment use this same backend/program cache.
export TRITON_CACHE_DIR="$output/backend-cache"
export H3_KERNEL_PROGRAM_CACHE="$output/generated-programs"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
prompt="$(cat samples/minimax_h3_public/prompt.txt)"
for phase in first second; do
    export H3_KERNEL_FACTORY_REPORT="$output/$phase-factories.json"
    python -u /public/home/zhanghengyu2/songshan/scripts/h3_cached.py fl2va \
        --gpus=0,1,2,3 --model-path="$model_path" --text="$prompt" \
        --first-frame=samples/minimax_h3_public/first_frame.png --num-frames=124 --steps=50 \
        --height=768 --width=1344 --seed=42 --output="$output/$phase/video.mp4"
done
