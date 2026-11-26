#!/usr/bin/env bash
#SBATCH --job-name=h3-runtime-lifetime
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/runtime-lifetime-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-runtime-lifetime.XXXXXXXX)"
output="outputs/runtime_lifetime/${SLURM_JOB_ID}"
python -u experiments/check_dry_run_lifetime.py --expect-retained --output="$output/control.json"
export PYTHONPATH="$PWD/sources/ninetoothed-lifetime/src${PYTHONPATH:+:$PYTHONPATH}"
python -u experiments/check_dry_run_lifetime.py --output="$output/patched.json"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u experiments/check_streaming_video_decode.py --model-path="$model_path" --full-canvas --output="$output/streaming.json"
