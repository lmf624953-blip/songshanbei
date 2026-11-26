#!/usr/bin/env bash
#SBATCH --job-name=h3-stable-audio-cache
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/stable-audio-cache-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-stable-audio.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-stable-lifetime/src${PYTHONPATH:+:$PYTHONPATH}"
output="outputs/stable_audio_cache/${SLURM_JOB_ID}"
mkdir -p "$output"
export NINETOOTHED_CACHE_DIR="$PWD/$output/cache/ninetoothed"
export TRITON_CACHE_DIR="$PWD/$output/cache/triton"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/check_attention_bridge.py --devices=0 --policy=score-fp32-kpack2-causal --output="$output/attention.json"
python -u scripts/check_scheduler_kernel.py --output="$output/scheduler.json"
python -u experiments/run_stable_factory_experiment.py --report="$output/first-factory.json" \
    scripts/check_audio_decoder_math.py --model-path="$model_path" --output="$output/first-audio.json"
python -u experiments/snapshot_triton_cache.py "$TRITON_CACHE_DIR" "$output/cache-before-second.json"
python -u experiments/run_stable_factory_experiment.py --report="$output/second-factory.json" --jitter=500 \
    scripts/check_audio_decoder_math.py --model-path="$model_path" --output="$output/second-audio.json"
python -u experiments/snapshot_triton_cache.py "$TRITON_CACHE_DIR" "$output/cache-after-second.json"
