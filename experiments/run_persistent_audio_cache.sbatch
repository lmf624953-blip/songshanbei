#!/usr/bin/env bash
#SBATCH --job-name=h3-persistent-audio-cache
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/persistent-audio-cache-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-persistent-audio.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-jit-reload/src${PYTHONPATH:+:$PYTHONPATH}"
output="outputs/persistent_audio_cache/${SLURM_JOB_ID}"
mkdir -p "$output"
export NINETOOTHED_CACHE_DIR="$PWD/$output/nt-cache"
export TRITON_CACHE_DIR="$PWD/$output/triton-cache"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u experiments/with_persistent_factories.py --report="$output/first-factories.json" \
    --cache="$output/factory-cache" scripts/check_audio_decoder_math.py \
    --model-path="$model_path" --output="$output/first-audio.json"
python -u experiments/with_persistent_factories.py --report="$output/second-factories.json" \
    --cache="$output/factory-cache" --jitter=500 scripts/check_audio_decoder_math.py \
    --model-path="$model_path" --output="$output/second-audio.json"
python -u scripts/with_stable_kernel_names.py --report="$output/control-factories.json" \
    scripts/check_audio_decoder_math.py --model-path="$model_path" --output="$output/control-audio.json"
