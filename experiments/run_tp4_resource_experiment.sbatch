#!/usr/bin/env bash
#SBATCH --job-name=h3-tp4-resource
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=dcu:4
#SBATCH --mem=225G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/tp4-resource-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-tp4.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-lifetime/src${PYTHONPATH:+:$PYTHONPATH}"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/h3_infer.py batch --gpus=0,1,2,3 --model-path="$model_path" \
    --attention-policy=score-fp32-kpack2-causal --auxiliary-math-policy=ninetoothed-aux \
    --vae-math-policy=ninetoothed-fl2va-vae-streaming \
    --cases=artifacts/tp4-cases.json --output-dir="outputs/tp4_resource/${SLURM_JOB_ID}"
