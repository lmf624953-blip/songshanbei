#!/usr/bin/env bash
#SBATCH --job-name=h3-vae-metadata-regression
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/full-vae-metadata-regression-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$PWD/sources/ninetoothed-plan-cache/src${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import ninetoothed; from pathlib import Path; assert Path(ninetoothed.__file__).resolve().is_relative_to(Path("sources/ninetoothed-plan-cache").resolve()), ninetoothed.__file__'
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
python -u scripts/run_auxiliary_regression.py --component=full-vae --optimized-decoder --model-path="$model_path" \
    --output-dir="outputs/full_vae_metadata_regression/${SLURM_JOB_ID}"
