#!/usr/bin/env bash
#SBATCH --job-name=h3-paired-generation
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=04:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/paired-generation-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
profile_arguments=()
if [[ "${H3_PROFILE_KERNELS:-1}" == 1 ]]; then
    profile_arguments+=(--profile-kernels)
fi
python -u scripts/run_paired_generation.py --model-path="$model_path" \
    --candidate="${H3_CANDIDATE_ATTENTION:-score-fp32-kpack2}" \
    --candidate-modulation="${H3_MODULATION_POLICY:-restored}" \
    "${profile_arguments[@]}" \
    --output-dir="outputs/paired_generation/${SLURM_JOB_ID}"
