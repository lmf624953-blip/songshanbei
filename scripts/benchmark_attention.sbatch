#!/usr/bin/env bash
#SBATCH --job-name=h3-attention-tuning
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/attention-tuning-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
python -u scripts/benchmark_attention.py --shape="${H3_ATTENTION_WORKLOAD:-main}" \
    --suite="${H3_ATTENTION_SUITE:-initial}" \
    --output="artifacts/attention-tuning-${SLURM_JOB_ID}.json"
