#!/usr/bin/env bash
#SBATCH --job-name=h3-attention-layout-transfer
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:25:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/attention-layouts-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-layouts.XXXXXXXX)"
python -u experiments/check_attention_layouts.py \
    --output="outputs/attention_layouts/${SLURM_JOB_ID}/check.json"
