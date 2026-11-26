#!/usr/bin/env bash
#SBATCH --job-name=h3-materialized-attention
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/materialized-attention-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-materialized.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-lifetime/src${PYTHONPATH:+:$PYTHONPATH}"
python -u experiments/check_materialized_attention.py \
    --output="outputs/materialized_attention/${SLURM_JOB_ID}/check.json"
