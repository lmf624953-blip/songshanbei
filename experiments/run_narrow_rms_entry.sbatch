#!/usr/bin/env bash
#SBATCH --job-name=h3-narrow-rms-entry
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/narrow-rms-entry-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-narrow-entry.XXXXXXXX)"
python -u scripts/check_narrow_rms.py --devices="${H3_CHECK_DEVICES:-0}" \
    --output="outputs/narrow_rms_entry/${SLURM_JOB_ID}/check.json"
