#!/usr/bin/env bash
#SBATCH --job-name=h3-jit-artifact-reload
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/jit-artifact-reload-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-jit-reload.XXXXXXXX)"
export PYTHONPATH="$PWD/sources/ninetoothed-jit-reload/src${PYTHONPATH:+:$PYTHONPATH}"
output="outputs/jit_reload/${SLURM_JOB_ID}"
python -u experiments/check_jit_reload.py --phase=build --output-dir="$output"
python -u experiments/check_jit_reload.py --phase=reload --output-dir="$output"
