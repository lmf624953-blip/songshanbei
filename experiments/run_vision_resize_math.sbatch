#!/usr/bin/env bash
#SBATCH --job-name=h3-vision-resize
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/vision-resize-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-vision-resize.XXXXXXXX)"
python -u experiments/check_vision_resize_math.py --output="outputs/vision_resize/${SLURM_JOB_ID}/report.json"
