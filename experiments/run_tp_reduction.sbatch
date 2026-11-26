#!/usr/bin/env bash
#SBATCH --job-name=h3-tp-reduction-probe
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:8
#SBATCH --mem=60G
#SBATCH --time=00:15:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/tp-reduction-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-tp-reduction.XXXXXXXX)"
python -m torch.distributed.run --standalone --nproc-per-node=8 \
    experiments/benchmark_tp_reduction.py --output="outputs/tp_reduction/${SLURM_JOB_ID}/check.json"
