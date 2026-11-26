#!/usr/bin/env bash
#SBATCH --job-name=h3-cold-compile
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:1
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/concurrent-compile-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Use the clean rebuilt project}"
source scripts/activate.sh
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
output="$PWD/outputs/concurrent_compile/${SLURM_JOB_ID}"
mkdir -p "$output"
runtime="$(python -c 'from pathlib import Path; from songshan_h3.runtime_profile import prepare; print(prepare(Path.cwd()))')"
export PYTHONPATH="/public/home/zhanghengyu2/songshan/experiments/cache_diagnostics:$runtime/src${PYTHONPATH:+:$PYTHONPATH}"
export H3_CACHE_DIAGNOSTICS="$output/errors"
export TRITON_CACHE_DIR="$output/backend-cache"
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-concurrent-compile.XXXXXXXX)"
python -u scripts/with_stable_kernel_names.py --report="$output/factories.json" \
    /public/home/zhanghengyu2/songshan/experiments/check_concurrent_compile.py --output="$output/check.json"
