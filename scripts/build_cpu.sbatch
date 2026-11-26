#!/usr/bin/env bash
#SBATCH --job-name=h3-framework-build
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:1
#SBATCH --mem=60G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/build-cpu-%j.log
set -eo pipefail
cd "${H3_BUILD_ROOT:-/public/home/zhanghengyu2/songshan}"
export CUDA_VISIBLE_DEVICES=""
export HIP_VISIBLE_DEVICES=""
export ROCR_VISIBLE_DEVICES=""
export SONGSHAN_BUILD_JOBS="${SLURM_CPUS_PER_TASK:-16}"
if [[ "${H3_BUILD_HANDOFF:-0}" == 1 ]]; then
    touch "artifacts/build-${SLURM_JOB_ID}.ready"
    # Shared filesystem negative lookup caches can delay a new marker.
    for ((attempt=0; attempt<300; attempt++)); do
        [[ -f "artifacts/build-${SLURM_JOB_ID}.go" ]] && break
        sleep 2
    done
    test -f "artifacts/build-${SLURM_JOB_ID}.go"
fi
bash scripts/build_frameworks.sh
