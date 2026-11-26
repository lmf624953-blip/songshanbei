#!/usr/bin/env bash
#SBATCH --job-name=h3-offline-cpu-rebuild
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:1
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/offline-cpu-rebuild-%j.log
set -eo pipefail
cd "${H3_BUILD_ROOT:?Set H3_BUILD_ROOT to the extracted release}"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export SONGSHAN_BUILD_JOBS="${SLURM_CPUS_PER_TASK}"
if [[ "${H3_BUILD_HANDOFF:-0}" == 1 ]]; then
    touch "artifacts/cpu-rebuild-${SLURM_JOB_ID}.ready"
    for ((attempt=0; attempt<300; attempt++)); do
        [[ -f "artifacts/cpu-rebuild-${SLURM_JOB_ID}.go" ]] && break
        sleep 2
    done
    test -f "artifacts/cpu-rebuild-${SLURM_JOB_ID}.go"
fi
bash scripts/rebuild_offline.sh
