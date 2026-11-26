#!/usr/bin/env bash
# A reserved DCU is required by this partition; this job performs CPU work.
#SBATCH --job-name=h3-archive-offline-rebuild
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=dcu:1
#SBATCH --mem=60G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/archive-offline-rebuild-%j.log
set -eo pipefail
archive="${H3_RELEASE_ARCHIVE:?Set the release archive}"
destination="${H3_REBUILD_DEST:?Set the extraction directory}"
python_base="${H3_PYTHON_BASE:?Set the supplied Python 3.11 executable}"
model="${H3_MODEL_PATH:?Set the supplied model directory}"
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
export SONGSHAN_BUILD_JOBS="${SLURM_CPUS_PER_TASK}"
mkdir -p "$destination"
tar -xzf "$archive" -C "$destination"
project="$destination/h3_submission"
"$python_base" "$project/scripts/configure_release.py" --storage="$destination/data" \
    --python-base="$python_base" --model="$model"
bash "$project/scripts/rebuild_offline.sh"
