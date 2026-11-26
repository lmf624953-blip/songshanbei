#!/usr/bin/env bash
# Compatible CLI arguments follow this script in the sbatch command.
#SBATCH --job-name=h3-optimized
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=h3-optimized-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Set the rebuilt project directory}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-optimized.XXXXXXXX)"
python -u scripts/h3_optimized.py "$@"
