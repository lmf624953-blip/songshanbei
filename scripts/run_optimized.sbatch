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
# Keep backend artifact publication on this node. The model, generated source
# cache, reports and videos still use the configured persistent project paths.
# Set H3_TRITON_CACHE_DIR explicitly to reuse a chosen backend cache directory.
export TRITON_CACHE_DIR="${H3_TRITON_CACHE_DIR:-$(mktemp -d /tmp/h3-triton.XXXXXXXX)}"
echo "Triton backend cache: $TRITON_CACHE_DIR"
python -u scripts/h3_optimized.py "$@"
