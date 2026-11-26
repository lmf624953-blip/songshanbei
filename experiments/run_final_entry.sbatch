#!/usr/bin/env bash
# Full clean CLI with standard and additional valid generation configurations.
#SBATCH --job-name=h3-final-five-cases
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/final-entry-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:?Use the newly rebuilt extracted release}"
export H3_TRITON_CACHE_DIR="$(mktemp -d /tmp/h3-final-entry.XXXXXXXX)"
export H3_CASES=samples/final_regression/cases.json
echo "Node-local backend cache: $H3_TRITON_CACHE_DIR"
bash scripts/run_submission_candidate.sbatch
