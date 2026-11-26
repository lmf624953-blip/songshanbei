#!/usr/bin/env bash
#SBATCH --job-name=h3-build-and-validate
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/build-and-validate-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
export SONGSHAN_BUILD_JOBS=16
bash scripts/build_frameworks.sh --check
bash scripts/build_frameworks.sh
bash scripts/run_baseline.sbatch
