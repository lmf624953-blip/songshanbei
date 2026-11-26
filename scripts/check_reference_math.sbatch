#!/usr/bin/env bash
#SBATCH --job-name=h3-reference-math-check
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:1
#SBATCH --mem=24G
#SBATCH --time=00:10:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/reference-math-check-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
python scripts/check_reference_math.py
