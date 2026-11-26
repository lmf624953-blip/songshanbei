#!/usr/bin/env bash
#SBATCH --job-name=h3-hardware-probe
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:8
#SBATCH --time=00:05:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/hardware-%j.log
set -eo pipefail
source /public/software/compiler/dtk-26.04/env.sh
hostname
date --iso-8601=seconds
free -h
env | sort | rg '^(HIP_VISIBLE_DEVICES|ROCR_VISIBLE_DEVICES|CUDA_VISIBLE_DEVICES|SLURM_JOB_ID|SLURM_JOB_GPUS)='
command -v rocm-smi
rocm-smi --showproductname --showmeminfo vram
rocminfo | rg -A 3 'Name:.*gfx'
