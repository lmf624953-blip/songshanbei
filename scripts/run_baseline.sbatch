#!/usr/bin/env bash
#SBATCH --job-name=h3-fl2va-baseline
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=02:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/baseline-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
run_metadata="artifacts/slurm-${SLURM_JOB_ID}"
mkdir -p "$run_metadata"
hostname > "$run_metadata/hostname.txt"
lscpu > "$run_metadata/lscpu.txt"
rocm-smi --showproductname --showmeminfo vram > "$run_metadata/devices.txt"
python -m pip freeze > "$run_metadata/python-packages.txt"
if [[ -e .git ]]; then
    git rev-parse HEAD > "$run_metadata/project-commit.txt"
else
    python -c 'import json; print(json.load(open("env/release.json"))["commit"])' > "$run_metadata/project-commit.txt"
fi
python - <<'PY'
import json, os, sys, torch
from pathlib import Path
report = dict(python=sys.version, executable=sys.executable,
              torch=torch.__version__, devices=torch.cuda.device_count(),
              properties=[str(torch.cuda.get_device_properties(i)) for i in range(torch.cuda.device_count())],
              environment={k:v for k,v in os.environ.items() if k.startswith(('SLURM_', 'OMP_', 'MKL_', 'HIP_VISIBLE', 'CUDA_VISIBLE', 'ROCR_VISIBLE', 'HSA_', 'NCCL_', 'RCCL_'))})
Path(f'artifacts/slurm-{os.environ["SLURM_JOB_ID"]}/runtime.json').write_text(json.dumps(report,indent=2)+'\n')
assert report['devices'] == 8, report
PY
python scripts/check_frameworks.py
python scripts/prepare_public_sample.py --check
python -u scripts/run_public_fl2va.py --backend="${H3_BACKEND:-infinilm}"
