#!/usr/bin/env bash
#SBATCH --job-name=h3-full-factory-cache-tp4
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --gres=dcu:4
#SBATCH --mem=225G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/full-factory-cache-tp4-%j.log
set -eo pipefail
project="${H3_PROJECT_ROOT:?Set the rebuilt inference project}"
wrapper="${H3_FACTORY_WRAPPER:?Set the external experiment driver}"
cd "$project"
source scripts/activate.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-full-factory.XXXXXXXX)"
export PYTHONPATH="${H3_JIT_RELOAD_SOURCE:?Set the validated ordinary-JIT runtime}/src${PYTHONPATH:+:$PYTHONPATH}"
output="$PWD/outputs/full_factory_cache/${SLURM_JOB_ID}"
mkdir -p "$output"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"
prompt="$(cat samples/minimax_h3_public/prompt.txt)"
for phase in first second; do
    jitter=0
    if [[ "$phase" == second ]]; then jitter=500; fi
    # Each invocation is a fresh process and reloads all model weights.
    python -u "$wrapper" --report="$output/$phase-factories.json" \
        --cache="$output/generated-code" --jitter="$jitter" scripts/h3_infer.py fl2va \
        --gpus=0,1,2,3 --model-path="$model_path" --text="$prompt" \
        --first-frame=samples/minimax_h3_public/first_frame.png --num-frames=124 --steps=50 \
        --height=768 --width=1344 --seed=42 --output="$output/$phase/video.mp4" \
        --attention-policy=score-fp32-kpack2-causal --modulation-policy=ninetoothed-fused \
        --auxiliary-math-policy=ninetoothed-aux --vae-math-policy=ninetoothed-fl2va-vae-streaming
done
