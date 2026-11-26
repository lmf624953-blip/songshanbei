#!/usr/bin/env bash
# Full integration check; run against a freshly rebuilt extracted release.
#SBATCH --job-name=h3-submission-candidate
#SBATCH --partition=hx1hdnormal01
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --gres=dcu:8
#SBATCH --mem=450G
#SBATCH --time=03:00:00
#SBATCH --output=/public/home/zhanghengyu2/songshan/logs/submission-candidate-%j.log
set -eo pipefail
cd "${H3_PROJECT_ROOT:-/public/home/zhanghengyu2/songshan}"
source scripts/activate.sh
if [[ -n "${H3_TRITON_CACHE_DIR:-}" ]]; then export TRITON_CACHE_DIR="$H3_TRITON_CACHE_DIR"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=4
export PYTHONPYCACHEPREFIX="$(mktemp -d /tmp/h3-submission.XXXXXXXX)"
output="$PWD/outputs/submission_candidate/${SLURM_JOB_ID}"
mkdir -p "$output"

# Verify an actual unmodified extracted release before the full integration.
python - <<'PY'
import json
from pathlib import Path
assert Path('env/release.json').is_file(), 'Run against an extracted release'
report=json.loads(Path('artifacts/offline-rebuild.json').read_text())
assert all(report.get(k) for k in ('cpu_build_passed','model_hashes_passed','preprocessing_passed'))
assert not list(Path('artifacts').glob('*overlay.json')), 'Full clean validation forbids source overlays'
PY
runtime="$(python -c 'from pathlib import Path; from songshan_h3.runtime_profile import prepare; print(prepare(Path.cwd()))')"
export PYTHONPATH="$runtime/src${PYTHONPATH:+:$PYTHONPATH}"
cp "$runtime/h3-profile.json" "$output/runtime-profile.json"
export H3_KERNEL_FACTORY_REPORT="$output/factories.json"
python scripts/check_triton_cache.py
python scripts/check_runtime_metadata_cache.py
python scripts/check_attention_bridge.py --policy=score-fp32-kpack2-causal \
    --output="$output/attention-preflight.json"
python scripts/check_modulation_bridge.py --output="$output/modulation-preflight.json"
python scripts/check_narrow_rms.py --output="$output/normalization-preflight.json"
model_path="$(python -c 'import json; print(json.load(open("artifacts/model-download.json"))["model_path"])')"

infer_pid=
monitor_pid=
cleanup() {
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; fi
    if [[ -n "$infer_pid" ]]; then kill "$infer_pid" 2>/dev/null || true; fi
}
trap cleanup EXIT
python -u scripts/h3_optimized.py batch --model-path="$model_path" \
    --cases="${H3_CASES:-samples/session_regression/cases.json}" --output-dir="$output" &
infer_pid=$!
python scripts/monitor_devices.py --pid="$infer_pid" --output="$output/device-samples.jsonl" &
monitor_pid=$!
wait "$infer_pid"
infer_pid=
kill "$monitor_pid" 2>/dev/null || true
wait "$monitor_pid" || true
monitor_pid=
python - "$output" <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from songshan_h3.memory_telemetry import summarize_memory
output=Path(sys.argv[1])
report=json.loads((output/'session.json').read_text())
assert report['completed'] and len(report['requests'])==len(report['input_requests'])
assert len(report['requests'])>=3
assert all(r['vae_adapter_calls']['pipeline']['video_decode_streaming']==1 for r in report['requests'])
assert all(r['normalization_policy']=='ninetoothed-narrow' and r['normalization_calls']['ninetoothed']>0
           for r in report['requests'])
summary=dict(completed=True,source_report=str(output/'session.json'),
    clean_release_build_verified=True,official_acceptance=False,
    performance_claim=False,memory=summarize_memory(output/'device-samples.jsonl',report['requests']))
(output/'validation.json').write_text(json.dumps(summary,indent=2)+'\n')
PY
