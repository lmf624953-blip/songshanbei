#!/usr/bin/env bash
set -eo pipefail

usage() {
    printf 'Usage: bash %s [--profile fast|low-vram] [--shape-regression] MODEL_DIR NEW_OUTPUT_DIR [REFERENCE_MP4]\n' "$0"
}

profile=fast
shape_regression=0
while [[ ${1:-} == --* ]]; do
    case "$1" in
        --profile)
            if [[ ${2:-} != fast && ${2:-} != low-vram ]]; then usage >&2; exit 2; fi
            profile=$2
            shift 2
            ;;
        --shape-regression) shape_regression=1; shift ;;
        --help) usage; exit 0 ;;
        --) shift; break ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ $# -lt 2 || $# -gt 3 ]]; then
    usage >&2
    exit 2
fi

release=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project=$(cd -- "$release/.." && pwd)
runtime=$(realpath -e -- "${H3_RUNTIME_DIR:-$project/outputs/optimized-runtime}")
archives=$(realpath -e -- "${H3_OPT_ARTIFACTS:-$runtime/artifacts/optimized}")
model=$(realpath -e -- "$1")
result=$(realpath -m -- "$2")
reference=${3:-}
if [[ -n "$reference" ]]; then reference=$(realpath -e -- "$reference"); fi
media_threads=${H3_VAE_MEDIA_THREADS:-8}
direct_rgb=${H3_VAE_DIRECT_RGB:-1}
capture_vram=${H3_CAPTURE_VRAM:-0}
if [[ ! "$media_threads" =~ ^[1-9][0-9]*$ || ! "$direct_rgb" =~ ^[01]$
    || ! "$capture_vram" =~ ^[01]$ ]]; then
    printf 'H3_VAE_MEDIA_THREADS must be positive; H3_VAE_DIRECT_RGB and H3_CAPTURE_VRAM must be 0 or 1\n' >&2
    exit 2
fi
test -r "$model/model_index.json"
test -x "$runtime/.venv/bin/python"
test -r "$runtime/unified-dog-input/first_frame.png"
mkdir -- "$result"
printf '%s\n' "$profile" > "$result/profile.txt"
sampler=
stop_sampler() {
    if [[ -n "$sampler" ]]; then
        touch "$result/vram-finished"
        if ! wait "$sampler"; then
            printf 'VRAM sampler failed; see %s/vram.log\n' "$result" >&2
        fi
        sampler=
    fi
}
trap 'status=$?; stop_sampler; printf "%s\n" "$status" > "$result/exit-code"' EXIT

cases=A,A,A,A
sample_images=()
reference_checks=()
if (( shape_regression )); then
    cases=A,B,C,A
    references=$(realpath -e -- "${H3_OPT_REFERENCES:-$runtime/artifacts/references}")
    python3.11 "$release/fetch-assets.py" references "$references" --verify > "$result/regression-reference-check.txt"
    sample_images=(--sample-image-dir "$references")
    reference_checks=(--square-reference "$references/00-B" --last-frame-reference "$references/01-C")
fi

python3.11 "$release/fetch-assets.py" artifacts "$archives" --verify > "$result/archive-check.txt"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/h3-wzx-opt-XXXXXXXX")
printf '%s\n' "$scratch" > "$result/scratch-path.txt"
native="$scratch/native"
platform="$scratch/platform"
mkdir -- "$native" "$platform" "$scratch/tmp"
tar -xzf "$archives/h3-native-93731-overlay-20261129.tar.gz" -C "$native"
tar -xzf "$archives/h3-93731-platform-missing-20261129.tar.gz" -C "$platform"
(cd "$native" && sha256sum -c SHA256SUMS) > "$result/native-artifacts.txt"
(cd "$platform" && sha256sum -c SHA256SUMS) > "$result/platform-artifacts.txt"
tar -xzf "$archives/h3-93731-infini-libs.tar.gz" -C "$native/core"
printf '%s\n' "$native/model-overlay" > "$native/native-overlay.txt"
git -C "$project" rev-parse HEAD > "$result/project-commit.txt"
printf 'b97c3487ca35da0c803fba3787cf2b7f936d3d4595548ae5b7b576c19934be54  %s\n' \
    "$runtime/unified-dog-input/first_frame.png" | sha256sum -c > "$result/input-check.txt"
printf '9bee7f79ad0968cb2af1ade301ef59a4db31d2c06ba9d2ade3435dc2bd98ca46  %s\n' \
    "$runtime/h3-runtime/sources/InfiniLM/examples/minimax_h3.py" | sha256sum -c > "$result/entry-check.txt"

# These binaries are installed only inside the caller's prepared runtime.
site="$runtime/.venv/lib/python3.11/site-packages"
if [[ ! -d "$site/infinicore" ]]; then cp -a "$platform/infinicore" "$site/infinicore"; fi
install -m 0755 "$platform/_attention_bridge.cpython-311-x86_64-linux-gnu.so" "$runtime/songshan_h3/"

export IFAB_AFS_HOME="$runtime" TMPDIR="$scratch/tmp" PYTHONDONTWRITEBYTECODE=1
export DTK_ROOT=${DTK_ROOT:-/opt/dtk} SONGSHAN_GCC_ROOT=${SONGSHAN_GCC_ROOT:-/usr} LC_ALL=C
export LD_LIBRARY_PATH="$DTK_ROOT/dcc/gcvm/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ "$profile" == fast ]]; then
    export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
fi
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ROCR_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 OMP_NUM_THREADS=4
source "$runtime/scripts/unified_dog_env.sh"

{
    date -Is
    hostname
    printf 'NPROC=%s RLIMIT_NPROC=%s\n' "$(nproc)" "$(ulimit -u)"
    taskset -pc $$ || true
    cat /proc/self/cgroup 2>/dev/null || printf 'cgroup membership unavailable\n'
    for item in cpu.max cpu.stat cpuset.cpus.effective pids.max pids.current; do
        if [[ -r /sys/fs/cgroup/$item ]]; then
            printf '%s ' "$item"
            cat "/sys/fs/cgroup/$item" 2>/dev/null || printf 'unavailable\n'
        fi
    done
} > "$result/cpu-limits.txt"

common="$scratch/common.env"
{
    printf 'export H3_ADALN_AOT_BUILD=%q\n' "$platform/ops/adaln"
    printf 'export H3_INDEXED_BUILD=%q\n' "$platform/ops/indexed"
    printf 'export H3_QKNORM_BUILD=%q\n' "$platform/ops/qknorm"
    printf 'export H3_QKNORM_MROPE_BUILD=%q\n' "$platform/ops/qknorm-mrope"
    printf 'export H3_WIDE_NORM_INDEXED_BUILD=%q\n' "$platform/ops/wide-norm-indexed"
    printf 'export H3_SHORT_ATTENTION_AOT_BUILD=%q\n' "$platform/ops/short-attention"
} > "$common"
source "$project/optimization/load-candidate-config.sh" "$common"
export H3_BENCH_JIT_CACHE="$scratch/cache"
if [[ -n "${H3_VAE_COMPILED_CACHE_SOURCE:-}" ]]; then
    cache_source=$(realpath -e -- "$H3_VAE_COMPILED_CACHE_SOURCE")
    test -d "$cache_source/triton"
    test -d "$cache_source/ninetoothed"
    mkdir -- "$H3_BENCH_JIT_CACHE"
    cp -a "$cache_source/triton" "$cache_source/ninetoothed" "$H3_BENCH_JIT_CACHE/"
    printf '%s\n' "$cache_source" > "$result/compiled-cache-source.txt"
else
    mkdir -- "$H3_BENCH_JIT_CACHE"
fi

export H3_ADALN_BUILD="$native" H3_ATTENTION_AOT_BUILD="$native/attention" H3_SWIGLU_BUILD="$native/swiglu"
export H3_ATTENTION_OUTPUT_EXCHANGE=1 H3_ATTENTION_QKV_EXCHANGE=1 H3_SEQUENCE_PARALLEL=1 H3_FFN_TP_SIZE=1
export H3_PACK_PROJECTION_WEIGHTS=1 H3_WIDE_SWIGLU=1 H3_VAE_DEVICES=0,1,2,3
export H3_PY_ATTENTION_FP32_SCALE=1 H3_ENCODER_INITIAL_CACHE=512 H3_VAE_DETERMINISTIC_ENCODE=1
vae_args=()
if [[ "$profile" == fast ]]; then
    export H3_ENCODER_TP_COUNT=8
    export H3_VAE_PROCESS_WORKERS=7 H3_VAE_PROCESS_DEVICES=1,2,3,4,5,6,7
    export H3_VAE_PROCESS_LOG_DIR="$result/workers"
    export H3_VAE_SERIAL_WARMUP=1 H3_VAE_RGB_PROFILE=1 H3_VAE_RGB_BYTE_TRANSFER=1
    export H3_VAE_DIRECT_RGB="$direct_rgb" H3_VAE_MEDIA_THREADS="$media_threads"
    vae_args=(--vae-process-variants process,process,process,process)
else
    export H3_ENCODER_TP_COUNT=4
    unset H3_VAE_PROCESS_WORKERS H3_VAE_PROCESS_DEVICES H3_VAE_PROCESS_LOG_DIR
    unset H3_VAE_SERIAL_WARMUP H3_VAE_RGB_PROFILE H3_VAE_RGB_BYTE_TRANSFER
    unset H3_VAE_DIRECT_RGB H3_VAE_MEDIA_THREADS
fi

python="$runtime/.venv/bin/python"
torch_lib=$("$python" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("torch").origin).parent / "lib")')
export LD_LIBRARY_PATH="$native/core:$torch_lib:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$native/model-overlay${PYTHONPATH:+:$PYTHONPATH}"
ldd "$native"/model-overlay/infinilm/lib/_infinilm*.so > "$result/native-linkage.txt"
if grep -Fq 'not found' "$result/native-linkage.txt"; then cat "$result/native-linkage.txt" >&2; exit 1; fi
grep -F "libinfinicore_cpp_api.so => $native/core/libinfinicore_cpp_api.so" "$result/native-linkage.txt"
"$python" -c 'import torch; assert torch.cuda.device_count() == 8; print([torch.cuda.get_device_name(i) for i in range(8)])' > "$result/eight-devices.txt"

if (( capture_vram )); then
    "$python" "$project/optimization/sample-vram.py" --output "$result/vram.jsonl" \
        --until "$result/vram-finished" --interval 5 > "$result/vram.log" 2>&1 &
    sampler=$!
fi
bash "$project/optimization/run-sequence.sh" indexed --out "$result/sequence" --model "$model" \
    --sequence "$cases" "${vae_args[@]}" "${sample_images[@]}" \
    > "$result/run.log" 2>&1
stop_sampler
if (( ! shape_regression )); then
    "$python" "$release/summarize-public-a.py" "$result/sequence" | tee "$result/timing.json"
fi
"$python" "$project/optimization/validate-sequence.py" "$result/sequence" \
    --dog-reference "${reference:-$platform/h3-public-a-reference.mp4}" \
    "${reference_checks[@]}" > "$result/validation.log" 2>&1
"$python" "$release/verify-run.py" "$result" > "$result/verification.json"
