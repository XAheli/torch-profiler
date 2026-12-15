#!/usr/bin/env bash
set -euo pipefail
out=${1:?Pass a new output directory}
shift
here=$(cd -- "$(dirname -- "$0")" && pwd)
read -r -a modes <<< "${COMPILE_PROBE_MODES:-eager default reduce-overhead max-autotune-no-cudagraphs max-autotune}"
(("${#modes[@]}" > 0)) || exit 2
for mode in "${modes[@]}"; do
    case "$mode" in
        eager|default|lite|reduce-overhead|max-autotune-no-cudagraphs|max-autotune) ;;
        *) echo "Unknown mode: $mode" >&2; exit 2 ;;
    esac
done
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
cp -- "$here"/{compile_probe.py,training_step.py,run-compile.sh} "$out/"
cd -- "$out"
sha256sum compile_probe.py training_step.py run-compile.sh > scripts.sha256
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
failed=0
for mode in "${modes[@]}"; do
    mkdir "$mode"
    status=0
    (cd "$mode" && TORCHINDUCTOR_CACHE_DIR="$PWD/inductor" TRITON_CACHE_DIR="$PWD/triton" \
        TORCH_LOGS=graph_breaks,recompiles,perf_hints python -E ../compile_probe.py "$mode" "$@") \
        > "$mode/run.log" 2>&1 || status=$?
    echo "$status" > "$mode/exit-code.txt"
    if ((status)); then echo "Failed: $mode (see $mode/run.log)" >&2; failed=1; fi
done
python "$here/analyze_compile.py" . --modes "${modes[@]}" > summary.json
exit "$failed"
