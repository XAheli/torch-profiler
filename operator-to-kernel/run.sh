#!/usr/bin/env bash
# Use the active Python environment and one visible CUDA device.
set -euo pipefail
case "${1:-}" in
  encoder) script=training_step.py; report=training ;;
  decoder) script=decoder_accumulation.py; report=decoder ;;
  *) echo "Usage: bash run.sh encoder|decoder NEW_DIRECTORY [ORDER_SEED]" >&2; exit 2 ;;
esac
out=${2:?Pass a new output directory}
seed=${3:-123}
here=$(cd -- "$(dirname -- "$0")" && pwd)
py=$(command -v python)
command -v nsys >/dev/null || { echo 'Nsight Systems (nsys) is required' >&2; exit 1; }
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
cp -- "$here/$script" "$here/run.sh" "$out/"
cd -- "$out"
sha256sum "$script" run.sh > scripts.sha256
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
nsys --version > nsys-version.txt
for mode in plain torch; do
    "$py" -I "$script" "$mode" --order-seed "$seed" > "$mode.log" 2>&1
done
capture_systems() {
    local name=$1 mode=$2
    nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --output="$name" \
        "$py" -I "$script" "$mode" --order-seed "$seed" > "$name.log" 2>&1
    nsys export --type sqlite --output="$name.sqlite" "$name.nsys-rep" > "$name-export.log" 2>&1
}
capture_systems "$report" nsys
if [[ $1 == encoder ]]; then
    capture_systems autograd-nvtx autograd_nvtx
fi
"$py" "$here/analyze_$report.py" . > summary.json
