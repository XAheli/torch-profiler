#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
source_run=$(cd -- "${1:?Pass the encoder run directory}" && pwd)
out=${2:?Pass a new output directory}
shift 2
capture_options=()
for option in "$@"; do
    case "$option" in
        --memory-sections)
            capture_options+=(--section LaunchStats --section MemoryWorkloadAnalysis
                --section MemoryWorkloadAnalysis_Chart --section MemoryWorkloadAnalysis_Tables)
            ;;
        --call-stack)
            capture_options+=(--call-stack --call-stack-type native)
            ;;
        *) printf 'Unknown option: %s\n' "$option" >&2; exit 1 ;;
    esac
done
command -v ncu >/dev/null || { echo 'Nsight Compute (ncu) is required' >&2; exit 1; }
(cd "$source_run" && sha256sum -c scripts.sha256)
py=$(command -v python)
seed=$("$py" -I -c 'import json,sys; print(json.load(open(sys.argv[1]))["order_seed"])' "$source_run/autograd_nvtx-runtime.json")
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
cp -- "$source_run/training_step.py" "$here"/{capture-compute.sh,verify_compute.py} "$out/"
cd -- "$out"
sha256sum training_step.py capture-compute.sh verify_compute.py > scripts.sha256
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
"$py" verify_compute.py "$source_run/autograd-nvtx.sqlite" > selection.json
ncu --version > ncu-version.txt
ncu --profile-from-start off --clock-control none --cache-control all \
    --nvtx --nvtx-include 'regex:torch::autograd::AccumulateGrad.*/' \
    --kernel-name-base demangled --kernel-name 'regex:.*vectorized_elementwise_kernel<.*CUDAFunctor_add<float>.*' \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum "${capture_options[@]}" \
    --export accumulation_add "$py" -I training_step.py autograd_nvtx --order-seed "$seed" > ncu.log 2>&1
ncu --import accumulation_add.ncu-rep --page raw --csv > counters.csv 2> ncu-import.log
cmp -- "$source_run/autograd_nvtx-runtime.json" autograd_nvtx-runtime.json
"$py" verify_compute.py "$source_run/autograd-nvtx.sqlite" --compute-csv counters.csv > verified-report.json
