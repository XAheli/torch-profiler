#!/usr/bin/env bash
set -euo pipefail
gpu=${1:?Pass the leased GPU used by the Systems capture}
source_run=${2:?Pass the directory of the autograd-NVTX Systems capture}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${3:?Pass a new absolute output directory}
shift 3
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
image=$(cat "$source_run/image-id.txt")
store=$HOME/space/inductor-matched/privileged-profile-store
[[ "$gpu" == GPU-* && ",${CUDA_VISIBLE_DEVICES:?Load the GPU lease first}," == *",$gpu,"* ]]
[[ "$out" == /* ]]
grep -F "$gpu" "$source_run/gpu-before.txt" >/dev/null
(cd "$source_run" && sha256sum -c scripts.sha256)
engine=(sudo -n /usr/bin/env "TMPDIR=$store/tmp" /usr/bin/podman
    --root "$store/storage" --runroot "$store/runroot"
    --tmpdir "$store/libpod-tmp" --storage-driver=overlay)
[[ "$("${engine[@]}" image inspect --format '{{.Id}}' "$image")" == "$image" ]]
seed=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["order_seed"])' "$source_run/autograd_nvtx-runtime.json")
mkdir -- "$out"
trap 'sudo -n /usr/bin/chown -hR "$(id -u):$(id -g)" "$out"' EXIT
cp -- "$source_run/training_step.py" "$out/"
cp -- "$0" "$here/verify_compute.py" "$out/"
(cd "$out" && sha256sum training_step.py capture-compute-184.sh verify_compute.py) > "$out/scripts.sha256"
printf '%s\n' "$image" > "$out/image-id.txt"
python3 "$here/verify_compute.py" "$source_run/autograd-nvtx.sqlite" > "$out/selection.json"
printf '%s\n' "$source_run" > "$out/systems-run.txt"
nvidia-smi -i "$gpu" -q > "$out/gpu-before.txt"
py=/workspaces/pytorch-devcontainers/pytorch/.venv/bin/python
ncu=/usr/local/cuda-13.3/bin/ncu
base=(run --rm --pull=never --network=none --userns=host --user 0:0
    --systemd=false --image-volume=ignore --cgroupns=host --device "nvidia.com/gpu=$gpu"
    -e "CUDA_VISIBLE_DEVICES=$gpu" -e OMP_NUM_THREADS=1 -v "$out:/profile:Z" --workdir /profile)
"${engine[@]}" "${base[@]}" --entrypoint "$ncu" "$image" --version > "$out/ncu-version.txt" 2>&1
"${engine[@]}" "${base[@]}" --cap-add=SYS_ADMIN --entrypoint "$ncu" "$image" \
    --profile-from-start off --clock-control none --cache-control all \
    --nvtx --nvtx-include 'regex:torch::autograd::AccumulateGrad.*/' \
    --kernel-name-base demangled --kernel-name 'regex:.*vectorized_elementwise_kernel<.*CUDAFunctor_add<float>.*' \
    --metrics dram__bytes_read.sum,dram__bytes_write.sum "${capture_options[@]}" \
    --export accumulation_add "$py" -I training_step.py autograd_nvtx --order-seed "$seed" > "$out/ncu.log" 2>&1
"${engine[@]}" "${base[@]}" --entrypoint "$ncu" "$image" \
    --import accumulation_add.ncu-rep --page raw --csv > "$out/counters.csv" 2> "$out/ncu-import.log"
cmp -- "$source_run/autograd_nvtx-runtime.json" "$out/autograd_nvtx-runtime.json"
python3 "$here/verify_compute.py" "$source_run/autograd-nvtx.sqlite" \
    --compute-csv "$out/counters.csv" > "$out/verified-report.json"
