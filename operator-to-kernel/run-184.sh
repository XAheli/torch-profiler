#!/usr/bin/env bash
set -euo pipefail
gpu=${1:?Pass one leased full GPU UUID}
out=${2:?Pass a new absolute run directory}
seed=${3:-123}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$HOME/space/inductor-matched
export CONTAINERS_STORAGE_CONF="$root/storage.conf"
image=97b51a7fadda8d71d297f319480837844a0dbe1d493c8444965b9818f29e6b84
commit=d08ee14d4afa1fddb979cc2b87a911b368e09a37
[[ "$gpu" == GPU-* && ",${CUDA_VISIBLE_DEVICES:?Load the GPU lease first}," == *",$gpu,"* ]]
[[ "$out" == /* && "$(podman image inspect --format '{{.Id}}' "$image")" == "$image" ]]
mkdir -- "$out"
cp -- "$here/training_step.py" "$here/run-184.sh" "$out"
(cd "$out" && sha256sum training_step.py run-184.sh) > "$out/scripts.sha256"
printf '%s\n' "$image" > "$out/image-id.txt"
uname -a > "$out/host.txt"
gpu-shell status > "$out/gpu-lease.txt"
nvidia-smi -i "$gpu" -q > "$out/gpu-before.txt"
base=(run --rm --pull=never --network=none --userns=keep-id --systemd=false
  --image-volume=ignore --cgroupns=host --device "nvidia.com/gpu=$gpu"
  -e "CUDA_VISIBLE_DEVICES=$gpu" -e OMP_NUM_THREADS=1 -v "$out:/profile:Z" --workdir /profile)
py=/workspaces/pytorch-devcontainers/pytorch/.venv/bin/python
nsys=/usr/local/cuda-13.3/bin/nsys
run() {
    local entry=$1
    shift
    podman "${base[@]}" --entrypoint "$entry" "$image" "$@"
}

run "$py" -I -c "import torch; p = torch.cuda.get_device_properties(0); assert torch.version.git_version == '$commit' and torch.cuda.device_count() == 1 and p.multi_processor_count == 132 and str(p.uuid).lower().removeprefix('gpu-') == '${gpu#GPU-}'" > "$out/preflight.log" 2>&1
run "$nsys" --version > "$out/nsys-version.txt" 2>&1
run "$py" -I training_step.py plain --order-seed "$seed" > "$out/plain.log" 2>&1
run "$py" -I training_step.py torch --order-seed "$seed" > "$out/torch.log" 2>&1
run "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=training \
    "$py" -I training_step.py nsys --order-seed "$seed" > "$out/nsys.log" 2>&1
run "$nsys" export --type sqlite --output=training.sqlite training.nsys-rep \
    > "$out/nsys-export.log" 2>&1
run "$nsys" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=autograd-nvtx \
    "$py" -I training_step.py autograd_nvtx --order-seed "$seed" > "$out/autograd-nvtx.log" 2>&1
run "$nsys" export --type sqlite --output=autograd-nvtx.sqlite autograd-nvtx.nsys-rep \
    > "$out/autograd-nvtx-export.log" 2>&1
nvidia-smi -i "$gpu" -q > "$out/gpu-after.txt"
