#!/usr/bin/env bash
set -euo pipefail
gpu=${1:?Pass one leased full GPU UUID}
out=${2:?Pass a new absolute run directory}
shift 2
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$HOME/space/inductor-matched
export CONTAINERS_STORAGE_CONF="$root/storage.conf"
image=97b51a7fadda8d71d297f319480837844a0dbe1d493c8444965b9818f29e6b84
commit=d08ee14d4afa1fddb979cc2b87a911b368e09a37
[[ "$gpu" == GPU-* && ",${CUDA_VISIBLE_DEVICES:?Load the GPU lease first}," == *",$gpu,"* ]]
[[ "$out" == /* && "$(podman image inspect --format '{{.Id}}' "$image")" == "$image" ]]
mkdir -- "$out"
cp -- "$here/compile_probe.py" "$here/training_step.py" "$here/run-compile-184.sh" "$out"
(cd "$out" && sha256sum compile_probe.py training_step.py run-compile-184.sh) > "$out/scripts.sha256"
printf '%s\n' "$image" > "$out/image-id.txt"
uname -a > "$out/host.txt"
gpu-shell status > "$out/gpu-lease.txt"
nvidia-smi -i "$gpu" -q > "$out/gpu-before.txt"
base=(run --rm --pull=never --network=none --userns=keep-id --systemd=false
  --image-volume=ignore --cgroupns=host --device "nvidia.com/gpu=$gpu"
  -e "CUDA_VISIBLE_DEVICES=$gpu" -e OMP_NUM_THREADS=1 -v "$out:/profile:Z")
py=/workspaces/pytorch-devcontainers/pytorch/.venv/bin/python
podman "${base[@]}" --workdir /profile --entrypoint "$py" "$image" -I -c "import torch; p = torch.cuda.get_device_properties(0); assert torch.version.git_version == '$commit' and torch.cuda.device_count() == 1 and p.multi_processor_count == 132 and str(p.uuid).lower().removeprefix('gpu-') == '${gpu#GPU-}'" > "$out/preflight.log" 2>&1
read -r -a modes <<< "${COMPILE_PROBE_MODES:-eager default reduce-overhead max-autotune-no-cudagraphs max-autotune}"
for mode in "${modes[@]}"; do
    case "$mode" in
        eager|default|lite|reduce-overhead|max-autotune-no-cudagraphs|max-autotune) ;;
        *) printf 'Unknown mode: %s\n' "$mode" >&2; exit 1 ;;
    esac
    mkdir "$out/$mode"
    printf '%s\n' "$mode"
    if podman "${base[@]}" --workdir "/profile/$mode" \
        -e "TORCHINDUCTOR_CACHE_DIR=/profile/$mode/inductor" \
        -e "TRITON_CACHE_DIR=/profile/$mode/triton" \
        -e TORCH_LOGS=graph_breaks,recompiles,perf_hints \
        --entrypoint "$py" "$image" -E /profile/compile_probe.py "$mode" "$@" > "$out/$mode/run.log" 2>&1; then
        printf '0\n' > "$out/$mode/exit-code.txt"
    else
        printf '%s\n' "$?" > "$out/$mode/exit-code.txt"
    fi
done
nvidia-smi -i "$gpu" -q > "$out/gpu-after.txt"
