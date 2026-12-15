# Which PyTorch operation launched this CUDA kernel?

**Start without a GPU.** Open the [walkthrough](walkthrough/) to identify 65 launches with one symbol and compare their CPU parents. Run the queries in Perfetto, inspect the [original screenshots](evidence/ui-captures/) or follow the [PyTorch and Kineto source map](evidence/source-trace/SOURCE-TRACE.md).

Run the commands below from `operator-to-kernel/`. The top-level benchmark dependencies are separate.

This directory contains the capture and validation scripts for the gradient-accumulation experiment. The [initial linear-layer probe](gradient_probe.py) is separate from the [Transformer training-step workload](training_step.py).

The [experiment inventory](evidence/final-validation/VALIDATION.md) links the encoder and decoder controls, the [compile matrix](evidence/compile-matrix/VALIDATION.md), the [PyTorch and Kineto source map](evidence/source-trace/SOURCE-TRACE.md), and the [profiler UI walkthrough](evidence/ui-captures/README.md). The walkthrough uses the first gradient write to follow a copy and uses the existing-gradient case to match one in-place add across the profiler tools.

The Transformer experiment changes only the gradient-storage condition for `linear1.weight`. It runs an eager encoder block, mean squared error backward, and an SGD update. It compares an unset gradient, a pre-existing zero buffer, a hook that records only a storage address, and a hook that retains the incoming tensor. The manifest checks exact numerical equality of the loss, every parameter gradient, and every post-step parameter across arms. It also records whether the hooked gradient and stored gradient share a data pointer. A separate two-microbatch control verifies that backward accumulates both gradients in the same buffer and that clearing the buffer between microbatches discards the first gradient.

## Reproduce with PyTorch Profiler

The [public-wheel sample](evidence/public-wheel/) was captured on one H200 MIG slice using PyTorch 2.15.0+cu132 and Python 3.12. It independently reproduces the add and the 4 MiB copy. The [full-H200 audit](evidence/h200-encoder-audit/AUDIT.md) uses a different pinned build and remains the source for the comparative timing and Nsight measurements.

On Linux x86-64 with Python 3.12 and a CUDA device visible to the process, use the [official CUDA 13.2 wheel index](https://download.pytorch.org/whl/cu132/torch/):

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install 'torch==2.15.0+cu132' --index-url https://download.pytorch.org/whl/cu132
# If several CUDA devices are visible, select one with CUDA_VISIBLE_DEVICES first.
python -I training_step.py torch --output evidence/raw/reader-trace
python analyze_training.py --torch-only evidence/raw/reader-trace
```

To inspect the sample without a GPU, decompress [training.sample.json.gz](evidence/public-wheel/training.sample.json.gz) and open the JSON in the [Perfetto UI](https://ui.perfetto.dev). Search for `retained_hook` and the linked device-to-device copy. Use `metadata_hook` as the control.

```bash
gzip -cd evidence/public-wheel/training.sample.json.gz > training.sample.json
```

The sample leaves all capture events and flow links in place and retains only the trace format fields at the top level. The [copy query](evidence/public-wheel/gradient-copy.sql) reproduces the 4,194,304-byte copy in the `retained_hook` case. The [add query](evidence/ui-captures/perfetto-add.sql) follows the vectorized FP32 add in the `existing_grad` case. Run either from the Perfetto SQL tab or the [Trace Processor CLI](https://perfetto.dev/docs/getting-started/command-line-analysis). The exported file omits the original host name and absolute capture path. See the [runtime and numerical checks](evidence/public-wheel/runtime.json) and [verified trace summary](evidence/public-wheel/trace-summary.json).

## Capture on your own GPU

Use Linux, Bash, GNU coreutils and a CUDA-enabled PyTorch environment with exactly one visible device. Choose a device you have access to. If needed, set `CUDA_VISIBLE_DEVICES` before running the scripts. Use a new directory for every run. Leave the same Python environment and device selected across captures.

The encoder and decoder runners need `nsys` on PATH. The optional Compute pass requires `ncu` and GPU counter access. The PyTorch-only commands above work without Nsight. The article used Nsight Systems 2026.1.3 and Nsight Compute 2026.2.1. Other installations may produce different kernels or report formats. The analyzers check this specific workload and may reject a changed launch shape or storage path.

```bash
run=evidence/raw/encoder
bash run.sh encoder "$run" 123
bash capture-compute.sh "$run" "$run-compute" --memory-sections --call-stack
bash run.sh decoder evidence/raw/decoder 123
COMPILE_PROBE_MODES="eager default reduce-overhead" bash run-compile.sh evidence/raw/modes
```

Each run records the scripts and hashes, runtime details and logs. Inspect `summary.json` for a training or compiler run and `verified-report.json` for Compute. A failed compiler mode records its exit status and log in its own subdirectory. See the [preset matrix](evidence/compile-matrix/VALIDATION.md) for version-specific diagnostics.

The encoder runner collects plain timing, PyTorch JSON and two Systems reports with SQLite exports. One Systems pass enables autograd NVTX annotations. Compute selects the corresponding add using its worker NVTX range and kernel name, checks the launch dimensions and compares runtime and numerical manifests against the annotated run. Omit the two optional flags for a smaller counter collection.

The plain timing covers gradient preparation, forward, backward, SGD, and final device synchronization. Restoring parameter values and installing or removing hooks happen outside the timed boundary. Four full warmup rounds precede timing. Each consecutive four-round block puts every condition in each position once, using a seeded random base order for that block. Pass a different seed to repeat with another schedule on the same GPU.

## Validate and render

To repeat the checks and render figures, use the encoder directory above. Matplotlib is required only for rendering figures.

```bash
python3 analyze_training.py "$run" > "$run/summary.json"
python3 plot_evidence.py "$run" "$run/summary.json" "$run/figures"
python3 verify_compute.py "$run/autograd-nvtx.sqlite" --compute-csv "$run-compute/counters.csv"
```

The examples store captures and logs in the ignored `evidence/raw/` directory on your machine. Use compact exports and derived figures for review. Original full-device reports are not distributed. Historical checksum lists preserve the original filenames, including former runner names. The capture-specific thread and correlation values in those files are examples and vary between runs.
