# Gradient storage across compile modes

## What the interventions control

The same tensor hook retains the incoming gradient for both arms. At the same leaf-node prehook immediately before `AccumulateGrad`, the release arm clears that reference and the retaining arm keeps it. In both arms the hook sees the incoming gradient's storage address, leaves its values alone, and starts with `.grad = None`. The experiment compares loss, all parameter gradients, and all post-SGD parameter values to an eager reference, and checks exact numerical equality between the two interventions within a mode. It also checks storage outcomes before collection and during PyTorch Profiler collection.

The main matrix uses one full H200, the sealed CUDA 13.3 image and PyTorch `d08ee14d4afa1fddb979cc2b87a911b368e09a37`. The encoder input, loss, optimizer and seed are the same across modes. Inductor compiles the encoder forward with `fullgraph=True`; AOTAutograd supplies its backward. Loss evaluation, the leaf accumulator and optimizer are outside the compiled region in these captures. Each mode gets its own process and compiler caches, and trace collection follows eight warmup steps and the numerical checks. The experiment records observed graph launches and target copies. It measures no warm-step performance.

## Cache registration check

The read-only diagnostic records whether the incoming gradient's exact TensorImpl is registered as cached, using the private query exposed by the pinned build. It also logs the reference count seen at the Python prehook. The count there is not the count inside the C++ accumulator, because Python wrappers and the hook call itself can affect it. See [cache query binding](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/Module.cpp#L2863-L2873).

The ablation runs only in the separately invoked diagnostic process. It keeps the retained Python reference and temporarily unregisters just the incoming gradient TensorImpl before accumulation. It re-registers the same tensor after backward. It neither disables graph replay nor changes the model or tensor values. The unregistration arm made `.grad` use distinct storage and produced one 4 MiB CUDA device-to-device copy. With its cache registration intact, the retained-gradient arm reused storage and produced no such copy. Both had graph replay. This isolates the role of the registration in the observed graph-enabled path. Use the probe as a diagnostic, not as a user-facing optimization or a supported setting.

The source links are [CUDA Graph output cache registration](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/_inductor/cudagraph_trees.py#L1722-L1741), [cached-reference allowance in AccumulateGrad](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/functions/accumulate_grad.h#L185-L199), and [ordinary refcount and Python wrapper checks](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/variable.h#L205-L218). These describe the observed mechanism for eligible dense gradients. Other layout constraints, hooks, graph breaks, explicit Compiled Autograd, and compiled optimizers are separate cases.

## Reproduction and provenance

From `operator-to-kernel/`, select one CUDA device as in the [setup](../../README.md). The full matrix below requires support for the listed modes. The last two runs use private APIs on the pinned revision. The runner copies its scripts into the raw directory, records logs and exit status per mode, and separates per-mode Inductor and Triton caches. Inspect the original stdout/stderr when a capture fails or a graph is skipped.

```bash
run=evidence/raw/matrix
diagnostic_run=evidence/raw/diagnostic
ablation_run=evidence/raw/ablation
bash run-compile.sh "$run"
python3 analyze_compile.py "$run" > "$run/summary.json"
COMPILE_PROBE_MODES=lite bash run-compile.sh evidence/raw/lite

COMPILE_PROBE_MODES="eager default reduce-overhead" \
  bash run-compile.sh "$diagnostic_run" --inspect-cache
python3 analyze_compile.py "$diagnostic_run" --modes eager default reduce-overhead

COMPILE_PROBE_MODES=reduce-overhead \
  bash run-compile.sh "$ablation_run" --inspect-cache --test-cache-registration
python3 analyze_compile.py "$ablation_run" --modes reduce-overhead
```

The targeted read-only diagnostics and registry ablation were run in separate processes on the second full H200. Comparisons within each campaign use a single device. These captures establish storage and event behavior, without pooling device timing or compiler tuning costs. We also repeated the `default` and `reduce-overhead` checks with the public PyTorch 2.15.0+cu132 wheel on a single H200 MIG slice. That is a separate compatibility result.

The pinned source exposes five named Inductor presets. The original matrix covered four. The follow-up covers `lite` with the same image, input and full H200 as the original matrix. `lite` defaults to operator fallbacks and disables several transformation passes. Its trace still shows the compiled forward and AOTAutograd backward regions. `reduce-overhead` adds graph capture to the default mode options. The two max-autotune presets enable the same autotuning and coordinate-descent settings. `max-autotune` adds graph capture. The trace records whether the graph launches actually took place. [Inductor presets on the measured revision](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/_inductor/__init__.py#L350-L410)

## Verified matrix

Both interventions produced the same loss, numerical gradients, and SGD updates within each mode. Compiled modes also matched the eager reference within the tolerances in `compile_probe.py`.

| Mode | CUDA Graph calls per profiled iteration | Target copy with reference retained | Target copy with reference released at node entry |
| --- | ---: | ---: | ---: |
| Eager | 0 | 4 MiB | 0 |
| `default` | 0 | 4 MiB | 0 |
| `lite` (follow-up) | 0 | 4 MiB | 0 |
| `reduce-overhead` | 2 | 0 | 0 |
| `max-autotune-no-cudagraphs` | 0 | 4 MiB | 0 |
| `max-autotune` | 2 | 0 | 0 |

In the two graph modes, one launch was inside the forward `Torch-Compiled Region` and the other inside `CompiledFunctionBackward`. All modes still exposed 12 leaf `AccumulateGrad` nodes. Keeping or releasing the Python reference changed storage behavior in the non-graph runs. The max-autotune pair produced opposite storage behavior under the two graph settings, and both logged GEMM autotuning. The isolated registration ablation within unchanged `reduce-overhead` replay provides the more direct mechanism check.

| Campaign | Original run ID | Checked summary |
| --- | --- | --- |
| Main matrix, full H200 | `compile-matrix-20261214T110733Z/` | [Five modes](main-matrix.json) |
| `lite` follow-up, same full H200 | `compile-lite-20261214T113414Z/` | [Lite results](lite.json) · [Raw checksums](lite-raw.sha256) |
| Read-only cache checks, full H200 | `compile-cache-diagnostic-20261214T110934Z/` | [Registered TensorImpls](cache-diagnostic.json) |
| Cache ablation, full H200 | `compile-cache-ablation-20261214T111036Z/` | [Ablation and graph contexts](cache-ablation.json) |
| PyTorch 2.15.0+cu132 public wheel on MIG | `compile-public-wheel.lIB8JM` | [Default and graph-enabled compatibility check](public-wheel.json) |

The main matrix runner's source file was updated in place while the cold run was active. Bash reported a syntax error in the final wrapper after the five child runs had written zero exit codes, results and complete traces. The run's copied scripts still match their original hashes. I recovered the post-run GPU snapshot separately and kept it under its actual collection timestamp. Use distinct source deployment directories for independent launches. [Raw artifact checksums](raw-artifacts.sha256)

The stable PyTorch 2.15 documentation lists the four presets in the original matrix. The `lite` result here uses pinned source. In the sealed image, `torch._inductor.list_mode_options()` returned five presets and `torch._inductor.list_options()` returned 647 backend option keys. Custom experiments use `options` in place of `mode`. For example, `options={"max_autotune": True, "triton.cudagraphs": False}` sets two flags explicitly and leaves the other settings at their effective defaults. `dynamic`, `fullgraph` and backend choice are separate compilation settings. The matrix keeps those axes fixed. [PyTorch 2.15 compile API](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) · [Pinned validation of mode and options](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/__init__.py#L3308-L3318)
