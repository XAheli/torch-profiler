# H200 encoder experiment audit

This campaign supersedes the initial two-run encoder capture for inference. The original [run record](../h200-encoder/RUNS.md) and its raw artifacts are retained.

## Changes to the controls

| Gap in the initial run | Control exercised here |
| --- | --- |
| Equality was checked only on the target gradient and loss. | Checked all 12 parameter gradients and all 12 post-SGD parameter values against the same initial state. Exact numerical equality passed in every mode. |
| Hook setup and removal were inside the timed step. | Moved them outside the wall-clock interval and changed the measurement to three separate process sets of 40 paired rounds, with dedicated warmups and a seeded balanced order. The hook callback itself still ran in backward. |
| The pre-existing zero buffer simulated accumulation. | Added a nonzero two-microbatch check. The second backward kept the same gradient buffer and doubled the first gradient exactly. Clearing it between backward passes discarded the first contribution. |
| The original Compute capture selected an occurrence by launch order. | Recreated the run with autograd NVTX annotations. In Systems, verified that the CUDA launch belongs to the worker's `AccumulateGrad → aten::add_` scope inside the caller's `existing_grad` region. In Compute, selected by the autograd NVTX parent and kernel name. The scope produced exactly one report row without `--launch-skip`. |
| A plain Systems timeline did not name the worker's PyTorch operator. | Kept the plain Systems capture and added a separate annotated capture to establish the operator stacks. This also prevents mistaking the display of a caller annotation for instrumentation of another CPU thread. |

## Provenance and artifacts

All three process sets used the same leased full H200 on .184, 132 SMs, driver 580.82.07, the same sealed image, and PyTorch `d08ee14d4afa1fddb979cc2b87a911b368e09a37`. The input and initialization seed remained 123. The timing-order seed changed per run. The pinned image uses Python 3.12.16 and CUDA 13.3. The workload is one eager FP32 Transformer encoder block, input shape `[4, 128, 512]`, an MSE loss and one SGD update. The selected weight has shape `[2048, 512]`.

| Order seed | Raw directory under `.184:~/space/torch-profiler/runs/` | Samples and trace summaries |
| --- | --- | --- |
| 123 | `audit-encoder-20261214T104201Z` | [Samples](seed123-step-wall.csv), [trace summary](seed123-summary.json) |
| 456 | `audit-encoder-456-20261214T104333Z` | [Samples](seed456-step-wall.csv), [trace summary](seed456-summary.json) |
| 789 | `audit-encoder-789-20261214T104406Z` | [Samples](seed789-step-wall.csv), [trace summary](seed789-summary.json) |
| 123, counter pass | `audit-ncu-20261214T104318Z` | [Matched Compute report fields](compute-report.json) |
| 789, counter repeat | `audit-ncu-repeat-20261214T104605Z` | [Matched Compute report fields](compute-report-repeat.json) |

Raw captures, all four runtime manifests per process set, lease and device snapshots, captured script versions, and logs are also copied into the ignored local `evidence/raw/` folder. The Nsight Systems and Compute manifests for the annotated counter workload matched byte-for-byte. [Raw artifact hashes](raw-artifacts.sha256)

## What the evidence establishes

The training case replicated across all three process sets. The metadata hook preserved incoming gradient storage. Retention required one 4 MiB device-to-device copy on the worker thread. A pre-existing gradient caused one target add kernel. In seed 123, the copy joined through `aten::copy_`, PyTorch external ID 1654 and CUDA correlation 4756. The plain Systems capture independently located the worker’s `cudaMemcpyAsync` and device copy via correlation 6968. The annotated Systems add used correlation 4254 and exposed both the accumulation parent and ATen operator. CUDA correlation IDs are scoped to a capture. [Trace figure](gradient-copy-timelines.svg)

The NVTX-scoped Compute capture reported one vectorized add with grid `[1024, 1, 1]` and block `[128, 1, 1]`, matching the Systems launch. It ran with cache control enabled and clock control disabled. Across the two captures, the DRAM read counters were 8.394496 and 8.394752 Mbyte. The write counters were 0 and 768 bytes. These counters describe the DRAM traffic seen in the replay collection window. The add still updates the gradient buffer in both captures. The copy’s 4 MiB is a CUDA activity payload. Capture and report import again produced the Python `utf-8-sig` diagnostic after a usable report was generated. The reported kernel and counter row were read back and verified.

The timing comparison of interest is retaining-hook minus metadata-only-hook within each round. The three observed medians were 11.24, 6.81, and 0.17 µs, with 27/40, 24/40 and 20/40 positive rounds. The observed difference is inconsistent in magnitude and includes Python callback and execution costs. The clocks were not locked and the three runs share one GPU. The timings do not support a stable step-speedup claim. [Paired timing plot](paired-hook-step-wall.svg)

I also checked that the verifier rejects three deliberately damaged copies of the evidence: removed worker NVTX scopes, altered Compute launch geometry, and an incomplete timing round.

## Source and capture boundaries

- The eager autocast state, gradient dtype and tensor shapes are fixed by the workload. The verified branch is dense eager autograd with FP32 gradient storage and one SGD update. It should not be generalized to compiled backward, sparse gradients, AMP, or distributed gradient ownership without separate captures.
- The engine schedules CUDA backward work on a worker. The annotation on the caller identifies the trial; the native autograd NVTX scopes identify the worker-side operator. [Engine worker assignment](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/engine.cpp#L96-L104), [PyTorch native NVTX callback registration](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/profiler/standalone/nvtx_observer.cpp#L150-L177)
- A missing gradient may reuse eligible storage. Existing compatible storage uses in-place accumulation. Retaining a reference blocks the storage-reuse predicate for this dense gradient. [Accumulation branches](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/functions/accumulate_grad.h#L180-L252), [Reference-count predicate](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/variable.h#L205-L218), [Layout-preserving copy](https://github.com/pytorch/pytorch/blob/d08ee14d4afa1fddb979cc2b87a911b368e09a37/torch/csrc/autograd/utils/grad_layout_contract.h#L55-L75)
