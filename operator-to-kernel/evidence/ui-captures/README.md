# Profiler UI verification

The Perfetto example follows a first-write CUDA copy. The Nsight Compute example follows an existing-gradient add kernel. The captures below use the real viewers and preserve their selected events and metrics.

## Perfetto

Open [training.sample.json.gz](../public-wheel/training.sample.json.gz) with **Open trace file**. The file loads locally in the browser. In **Query (SQL)**, run [perfetto-flow.sql](perfetto-flow.sql). The probe returns the flow from `cudaMemcpyAsync` to `Memcpy DtoD (Device -> Device)`, with CUDA correlation **4629**, PyTorch external ID **1654** and **4,194,304 bytes**. [Query screenshot](perfetto-flow-query.png) · [Perfetto UI guide](https://perfetto.dev/docs/visualization/perfetto-ui)

In **Timeline**, the caller's `retained_hook` range encloses backward. At about 12.84 ms from this sample's start, the worker has `torch::autograd::AccumulateGrad` → `aten::copy_` → `cudaMemcpyAsync`. The destination GPU slice starts at about 12.93 ms, lasts 2.976 µs, and shows its incoming flow and CUDA arguments in **Current Selection**. The UI screenshot used the pinned caller, worker and device tracks and selected GPU slice 2456. Those IDs and offsets apply to this sample. [Timeline screenshot](perfetto-flow-timeline.png) · [Caller and worker query](../public-wheel/gradient-copy.sql) · [Native source map](../source-trace/SOURCE-TRACE.md)

For the existing-gradient case, run [perfetto-add.sql](perfetto-add.sql). The public sample returns GPU slice 1073 with correlation 1983. Its **Preceding Flows** entry points to `cudaLaunchKernel` on the autograd worker, under `aten::add_`. The full-H200 PyTorch Profiler export returns GPU slice 1030 with correlation 2042. The full-H200 Nsight Systems export uses correlation 4254. The case, operator, FP32 add symbol and launch geometry agree across captures. [Perfetto add screenshot](perfetto-add-timeline.png) · [Systems and Compute selection](compute-memory-summary.json)

## Nsight Systems

Open the seed-123 `autograd-nvtx.nsys-rep` in Nsight Systems 2026.1.3. In **Timeline View**, expand **CUDA HW → Kernels** and **Threads → pt_autograd_0**. The main Python thread's `existing_grad` range starts at about 14.393 ms. Zoom into 14.86–14.91 ms to see the worker's `AccumulateGrad, op_id = 738` and `aten::add_, op_id = 739` ranges and the CUDA API call underneath.

Right-click the worker's **CUDA API** row, choose **Show in Events View**, and double-click the launch at 14.890 ms. The description shows CUDA correlation **4254**, stream **7**, and the matching GPU activity highlighted above. The GPU event begins at 14.898 ms. Select it from the kernel row to see the demangled FP32 add, grid `[1024,1,1]`, and block `[128,1,1]`. [Systems API screenshot](systems-add-launch.png) · [Systems GPU event screenshot](systems-add-kernel.png) · [NVIDIA timeline correlation guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#timeline-events-correlation)

## Nsight Compute

Open `accumulation_add.ncu-rep` with **File → Open** in Nsight Compute 2026.2.1. The one result is the vectorized FP32 add, with grid `[1024,1,1]` and block `[128,1,1]`. **Context → CPU Call Stack** shows 20 native frames on the launch thread, including `Engine::thread_main`, `AccumulateGrad::apply`, the CUDA dispatch wrapper for `add_.Tensor`, and `cudaLaunchKernel`. **NVTX State** below it shows the worker's `AccumulateGrad` and `aten::add_` ranges. The UI resolves function symbols. Source filenames and line numbers are unavailable in these frames. [Context screenshot](compute-nvtx-context.png) · [Imported stack with addresses and absolute paths omitted](compute-native-stack.txt)

On **Details**, expand **Memory Workload Analysis** and choose **Memory Chart**, with **Values** set to **Transfer Size**. The 1800 × 1800 capture fits the whole chart through the bottom instruction-cache rows and the complete transfer legend. The **Raw** page gives the exact counters behind the rounded chart labels. [Full Memory Chart screenshot](compute-memory-chart.png) · [NVIDIA report UI guide](https://docs.nvidia.com/nsight-compute/NsightCompute/#memory)

The full-H200 report on node .184 was collected with [capture-compute-184.sh](../../capture-compute-184.sh) using `--memory-sections --call-stack`. The script passes `--call-stack --call-stack-type native` to Compute. The original two-counter report uses one replay pass. The stack and chart capture uses 35 passes and logs six unavailable `ctc__` metrics. The matched kernel and geometry were reverified against the Systems SQLite export. This capture measured **8.394240 decimal MB of DRAM reads** and **0 bytes of DRAM writes** under its replay and cache settings. The chart also shows traffic at the L1/TEX and L2 boundaries. The in-place update is visible in the hierarchy even when this report records zero bytes written out to DRAM. [Exact counters](compute-memory-summary.json) · [Raw checksums](compute-memory-raw.sha256) · [NVIDIA call-stack options](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#cpu-call-stack-filtering)

The 4 MiB Perfetto payload counts bytes requested by the first-write device copy. The Compute chart shows hardware traffic for the add kernel through the memory hierarchy. Allocation lifetimes and peak live CUDA memory require a memory recording. For PyTorch allocator events, use a separate run with `profile_memory=True` or a CUDA memory snapshot. The figures above cover activity and traffic. [PyTorch profiler API](https://docs.pytorch.org/docs/stable/profiler.html) · [CUDA memory snapshots](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)

## Reports and provenance

- Perfetto UI version `v59.2-66737606c`. The standalone trace processor `v59.1-1e9c61e98` returned the same flow and payload.
- The Compute stack and chart report and profiler logs are stored on node .184 under `~/space/torch-profiler/runs/audit-ncu-native-stack-ui-20261214T114537Z/`. The local raw report lives in the ignored `evidence/raw` tree. The screenshots, summary and checksums are in this directory.
- The Systems report and SQLite export are stored on node .184 under `~/space/torch-profiler/runs/audit-encoder-20261214T104201Z/` and locally under the corresponding ignored `evidence/raw/` directory. The [selection verifier](../../verify_compute.py) joins the Systems API call to the GPU kernel and checks the Compute report's launch geometry.
