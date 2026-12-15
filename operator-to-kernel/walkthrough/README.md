# Find the PyTorch operation behind a GPU event

## Start from an unfamiliar trace

1. Download [training.sample.json.gz](../evidence/public-wheel/training.sample.json.gz) using **Download raw file**. Decompress it and open the JSON file in [Perfetto](https://ui.perfetto.dev).
2. Paste [discover.sql](discover.sql) into **Query (SQL)**. Sort by frequency or summed device duration. These are different ways to choose where to investigate. A frequent kernel can be short. Overlapping kernels can inflate summed time.
3. The most frequent exact symbol in the sample contains `CUDAFunctor_add<float>`. Run [parents.sql](parents.sql) to follow each incoming flow to the submitting thread. For your own trace, edit the kernel name pattern to match a symbol from step 2. Inspect each exact name separately. Neither query depends on an example slice, thread or correlation number.
4. Look at the operator and parent columns. Select a kernel in Timeline and follow **Preceding Flows**. Read upward from the CUDA call. A missing parent with a known operator means that Perfetto recorded no enclosing slice. A missing operator means the query could not establish a match. Inspect the original events before inferring why.

![CPU parent breakdown for the 65 launches](figures/parents.png)

The sample covers four encoder steps. Of 65 launches, 61 have an in-place add and four an out-of-place add. Filter the results to grid `1024,1,1` and block `128,1,1`. All nine rows have the same in-place operator. Eight belong to SGD and one to AccumulateGrad. Find that row first, then use its IDs to inspect the trace.

![Operator association and CUDA correlation for one sample launch](figures/ids.png)

The [stream timeline](figures/stream.png) shows earlier work between launch and execution. Compare the [matched ranges](figures/matched-add.png) across separate recordings. The [memory traffic diagram](figures/traffic.png) summarizes selected boundaries from the [complete chart](../evidence/ui-captures/compute-memory-chart.png). See the [UI walkthrough](../evidence/ui-captures/) for the original captures, including the gradient copy.

## Check the results

From `operator-to-kernel/`, use Python 3.10+ and the standard library. The verifier is specific to the single-process encoder example. It validates exact counts, launch geometry and CPU nesting directly from JSON. The two SQL queries also work without Python.

```bash
python walkthrough/verify.py
# Optional CLI comparison, tested with Perfetto trace processor v59.1
trace_processor_shell -q walkthrough/parents.sql evidence/public-wheel/training.sample.json.gz > parents.csv
python walkthrough/verify.py --csv parents.csv
```

To compare a new encoder recording, use the [capture instructions](../README.md) and supply `--trace PATH/TO/training.json` with the CSV from that same file. A different PyTorch version, device or model can change the results. The sample counts are expectations for this experiment only.

## Compiler and hardware evidence

- The [wrapper excerpt](generated.txt) and [launch records](fusion.json) come from a separate PyTorch 2.15.0+cu132 default-mode run on an H200 MIG partition. The wrapper calls matrix multiplication before the Triton kernel adds the bias, applies ReLU and writes a mask. This launch used the driver API.
- The [graph replay comparison](figures/replay.png) uses [selected records](launches.json) from full H200 eager and reduce-overhead runs. Times are relative to each CPU call. The graph sample comes from the [registration experiment](../evidence/compile-matrix/VALIDATION.md). Graph launches may have many device activities. Inspect all activities sharing a launch correlation within the same process and recording. A single flow can omit siblings.
- The [Systems ranges](systems.json) are in nanoseconds. These and the compiled extracts include source hashes. The original binary reports, complete compiler caches and full-device traces are archived separately. See the [evidence inventory](../evidence/final-validation/VALIDATION.md).
- To regenerate the illustrations, install Pillow and Liberation Sans fonts, then run `python walkthrough/figures.py`. The plotting code selects the published example events after attribution. Use the discovery queries to find events in other traces.

## Portable runner validation

On one H200 MIG 3g.71gb partition with Python 3.12.16, PyTorch 2.15.0+cu132, Systems 2026.1.3 and Compute 2026.2.1, a fresh encoder run reproduced all 65 parent classifications. The AccumulateGrad GPU slice changed from 1073 to 1061. Both encoder and decoder analyzers passed. The compiler runner passed for eager, default and reduce-overhead. Compute reopened the report and verified one matching launch. The collector logged an encoding diagnostic and 242 unavailable metrics on the partition. These checks establish workflow compatibility. The article uses the separate full-device collection for the memory chart.
