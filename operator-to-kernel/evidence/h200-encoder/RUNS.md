# Initial H200 encoder experiment log

The [audited campaign](../h200-encoder-audit/AUDIT.md) supersedes these initial results for inference. This record preserves the original runs and ordinal-based Compute selection.

| Stage | Raw directory on node .184 under `~/space/torch-profiler/runs/` | Verified |
| --- | --- | --- |
| First training process set | `encoder-20261214T103320Z` | Four plain timing arms, PyTorch trace, Systems report and SQLite export |
| Independent repeat on the same GPU | `encoder-repeat-20261214T103530Z` | Same checks from fresh processes and the same sealed image |
| Compute capture of the add | `encoder-ncu-20261214T103515Z` | One counter row for the selected vectorized add, grid 1024 × 1 × 1, block 128 × 1 × 1 |

Both training runs used one full H200, driver 580.82.07, CUDA 13.3, and PyTorch `d08ee14d4afa1fddb979cc2b87a911b368e09a37` from sealed image `97b51a7fadda8d71d297f319480837844a0dbe1d493c8444965b9818f29e6b84`. The run directories record the lease, GPU identity, Python and native import paths, device before and after records, and SHA-256 hashes. [Checksums for selected original artifacts](raw-artifacts.sha256)

## Checked results

- Both runs gave equal loss and target-gradient values across the four arms. The metadata-only hook reported the same incoming and stored addresses. The hook retaining the incoming tensor reported distinct addresses.
- Each Systems and PyTorch trace showed a worker-thread 4 MiB device-to-device copy in the retaining arm. The existing zero buffer arm had one matched vectorized add for the target parameter. The fresh and metadata-only arms had neither matched event in the inspected accumulation path.
- The first and repeat runs each contain 24 synchronized wall-time samples per condition. Medians ranged from 1.343–1.371 ms and 1.368–1.395 ms, respectively. The distributions overlap, and the run includes optimizer and Python hook costs. No speedup is established. [First samples](first-step-wall.csv), [repeat samples](repeat-step-wall.csv)
- The Compute report selected the add after skipping 17 kernel-name matches verified in the Systems capture. It reported 8.394752 Mbyte of DRAM reads and zero DRAM write bytes under the selected replay and counter configuration. This is the observed DRAM counter, not a measurement of total stores or copy bytes. The 4 MiB is the payload of the separate CUDA memcpy activity. [Compute selection](compute-selection.json)
- The Compute export emitted the known Python `utf-8-sig` diagnostic on capture and reimport. The report opened, the exported CSV contained exactly one target row, and launch geometry was verified. During analysis, the Systems export left its copy source/destination device columns unset, so the verifier used its embedded device-to-device copy-kind enumeration.

## Derived artifacts

- [First trace summary and timings](first-summary.json) and [repeat summary and timings](repeat-summary.json)
- [Matched copy illustration](gradient-copy-timelines.svg)
- [First-run synchronized step samples](training-step-wall.svg)
