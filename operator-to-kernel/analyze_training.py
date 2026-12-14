"""Validate the trace match and summarize one stage of the training experiment."""

import argparse
import csv
import json
import sqlite3
import statistics
from pathlib import Path

from verify_compute import select_launch


CONDITIONS = ("fresh_grad", "existing_grad", "metadata_hook", "retained_hook")


def contains(outer, inner):
    return outer["ts"] <= inner["ts"] < outer["ts"] + outer["dur"]


def inspect_pytorch(path, target_bytes):
    events = json.loads(path.read_text())["traceEvents"]
    output = {}
    for condition in CONDITIONS:
        region, = [e for e in events if e.get("cat") == "user_annotation" and e["name"] == condition]
        accumulations = [
            e for e in events if e.get("cat") == "cpu_op"
            and e["name"] == "torch::autograd::AccumulateGrad" and contains(region, e)
        ]
        launches = [
            e for e in events if e.get("cat") == "cuda_runtime"
            and any(e["tid"] == node["tid"] and contains(node, e) for node in accumulations)
            and e.get("args", {}).get("correlation") is not None
        ]
        by_correlation = {e["args"]["correlation"]: e for e in launches}
        adds = [
            e for e in events if e.get("cat") == "kernel"
            and e.get("args", {}).get("correlation") in by_correlation
            and "CUDAFunctor_add<float>" in e["name"]
        ]
        copies = [
            e for e in events if e.get("cat") == "gpu_memcpy"
            and e.get("args", {}).get("correlation") in by_correlation
            and e["args"].get("bytes") == target_bytes
            and "DtoD" in e["name"]
        ]
        output[condition] = {"add_count": len(adds), "copy_count": len(copies)}
        if condition == "existing_grad":
            add, = adds
            correlation = add["args"]["correlation"]
            runtime = by_correlation[correlation]
            external_id = runtime["args"]["External id"]
            op, = [
                e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::add_"
                and e.get("args", {}).get("External id") == external_id
            ]
            if (add["args"]["External id"] != external_id or op["tid"] != runtime["tid"]
                    or not contains(op, runtime)):
                raise RuntimeError("PyTorch add did not join from aten::add_ to the CUDA kernel")
            output[condition]["add_launch"] = {
                "grid": add["args"]["grid"], "block": add["args"]["block"],
                "correlation": correlation, "external_id": external_id,
                "kernel": add["name"], "worker_tid": runtime["tid"],
            }
        if condition == "retained_hook":
            copy, = copies
            runtime = by_correlation[copy["args"]["correlation"]]
            external_id = runtime["args"]["External id"]
            op, = [
                e for e in events if e.get("cat") == "cpu_op" and e["name"] == "aten::copy_"
                and e.get("args", {}).get("External id") == external_id
            ]
            if (copy["args"]["External id"] != external_id or op["tid"] != runtime["tid"]
                    or not contains(op, runtime)):
                raise RuntimeError("PyTorch copy did not join from aten::copy_ to device activity")
            output[condition]["copy_trace"] = {
                "correlation": runtime["args"]["correlation"],
                "external_id": external_id,
                "caller_tid": region["tid"], "worker_tid": runtime["tid"],
                "ranges": {
                    label: [e["ts"] - region["ts"], e["dur"]]
                    for label, e in (("Python backward", region), ("aten::copy_", op),
                                     ("cudaMemcpyAsync", runtime), ("Device copy", copy))
                },
            }
    return output


def inspect_systems(path, target_bytes, add_launch):
    output = {}
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        for condition in CONDITIONS:
            region, = db.execute(
                "SELECT start, end, globalTid FROM NVTX_EVENTS WHERE text=?", (condition,)
            ).fetchall()
            start, end, caller_tid = region
            adds = db.execute("""
                SELECT r.correlationId FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
                JOIN CUPTI_ACTIVITY_KIND_KERNEL AS k USING (correlationId)
                JOIN StringIds AS s ON s.id = k.demangledName
                WHERE r.start BETWEEN ? AND ? AND r.globalTid != ?
                  AND s.value LIKE '%vectorized_elementwise_kernel<%CUDAFunctor_add<float>%'
                  AND k.gridX = ? AND k.gridY = ? AND k.gridZ = ?
                  AND k.blockX = ? AND k.blockY = ? AND k.blockZ = ?
            """, (start, end, caller_tid, *add_launch["grid"], *add_launch["block"])).fetchall()
            copies = db.execute("""
                SELECT r.correlationId, r.globalTid, r.start, r.end, m.start, m.end
                FROM CUPTI_ACTIVITY_KIND_RUNTIME AS r
                JOIN CUPTI_ACTIVITY_KIND_MEMCPY AS m USING (correlationId)
                JOIN ENUM_CUDA_MEMCPY_OPER AS kind ON kind.id = m.copyKind
                WHERE r.start BETWEEN ? AND ? AND r.globalTid != ? AND m.bytes = ?
                  AND kind.name = 'CUDA_MEMCPY_KIND_DTOD'
            """, (start, end, caller_tid, target_bytes)).fetchall()
            output[condition] = {"add_count": len(adds), "copy_count": len(copies)}
            if condition == "existing_grad":
                (correlation,), = adds
                output[condition]["add_correlation"] = correlation
            if condition == "retained_hook":
                (correlation, worker, api_start, api_end, gpu_start, gpu_end), = copies
                output[condition]["copy_trace"] = {
                    "correlation": correlation, "caller_tid": caller_tid, "worker_tid": worker,
                    "ranges": {
                        "NVTX backward": [0, (end - start) / 1000],
                        "cudaMemcpyAsync": [(api_start - start) / 1000, (api_end - api_start) / 1000],
                        "Device copy": [(gpu_start - start) / 1000, (gpu_end - gpu_start) / 1000],
                    },
                }
    return output


def summarize(path):
    timings = {condition: [] for condition in CONDITIONS}
    rounds = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            condition = row["condition"]
            time_us = float(row["wall_us"])
            block = rounds.setdefault(int(row["round"]), {})
            if condition in block:
                raise ValueError(f"Duplicate observation in round {row['round']}: {condition}")
            block[condition] = (int(row["order"]), time_us)
            timings[condition].append(time_us)
    expected_positions = set(range(len(CONDITIONS)))
    if not rounds or set(rounds) != set(range(len(rounds))):
        raise ValueError("Missing timing rounds")
    for index, block in rounds.items():
        if set(block) != set(CONDITIONS) or {order for order, _ in block.values()} != expected_positions:
            raise ValueError(f"Incomplete timing round {index}")

    wall = {
        condition: {"n": len(samples), "median_us": statistics.median(samples),
                    "min_us": min(samples), "max_us": max(samples)}
        for condition, samples in timings.items()
    }
    paired = [
        block["retained_hook"][1] - block["metadata_hook"][1] for block in rounds.values()
    ]
    return wall, {
        "median_us": statistics.median(paired), "positive_rounds": sum(d > 0 for d in paired),
        "n": len(paired),
    }


def check_capture(collector, name):
    for condition, row in collector.items():
        expected = (int(condition == "existing_grad"), int(condition == "retained_hook"))
        observed = (row["add_count"], row["copy_count"])
        if observed != expected:
            raise RuntimeError(f"{name} {condition}: expected {expected}, got {observed}")
    copy = collector["retained_hook"]["copy_trace"]
    if copy["caller_tid"] == copy["worker_tid"]:
        raise RuntimeError(f"{name}: expected device copy submission on a worker thread")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--torch-only", action="store_true",
                        help="Verify a PyTorch trace without Nsight or timing artifacts.")
    args = parser.parse_args()
    root = args.run
    torch_manifest = json.loads((root / "torch-runtime.json").read_text())
    target_bytes = torch_manifest["conditions"]["retained_hook"]["gradient_bytes"]
    pytorch = inspect_pytorch(root / "training.json", target_bytes)
    check_capture(pytorch, "PyTorch")
    output = {"target_bytes": target_bytes, "pytorch": pytorch}
    if args.torch_only:
        print(json.dumps(output, indent=2))
        return

    manifest = json.loads((root / "plain-runtime.json").read_text())
    expected_runtime = {k: v for k, v in manifest.items() if k != "mode"}
    for mode in ("torch", "nsys", "autograd_nvtx"):
        if mode == "autograd_nvtx" and not (root / "autograd_nvtx-runtime.json").exists():
            continue
        observed = json.loads((root / f"{mode}-runtime.json").read_text())
        if {k: v for k, v in observed.items() if k != "mode"} != expected_runtime:
            raise RuntimeError(f"{mode} runtime or numerical checks differ from plain mode")

    systems = inspect_systems(root / "training.sqlite", target_bytes, pytorch["existing_grad"]["add_launch"])
    check_capture(systems, "Nsight Systems")
    step_wall, paired = summarize(root / "step-wall.csv")
    output.update({
        "nsight_systems": systems, "step_wall": step_wall,
        "retained_minus_metadata_paired": paired,
    })
    if "accumulation_control" in manifest:
        match = select_launch(root / "autograd-nvtx.sqlite")
        for field in ("grid", "block"):
            geometry = [match[f"{field}{axis}"] for axis in "XYZ"]
            if pytorch["existing_grad"]["add_launch"][field] != geometry:
                raise RuntimeError(f"Autograd NVTX capture changed the target {field} geometry")
        output["nsight_systems_autograd_nvtx"] = match
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
