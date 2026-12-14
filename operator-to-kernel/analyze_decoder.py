"""Verify the retained-reference intervention across two decoder microbatches."""

import argparse
import csv
import json
import sqlite3
import statistics
from collections import defaultdict
from pathlib import Path


CONDITIONS = ("fresh_grad", "metadata_hook", "retained_hook", "released_hook")
LABELS = [f"{case}:microbatch_{index}" for case in CONDITIONS for index in (1, 2)]


def inside(parent, child):
    return parent["ts"] <= child["ts"] < parent["ts"] + parent["dur"]


def pytorch(path, target_bytes):
    events = json.loads(path.read_text())["traceEvents"]
    scopes = [e for e in events if e.get("cat") == "user_annotation" and e["name"] in LABELS]
    if sorted(scope["name"] for scope in scopes) != sorted(LABELS):
        raise RuntimeError("Did not capture exactly one PyTorch scope per microbatch and condition")
    ops = [e for e in events if e.get("cat") == "cpu_op"]
    launches = [e for e in events if e.get("cat") == "cuda_runtime"]
    device = defaultdict(list)
    for event in events:
        if event.get("cat") in ("kernel", "gpu_memcpy") and "correlation" in event.get("args", {}):
            device[event["args"]["correlation"]].append(event)
    output = {}
    for scope in scopes:
        nodes = [e for e in ops if e["name"] == "torch::autograd::AccumulateGrad" and inside(scope, e)]
        root_ops = [
            child for child in ops if child["name"] in ("aten::copy_", "aten::add_")
            and any(node["tid"] == child["tid"] and inside(node, child) for node in nodes)
        ]
        copies, adds = [], []
        for op in root_ops:
            external = op["args"]["External id"]
            for api in launches:
                if api["tid"] != op["tid"] or not inside(op, api):
                    continue
                if api.get("args", {}).get("External id") != external:
                    continue
                correlation = api["args"]["correlation"]
                for gpu in device[correlation]:
                    if gpu["args"].get("External id") != external:
                        continue
                    if op["name"] == "aten::copy_" and gpu["cat"] == "gpu_memcpy":
                        if gpu["args"].get("bytes") == target_bytes and "DtoD" in gpu["name"]:
                            copies.append({"external_id": external, "correlation": correlation,
                                           "caller_tid": scope["tid"], "worker_tid": api["tid"]})
                    if op["name"] == "aten::add_" and gpu["cat"] == "kernel":
                        adds.append(correlation)
        output[scope["name"]] = {"target_sized_copies": copies, "accumulation_add_launches": len(adds)}
    return output


def systems(path, target_bytes):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        rows = db.execute("""
            WITH ranges AS (
                SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            ),
            worker_launches AS (
                SELECT caller.label AS backward_case, caller.globalTid AS caller_tid,
                       r.correlationId AS correlation, r.globalTid AS worker_tid, op.label AS op
                FROM CUPTI_ACTIVITY_KIND_RUNTIME r
                JOIN ranges parent
                  ON parent.globalTid = r.globalTid AND r.start BETWEEN parent.start AND parent.end
                  AND parent.label LIKE 'torch::autograd::AccumulateGrad,%'
                JOIN ranges op
                  ON op.globalTid = r.globalTid AND r.start BETWEEN op.start AND op.end
                  AND op.start >= parent.start AND op.end <= parent.end
                  AND (op.label LIKE 'aten::copy_,%' OR op.label LIKE 'aten::add_,%')
                JOIN ranges caller
                  ON r.start BETWEEN caller.start AND caller.end AND caller.label LIKE '%:microbatch_%'
                  AND caller.globalTid != r.globalTid
            )
            SELECT w.backward_case, w.correlation, w.caller_tid, w.worker_tid, 'copy'
            FROM worker_launches w JOIN CUPTI_ACTIVITY_KIND_MEMCPY m ON m.correlationId = w.correlation
            JOIN ENUM_CUDA_MEMCPY_OPER kind ON kind.id = m.copyKind
            WHERE w.op LIKE 'aten::copy_,%' AND kind.name = 'CUDA_MEMCPY_KIND_DTOD' AND m.bytes = ?
            UNION ALL
            SELECT w.backward_case, w.correlation, w.caller_tid, w.worker_tid, 'add'
            FROM worker_launches w JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON k.correlationId = w.correlation
            WHERE w.op LIKE 'aten::add_,%'
        """, (target_bytes,)).fetchall()
    output = {label: {"target_sized_copies": [], "accumulation_add_launches": 0} for label in LABELS}
    for case, correlation, caller, worker, kind in rows:
        if kind == "add":
            output[case]["accumulation_add_launches"] += 1
        else:
            output[case]["target_sized_copies"].append(
                {"correlation": correlation, "caller_tid": caller, "worker_tid": worker}
            )
    return output


def verify_rows(result, name):
    add_counts = set()
    for label, row in result.items():
        copies = row["target_sized_copies"]
        expected_copies = int(label == "retained_hook:microbatch_1")
        if len(copies) != expected_copies:
            raise RuntimeError(f"{name} {label}: expected {expected_copies} target-sized copies, got {copies}")
        if any(copy["caller_tid"] == copy["worker_tid"] for copy in copies):
            raise RuntimeError(f"{name} {label}: copy launched on the caller thread")
        adds = row["accumulation_add_launches"]
        if label.endswith("microbatch_1") and adds:
            raise RuntimeError(f"{name} {label}: first microbatch unexpectedly accumulated in place")
        if label.endswith("microbatch_2"):
            add_counts.add(adds)
    if len(add_counts) != 1 or next(iter(add_counts)) <= 1:
        raise RuntimeError(f"{name}: expected consistent multi-parameter accumulation in microbatch 2")


def timings(path):
    with path.open(newline="") as stream:
        rounds = {}
        for row in csv.DictReader(stream):
            block = rounds.setdefault(int(row["round"]), {})
            condition = row["condition"]
            if condition in block:
                raise RuntimeError("Duplicate condition in a timing round")
            block[condition] = float(row["wall_us"])
    if not rounds or any(set(block) != set(CONDITIONS) for block in rounds.values()):
        raise RuntimeError("Timing file does not contain complete rounds")
    pairs = [block["retained_hook"] - block["released_hook"] for block in rounds.values()]
    return {
        "rounds": len(rounds),
        "median_wall_us": {case: statistics.median(b[case] for b in rounds.values()) for case in CONDITIONS},
        "retained_minus_released_paired_median_us": statistics.median(pairs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    root = parser.parse_args().run
    manifests = [json.loads((root / f"{mode}-runtime.json").read_text()) for mode in ("plain", "torch", "nsys")]
    for manifest in manifests:
        del manifest["mode"]
    if not all(manifest == manifests[0] for manifest in manifests):
        raise RuntimeError("Manifest differs across decoder captures")
    target_bytes = manifests[0]["gradient_bytes"]
    torch_output = pytorch(root / "decoder.json", target_bytes)
    systems_output = systems(root / "decoder.sqlite", target_bytes)
    verify_rows(torch_output, "PyTorch")
    verify_rows(systems_output, "Nsight Systems")
    for label in LABELS:
        if torch_output[label]["accumulation_add_launches"] != systems_output[label]["accumulation_add_launches"]:
            raise RuntimeError(f"Collectors disagree on addition count in {label}")
    print(json.dumps({
        "gradient_bytes": target_bytes, "checks": manifests[0]["checks"],
        "pytorch": torch_output, "nsight_systems": systems_output,
        "timings": timings(root / "time.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
