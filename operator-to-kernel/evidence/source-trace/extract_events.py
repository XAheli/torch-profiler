"""Extract and verify the exact trace records cited by SOURCE-TRACE.md."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3


COPY_BYTES = 4_194_304


def covers(parent, child):
    return (
        parent["ts"] <= child["ts"]
        and child["ts"] + child["dur"] <= parent["ts"] + parent["dur"]
    )


def named(events, category, name):
    return [
        e for e in events
        if e.get("ph") == "X" and e.get("cat") == category and e["name"] == name
    ]


def read_trace(path):
    return json.loads(path.read_text())["traceEvents"]


def copy_chain(events, condition, correlation, external_id):
    caller, = named(events, "user_annotation", condition)
    runtime, = [
        e for e in named(events, "cuda_runtime", "cudaMemcpyAsync")
        if e["args"].get("correlation") == correlation
    ]
    operator, = [
        e for e in named(events, "cpu_op", "aten::copy_")
        if e["args"].get("External id") == external_id
    ]
    accumulator, = [
        e for e in named(events, "cpu_op", "torch::autograd::AccumulateGrad")
        if e["tid"] == operator["tid"] and covers(e, operator)
    ]
    device, = [
        e for e in named(events, "gpu_memcpy", "Memcpy DtoD (Device -> Device)")
        if e["args"].get("correlation") == correlation
    ]
    flow_start, = [
        e for e in events
        if e.get("cat") == "ac2g" and e.get("ph") == "s" and e.get("id") == correlation
    ]
    flow_end, = [
        e for e in events
        if e.get("cat") == "ac2g" and e.get("ph") == "f" and e.get("id") == correlation
    ]
    if not (
        caller["tid"] != operator["tid"] == runtime["tid"]
        and covers(caller, accumulator) and covers(operator, runtime)
        and runtime["args"]["External id"] == device["args"]["External id"] == external_id
        and device["args"]["bytes"] == COPY_BYTES
        and all(
            endpoint[key] == event[key]
            for endpoint, event in ((flow_start, runtime), (flow_end, device))
            for key in ("pid", "tid", "ts")
        )
    ):
        raise ValueError(f"Trace links changed for {condition}")
    return {
        "caller": caller,
        "accumulator": accumulator,
        "operator": operator,
        "runtime": runtime,
        "device": device,
        "flow_start": flow_start,
        "flow_end": flow_end,
    }


def systems_copy(path):
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        row, = db.execute("""
            SELECT caller.globalTid AS caller_tid, r.globalTid AS worker_tid,
                   r.correlationId AS correlation, name.value AS api,
                   r.start AS api_start_ns, r.end AS api_end_ns,
                   m.start AS device_start_ns, m.end AS device_end_ns,
                   m.deviceId AS device, m.streamId AS stream, m.bytes, kind.name AS copy_kind
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN CUPTI_ACTIVITY_KIND_MEMCPY m USING (correlationId)
            JOIN ENUM_CUDA_MEMCPY_OPER kind ON kind.id = m.copyKind
            JOIN StringIds name ON name.id = r.nameId
            JOIN NVTX_EVENTS caller ON r.start BETWEEN caller.start AND caller.end
            WHERE caller.text = 'retained_hook' AND caller.globalTid != r.globalTid
              AND kind.name = 'CUDA_MEMCPY_KIND_DTOD' AND m.bytes = ?
        """, (COPY_BYTES,)).fetchall()
    if row["correlation"] != 6968 or row["api"] != "cudaMemcpyAsync_v3020":
        raise ValueError("Unexpected Nsight Systems capture")
    return dict(row)


def graph_launches(events, condition):
    caller, = named(events, "user_annotation", condition)
    launches = []
    for api in named(events, "cuda_runtime", "cudaGraphLaunch"):
        if not covers(caller, api):
            continue
        correlation = api["args"]["correlation"]
        device_events = [
            e for e in events
            if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}
            and e["args"].get("correlation") == correlation
            and e["args"].get("graph id")
        ]
        graph_id, = {e["args"]["graph id"] for e in device_events}
        launches.append({
            "runtime": api,
            "graph_id": graph_id,
            "device_event_counts": dict(Counter(e["cat"] for e in device_events)),
        })
    if {e["graph_id"] for e in launches} != {5, 8} or len(launches) != 2:
        raise ValueError(f"Graph launches changed for {condition}")
    return sorted(launches, key=lambda e: e["runtime"]["ts"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_root", type=Path)
    raw = parser.parse_args().raw_root
    encoder = raw / "audit-encoder-20261214T104201Z"
    ablation = raw / "compile-cache-ablation-20261214T111036Z" / "reduce-overhead"
    ablation_events = read_trace(ablation / "compile.json")
    output = {
        "eager_kineto": copy_chain(read_trace(encoder / "training.json"), "retained_hook", 4756, 1654),
        "eager_systems": systems_copy(encoder / "training.sqlite"),
        "reduce_overhead_kineto": copy_chain(
            ablation_events, "temporarily_unregister_cached_grad", 891, 660
        ),
        "reduce_overhead_graphs": {
            condition: graph_launches(ablation_events, condition)
            for condition in (
                "retain_until_accumulate", "release_before_accumulate", "temporarily_unregister_cached_grad"
            )
        },
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
