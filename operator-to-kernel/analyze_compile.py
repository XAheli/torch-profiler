"""Read the compile-mode captures without comparing profiled durations."""

import argparse
import collections
import json
from pathlib import Path


MODES = ("eager", "default", "reduce-overhead", "max-autotune-no-cudagraphs", "max-autotune")


def contains(parent, child):
    return parent["ts"] <= child["ts"] < parent["ts"] + parent["dur"]


def inspect_mode(directory):
    exit_code = int((directory / "exit-code.txt").read_text())
    if exit_code:
        return {"exit_code": exit_code, "log": str(directory / "run.log")}
    result = json.loads((directory / "result.json").read_text())
    trace = json.loads((directory / "compile.json").read_text())["traceEvents"]
    cpu = [e for e in trace if e.get("cat") == "cpu_op"]
    runtimes = [e for e in trace if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    device = collections.defaultdict(list)
    for event in trace:
        if event.get("cat") in ("gpu_memcpy", "kernel") and "correlation" in event.get("args", {}):
            device[event["args"]["correlation"]].append(event)
    result["trace"] = {}
    for condition, check in result["checks"].items():
        scope, = [
            e for e in trace if e.get("cat") == "user_annotation" and e.get("name") == condition
        ]
        nodes = [
            e for e in cpu if e["name"] == "torch::autograd::AccumulateGrad" and contains(scope, e)
        ]
        copies = [
            e for e in cpu if e["name"] == "aten::copy_" and any(
                node["tid"] == e["tid"] and contains(node, e) for node in nodes
            )
        ]
        payload_matches = []
        for copy in copies:
            external = copy["args"].get("External id")
            for launch in runtimes:
                if (launch["tid"] != copy["tid"] or not contains(copy, launch)
                        or launch["args"].get("External id") != external):
                    continue
                for activity in device[launch["args"].get("correlation")]:
                    if (activity.get("cat") == "gpu_memcpy" and "DtoD" in activity["name"]
                            and activity["args"].get("bytes") == result["gradient_bytes"]
                            and activity["args"].get("External id") == external):
                        payload_matches.append({
                            "bytes": result["gradient_bytes"], "external_id": external,
                            "correlation": activity["args"]["correlation"],
                            "worker_tid": launch["tid"], "caller_tid": scope["tid"],
                        })
        expected_copies = int(not check["stored_alias_of_incoming"])
        if len(payload_matches) != expected_copies:
            raise RuntimeError(
                f"{directory.name} {condition}: expected {expected_copies} target calls, got {payload_matches}"
            )
        regions = [
            e for e in cpu if contains(scope, e) and (
                "Torch-Compiled Region" in e["name"] or "CompiledFunctionBackward" in e["name"]
            )
        ]
        graph_launches = [
            {
                "api": launch["name"],
                "tid": launch["tid"],
                "compiled_context": [
                    region["name"] for region in regions
                    if region["tid"] == launch["tid"] and contains(region, launch)
                ],
            }
            for launch in sorted(runtimes, key=lambda event: event["ts"])
            if "GraphLaunch" in launch["name"] and contains(scope, launch)
        ]
        result["trace"][condition] = {
            "accumulate_grad_nodes": len(nodes), "target_sized_copy_matches": payload_matches,
            "compiled_regions": [e["name"] for e in regions],
            "cuda_graph_launches": graph_launches,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--modes", choices=(*MODES, "lite"), nargs="+", default=MODES)
    args = parser.parse_args()
    print(json.dumps({mode: inspect_mode(args.run / mode) for mode in args.modes}, indent=2))


if __name__ == "__main__":
    main()
