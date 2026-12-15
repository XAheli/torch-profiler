"""Cross-check Perfetto attribution against the original single-process encoder JSON."""

import argparse
import csv
import gzip
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "evidence/public-wheel/training.sample.json.gz"
LEAF = "torch::autograd::AccumulateGrad"
SGD = "Optimizer.step#SGD.step"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def contains(parent, event):
    return (
        (parent["pid"], parent["tid"]) == (event["pid"], event["tid"])
        and parent["ts"] <= event["ts"]
        and parent["ts"] + parent["dur"] >= event["ts"] + event["dur"]
    )


def classify(events):
    kernels = [e for e in events if e.get("cat") == "kernel"]
    symbol = Counter(e["name"] for e in kernels).most_common(1)[0][0]
    check(
        "CUDAFunctor_add<float>" in symbol,
        "Most frequent symbol changed. Inspect discover.sql first.",
    )
    calls = [e for e in events if e.get("cat") in ("cuda_runtime", "cuda_driver")]
    scopes = [e for e in events if e.get("cat") in ("cpu_op", "user_annotation")]
    rows = {}
    for gpu in kernels:
        if gpu["name"] != symbol:
            continue
        args = gpu["args"]
        corr = args["correlation"]
        ext = args["External id"]
        (api,) = [
            e
            for e in calls
            if e["args"].get("correlation") == corr
            and e["args"].get("External id") == ext
        ]
        check(
            sorted(
                e["ph"]
                for e in events
                if e.get("cat") == "ac2g" and e.get("id") == corr
            )
            == ["f", "s"],
            f"Missing flow {corr}",
        )
        parents = [e for e in scopes if contains(e, api)]
        (op,) = [e for e in parents if e.get("args", {}).get("External id") == ext]
        enclosing = [e for e in parents if e is not op and contains(e, op)]
        parent = (
            min(enclosing, key=lambda e: e["dur"])["name"] if enclosing else "[NULL]"
        )
        geometry = " / ".join(",".join(map(str, args[k])) for k in ("grid", "block"))
        check(corr not in rows, "Expected one kernel per eager launch")
        rows[corr] = (ext, api["name"], op["name"], parent, geometry, symbol)
    return rows


def verify(events, csv_path=None):
    rows = classify(events)
    counts = Counter((r[2], r[3]) for r in rows.values())
    expected = {
        ("aten::add_", SGD): 48,
        ("aten::add_", LEAF): 1,
        ("aten::add", "[NULL]"): 4,
    }
    for node, n in [("SelectBackward0", 8), ("ViewBackward0", 4)]:
        expected[("aten::add_", "autograd::engine::evaluate_function: " + node)] = n
    check(counts == expected, f"Unexpected scope counts: {counts}")
    (geometry,) = [r[4] for r in rows.values() if r[3] == LEAF]
    check(
        Counter(r[3] for r in rows.values() if r[4] == geometry) == {SGD: 8, LEAF: 1},
        "Unexpected matching launch group",
    )
    if csv_path:
        with csv_path.open(newline="") as f:
            sql = list(csv.DictReader(f))
        actual = {
            int(r["correlation"]): (
                int(r["external_id"]),
                r["launch_api"],
                r["operator"],
                r["parent"],
                r["geometry"],
                r["kernel"],
            )
            for r in sql
        }
        check(
            len(sql) == len(rows) and actual == rows,
            "SQL and raw event attribution differ",
        )
    for (op, parent), n in counts.most_common():
        print(f"{n:2}  {op}  {parent}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=SAMPLE)
    parser.add_argument(
        "--csv", type=Path, help="Perfetto parents.sql output from the same file"
    )
    args = parser.parse_args()
    opener = gzip.open if args.trace.suffix == ".gz" else open
    with opener(args.trace, "rt") as f:
        verify(json.load(f)["traceEvents"], args.csv)


if __name__ == "__main__":
    main()
