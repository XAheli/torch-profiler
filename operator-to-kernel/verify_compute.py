"""Match a Compute report to one CUDA launch in an autograd-NVTX Systems trace."""

import argparse
import csv
import json
import sqlite3
from pathlib import Path


def select_launch(path):
    with sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        # Compare runtime start with ranges on the submitting thread. The caller's
        # outer range identifies the trial, not the autograd worker's NVTX stack.
        row, = db.execute("""
            WITH ranges AS (
                SELECT n.start, n.end, n.globalTid, COALESCE(n.text, s.value) AS label
                FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
            )
            SELECT r.correlationId AS systems_correlation, r.globalTid AS worker_tid,
                   caller.globalTid AS caller_tid, caller.label AS condition,
                   parent.label AS worker_parent, op.label AS worker_operator,
                   name.value AS kernel, k.gridX, k.gridY, k.gridZ, k.blockX, k.blockY, k.blockZ
            FROM CUPTI_ACTIVITY_KIND_RUNTIME r
            JOIN CUPTI_ACTIVITY_KIND_KERNEL k USING (correlationId)
            JOIN StringIds name ON name.id = k.demangledName
            JOIN ranges parent
              ON parent.globalTid = r.globalTid AND r.start BETWEEN parent.start AND parent.end
              AND parent.label LIKE 'torch::autograd::AccumulateGrad,%'
            JOIN ranges op
              ON op.globalTid = r.globalTid AND r.start BETWEEN op.start AND op.end
              AND op.label LIKE 'aten::add_,%' AND op.start >= parent.start AND op.end <= parent.end
            JOIN ranges caller
              ON r.start BETWEEN caller.start AND caller.end AND caller.label = 'existing_grad'
              AND caller.globalTid != r.globalTid
            WHERE name.value LIKE '%vectorized_elementwise_kernel<%CUDAFunctor_add<float>%'
        """).fetchall()
        return dict(row)


def verify_report(selection, path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    units = rows[0]
    row, = [entry for entry in rows if entry["ID"].isdigit()]
    if "vectorized_elementwise_kernel" not in row["Kernel Name"] or "CUDAFunctor_add<float>" not in row["Kernel Name"]:
        raise ValueError("Compute report selected a different kernel")
    for kind in ("grid", "block"):
        for axis in ("x", "y", "z"):
            column = f"launch__{kind}_dim_{axis}"
            if int(row[column]) != selection[f"{kind}{axis.upper()}"]:
                raise ValueError(f"Compute launch geometry differs in {column}")
    metrics = {}
    for name in ("dram__bytes_read.sum", "dram__bytes_write.sum"):
        metrics[name] = {"value": float(row[name]), "unit": units[name]}
    return {"selection": selection, "compute_kernel": row["Kernel Name"], "metrics": metrics}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("systems_sqlite", type=Path)
    parser.add_argument("--compute-csv", type=Path)
    args = parser.parse_args()
    selection = select_launch(args.systems_sqlite)
    output = verify_report(selection, args.compute_csv) if args.compute_csv else selection
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
