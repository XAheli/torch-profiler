"""Render the paired trace timing and uninstrumented step samples."""

import argparse
import csv
import json
import random
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "operator-to-kernel"
import matplotlib.pyplot as plt


LABELS = {
    "fresh_grad": "Fresh gradient",
    "existing_grad": "Existing zero buffer",
    "metadata_hook": "Metadata-only hook",
    "retained_hook": "Retaining hook",
}


def save(fig, output, name):
    for extension in ("svg", "png"):
        metadata = {"Date": None} if extension == "svg" else None
        path = output / f"{name}.{extension}"
        fig.savefig(path, dpi=180, bbox_inches="tight", metadata=metadata)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(fig)


def plot_steps(csv_path, output):
    rng = random.Random(123)
    samples = {condition: [] for condition in LABELS}
    with csv_path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            samples[row["condition"]].append(float(row["wall_us"]) / 1000)
    fig, ax = plt.subplots(figsize=(7.8, 3.4), layout="constrained")
    for i, values in enumerate(samples.values()):
        ax.scatter(values, [i + rng.uniform(-0.14, 0.14) for _ in values],
                   alpha=0.58, s=14, color="#007a83", linewidths=0)
        ax.plot(statistics.median(values), i, "|", color="#172e52",
                markersize=18, markeredgewidth=2.5)
    ax.set_yticks(range(len(LABELS)), LABELS.values())
    ax.invert_yaxis()
    ax.set_xlabel("Synchronized training-step wall time (ms)")
    fig.suptitle("One eager Transformer encoder block", fontsize=13, fontweight="bold")
    n = len(next(iter(samples.values())))
    ax.set_title(f"Full NVIDIA H200 · {n} samples per condition · dark tick = median",
                 loc="left", fontsize=9, pad=9)
    ax.grid(axis="x", linewidth=0.6, alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, output, "training-step-wall")


def plot_trace(summary, output):
    display_labels = (
        ["Python backward", "aten::copy_", "cudaMemcpyAsync", "Device copy"],
        ["NVTX backward", "cudaMemcpyAsync", "Device copy"],
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 5.3), layout="constrained",
                             gridspec_kw={"width_ratios": (1.7, 1)})
    collectors = ("pytorch", "nsight_systems")
    names = ("PyTorch Profiler", "Nsight Systems")
    colors = {"caller": "#8695a8", "worker": "#a75523", "gpu": "#007a83"}
    traces = [summary[collector]["retained_hook"]["copy_trace"] for collector in collectors]
    full_width = max(max(start + duration for start, duration in trace["ranges"].values())
                     for trace in traces)
    zoom_ranges = [
        [(start - trace["ranges"]["cudaMemcpyAsync"][0], duration)
         for label, (start, duration) in trace["ranges"].items() if label != labels[0]]
        for trace, labels in zip(traces, display_labels)
    ]
    zoom_left = min(start for ranges in zoom_ranges for start, _ in ranges)
    zoom_right = max(start + duration for ranges in zoom_ranges for start, duration in ranges)
    for (overview, detail), trace, name, labels in zip(axes, traces, names, display_labels):
        entries = trace["ranges"]
        origin = entries["cudaMemcpyAsync"][0]
        for i, label in enumerate(labels):
            start, duration = entries[label]
            category = "caller" if i == 0 else "gpu" if label == "Device copy" else "worker"
            overview.barh(i, duration, left=start, height=0.36, color=colors[category])
            if i:
                detail.barh(i, duration, left=start - origin, height=0.36, color=colors[category])
                detail.text(start - origin + duration + 0.25, i, f"{duration:.1f} µs",
                            va="center", fontsize=8, color=colors[category])
        lane_labels = [
            f"{label} (caller)" if i == 0 else label if label == "Device copy"
            else f"{label} (worker)"
            for i, label in enumerate(labels)
        ]
        overview.set_yticks(range(len(labels)), lane_labels)
        detail.set_yticks([])
        overview.set_xlim(0, full_width * 1.04)
        detail.set_xlim(zoom_left - 1, zoom_right + 7)
        detail.axvline(0, color="#8695a8", linewidth=0.9, linestyle="--")
        overview.set_title(name, loc="left", fontweight="bold")
        detail.set_title(f"Copy detail · correlation {trace['correlation']}", loc="left", fontsize=10)
        for ax in (overview, detail):
            ax.set_ylim(len(labels) - 0.5, -0.5)
            ax.grid(axis="x", linewidth=0.6, alpha=0.3)
            ax.set_axisbelow(True)
            ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1, 0].set_xlabel("Time from this capture’s backward range start (µs)")
    axes[-1, 1].set_xlabel("Time from CUDA copy API start (µs)")
    size_mib = summary["target_bytes"] / (1 << 20)
    fig.suptitle(f"One {size_mib:g} MiB gradient copy, two separately captured timelines",
                 fontsize=13, fontweight="bold")
    save(fig, output, "gradient-copy-timelines")


def plot_paired(runs, output):
    rng = random.Random(123)
    fig, ax = plt.subplots(figsize=(8.3, 3.3), layout="constrained")
    for i, run in enumerate(runs):
        rounds = {}
        with (run / "step-wall.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                rounds.setdefault(int(row["round"]), {})[row["condition"]] = float(row["wall_us"])
        deltas = [row["retained_hook"] - row["metadata_hook"] for row in rounds.values()]
        ax.scatter(deltas, [i + rng.uniform(-0.14, 0.14) for _ in deltas],
                   alpha=0.58, s=15, color="#007a83", linewidths=0)
        ax.plot(statistics.median(deltas), i, "|", color="#172e52",
                markersize=18, markeredgewidth=2.5)
    ax.set_yticks(range(len(runs)), [f"Process set {i + 1}" for i in range(len(runs))])
    ax.invert_yaxis()
    ax.axvline(0, color="#66757f", linestyle="--", linewidth=0.9)
    ax.set_xlabel("Retaining hook − metadata-only hook, paired step wall time (µs)")
    fig.suptitle("Timing difference across independent process sets",
                 fontsize=13, fontweight="bold")
    ax.set_title("Full NVIDIA H200 · one point per paired round · dark tick = median",
                 loc="left", fontsize=9, pad=9)
    ax.grid(axis="x", linewidth=0.6, alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    save(fig, output, "paired-hook-step-wall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeat", action="append", type=Path, default=[])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_steps(args.run / "step-wall.csv", args.output)
    plot_trace(json.loads(args.summary.read_text()), args.output)
    if args.repeat:
        plot_paired([args.run, *args.repeat], args.output)


if __name__ == "__main__":
    main()
