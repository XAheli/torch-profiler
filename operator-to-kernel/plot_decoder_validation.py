"""Render the gradient case checks from two verified decoder runs."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "decoder-validation"
import matplotlib.pyplot as plt


CONDITIONS = {
    "fresh_grad": "Fresh gradient",
    "metadata_hook": "Metadata-only hook",
    "retained_hook": "Retaining hook",
    "released_hook": "Released before accumulation",
}


def values(summary, collector):
    trace = summary[collector]
    return [
        (
            len(trace[f"{case}:microbatch_1"]["target_sized_copies"]) * summary["gradient_bytes"] / (1 << 20),
            trace[f"{case}:microbatch_2"]["accumulation_add_launches"],
        )
        for case in CONDITIONS
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = [json.loads(file.read_text()) for file in (args.first, args.repeat)]
    observations = [values(run, tool) for run in runs for tool in ("pytorch", "nsight_systems")]
    reference = observations[0]
    if any(observed != reference for observed in observations):
        raise ValueError("Expected collectors and runs to agree on these experiment outcomes")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    specs = (
        ("First microbatch", "Target-sized device copy (MiB)", "#a75523"),
        ("Second microbatch", "Gradient accumulation add launches", "#007a83"),
    )
    for index, (ax, (title, xlabel, color)) in enumerate(zip(axes, specs)):
        metric = [pair[index] for pair in reference]
        for i, value in enumerate(metric):
            if value:
                ax.barh(i, value, height=0.45, color=color)
            else:
                ax.scatter([0], [i], marker="|", color=color)
            ax.annotate(f"{value:g}", (value, i), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=10)
        ax.set_xlim(-max(metric) * 0.025, max(metric) * 1.22)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(len(CONDITIONS)), CONDITIONS.values())
    axes[0].invert_yaxis()
    fig.suptitle("Gradient storage and accumulation in a two-microbatch decoder step",
                 fontweight="bold", fontsize=13)
    fig.savefig(args.output, metadata={"Date": None}, bbox_inches="tight")
    args.output.write_text("\n".join(line.rstrip() for line in args.output.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
