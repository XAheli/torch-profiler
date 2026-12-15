"""Run with Pillow and Liberation Sans installed. Generates figures from the saved records."""

import gzip
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from verify import classify

root = Path(__file__).resolve().parent
out = root / "figures"
out.mkdir(exist_ok=True)


def new(h):
    global im, d
    im = Image.new("RGB", (1800, h), "white")
    d = ImageDraw.Draw(im)


def label(x, y, t, size=36, color="#192f45", bold=False, anchor="la"):
    f = ImageFont.truetype(
        "LiberationSans-" + ("Bold" if bold else "Regular") + ".ttf", size
    )
    d.text((x, y), t, font=f, anchor=anchor, fill=color)


def box(x, y, w, h, color):
    d.rectangle((x, y, x + w, y + h), fill=color)


blue = "#265b91"
teal = "#007668"
orange = "#ae401d"
gray = "#4b6277"
with gzip.open(root.parent / "evidence/public-wheel/training.sample.json.gz") as stream:
    a = json.load(stream)["traceEvents"]


def event(cat):
    return next(
        i
        for i in a
        if i.get("cat") == cat and i.get("args", {}).get("External id") == 955
    )


k = event("kernel")
api = event("cuda_runtime")
op = event("cpu_op")
acc = next(
    i
    for i in a
    if i["name"] == "torch::autograd::AccumulateGrad"
    and i["tid"] == op["tid"]
    and i["ts"] <= op["ts"] < i["ts"] + i["dur"]
)
sys = json.loads((root / "systems.json").read_text())["ranges"]
new(665)
for col, (title, sub, rows) in enumerate(
    [
        (
            "PyTorch Profiler in Perfetto",
            "Public trace   /   CUDA correlation 1983",
            [(i["ts"] - api["ts"], i["dur"]) for i in [acc, op, api, k]],
        ),
        (
            "Nsight Systems",
            "Full H200   /   CUDA correlation 4254",
            [((x - sys[2][0]) / 1000, (y - x) / 1000) for x, y, n in sys],
        ),
    ]
):
    x = col * 910
    box(x, 0, 880, 655, "#f3f6fa")
    label(x + 28, 24, title, 45, blue, True)
    label(x + 28, 92, sub, 34, gray)
    for j, ((start, dur), t) in enumerate(
        zip(
            rows,
            [
                "AccumulateGrad",
                "aten::add_",
                "cudaLaunchKernel",
                "FP32 add on stream 7",
            ],
        )
    ):
        y = 175 + j * 93
        box(x + 26, y + 4, 12, 45, [blue, blue, teal, orange][j])
        label(x + 57, y, t, 38, bold=j == 3)
        label(x + 845, y + 1, f"{dur:.3f} µs", 38, bold=True, anchor="ra")
    d.line((x + 27, 550, x + 850, 550), fill="#b5c3cf", width=3)
    label(x + 28, 575, "API start to GPU start", 36)
    label(x + 845, 575, f"{rows[-1][0]:.3f} µs", 38, orange, True, "ra")
im.save(out / "matched-add.png")
r = json.loads((root / "launches.json").read_text())
new(710)
for j, (title, group) in enumerate(
    [
        ("Eager   /   one threshold backward launch", r["eager"]),
        ("CUDA Graph   /   backward replay", r["graph"]["868"]),
    ]
):
    y = j * 350
    label(10, y + 5, title, 43, blue, True)
    end = max(i["start_us"] + i["duration_us"] for i in group)
    step = next(
        q
        for q in ([2, 5, 10, 15, 20, 25, 30, 50] if not j else [50, 60, 75])
        if 7 * q >= end
    )
    sc = 1320 / (7 * step)
    for z in range(8):
        x = 400 + sc * z * step
        d.line((x, y + 84, x, y + 245), fill="#c3d2df", width=2)
        label(x, y + 259, str(z * step), 32, gray, anchor="ma")
    label(1780, y + 259, "µs", 32, gray, anchor="ra")
    label(10, y + 91, group[0]["name"], 36)
    label(10, y + 178, "GPU activities", 36)
    for i in group:
        c = i["category"]
        box(
            400 + i["start_us"] * sc,
            y + (92 if c == "cuda_runtime" else 179),
            max(2, i["duration_us"] * sc - 1),
            49,
            {"cuda_runtime": blue, "kernel": teal, "gpu_memset": orange}[c],
        )
    label(
        400,
        y + 304,
        "1 kernel" if not j else "32 kernels (teal) and 1 memory fill (orange)",
        32,
        gray,
    )
im.save(out / "replay.png")
new(445)
b = api["ts"]
end = k["ts"]
prior = sorted(
    (max(b, i["ts"]) - b, min(end, i["ts"] + i["dur"]) - b, i["name"])
    for i in a
    if i.get("args", {}).get("stream") == 7
    and "dur" in i
    and i["ts"] + i["dur"] > b
    and i["ts"] < end
)
assert len(prior) == 5 and all(l[1] <= r[0] for l, r in pairwise(prior))
print(sum(y - x for x, y, t in prior))
label(10, 8, "Stream 7 while the add waits to execute", 43, blue, True)


def xx(u):
    return 320 + 14 * u


for i in range(0, 101, 10):
    x = xx(i)
    d.line((x, 92, x, 315), fill="#b4c8d7", width=2)
    label(x, 320, str(i), 31, gray, anchor="ma")
label(1795, 320, "µs", 31, gray, anchor="ra")
label(10, 111, "CPU launch", 36)
label(10, 242, "GPU stream 7", 36)
box(320, 110, 14 * api["dur"], 48, blue)
label(413, 106, "cudaLaunchKernel", 36, blue, True)
for x, y, name in prior:
    box(xx(x), 242, (y - x) * 14, 52, teal)
label(975, 248, "Earlier matrix multiplication", 32, "white", True, "ma")
x = xx(end - b)
box(x, 242, 14 * k["dur"], 52, orange)
label(x + 52, 177, "Add   3.968 µs", 35, orange, True, "ra")
d.line((320, 209, xx(75), 209), fill=blue, width=3)
label(850, 164, "94.518 µs from API start to kernel start", 32, blue, True, "ma")
label(320, 388, "Time relative to the start of cudaLaunchKernel", 32, gray)
im.save(out / "stream.png")

rows = classify(a)
counts = Counter(r[3] for r in rows.values())
new(510)
label(15, 5, f"{len(rows)} launches of the same FP32 add kernel", 44, blue, True)
for j, (parent, count) in enumerate(counts.most_common()):
    title = parent.split(": ")[-1].split("::")[-1].split("#")[-1]
    if parent == "[NULL]":
        title = "aten::add (no parent)"
    y = 92 + j * 83
    label(15, y, title, 39, bold=j == 4)
    box(487, y, count * 24, 49, orange if j == 4 else teal)
    label(512 + count * 24, y, str(count), 40, orange if j == 4 else blue, True)
im.save(out / "parents.png")

new(442)
for j, (name, detail, left, right) in enumerate(
    [
        ("CPU operator", "aten::add_", "External id   955", ""),
        ("CUDA runtime", "cudaLaunchKernel", "External id   955", "correlation   1983"),
        ("GPU kernel", "FP32 add", "External id   955", "correlation   1983"),
    ]
):
    y = 12 + j * 147
    box(5, y, 1790, 118, "#f3f6fa")
    label(25, y + 35, name, 42, blue, True)
    label(408, y + 37, detail, 38)
    label(894, y + 37, left, 38, teal, True)
    label(1340, y + 37, right, 38, orange, True)
    if j > 0:
        d.line((863, y - 58, 863, y + 65), fill=teal, width=7)
    if j == 2:
        d.line((1308, y - 58, 1308, y + 65), fill=orange, width=7)
im.save(out / "ids.png")

new(377)
for j, (name, detail) in enumerate(
    [
        ("FP32 add", "Updates one buffer"),
        ("L1/TEX", "Local cache"),
        ("L2", "Shared cache"),
        ("Device memory", "DRAM"),
    ]
):
    x = 5 + 466 * j
    box(x, 115, 387, 150, "#edf3f8")
    label(x + 194, 136, name, 40, blue, True, "ma")
    label(x + 194, 202, detail, 33, gray, False, "ma")
for x1, x2, y, c, t in [
    (1596, 1128, 82, teal, "8.39 MB read"),
    (662, 1128, 301, orange, "4.19 MB toward L2"),
    (1128, 1596, 301, orange, "0 B to DRAM"),
]:
    d.line((x1, y, x2, y), fill=c, width=8)
    sign = 1 if x2 > x1 else -1
    d.polygon([(x2, y), (x2 - sign * 30, y - 18), (x2 - sign * 30, y + 18)], fill=c)
    label((x1 + x2) // 2, 17 if y < 100 else 320, t, 36, c, True, "ma")
im.save(out / "traffic.png")
