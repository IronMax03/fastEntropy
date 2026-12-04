"""Plot a run_benchmark.py or run_implementations.py result: one panel per signal, mean time per variant.

    python test/performance/plot_results.py                 # latest results/*.json
    python test/performance/plot_results.py path/to/run.json

Benchmarks are named "<signal>/<variant>"; the first variant is the baseline the ratios refer to.

Saves the figure next to the JSON file, with the same name and a .png extension.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pyperf

BASELINE_COLOR = "#2a78d6"  # highlight: the baseline variant
OTHER_COLOR = "#a8a7a2"  # neutral: the variants compared against it
INK, INK_MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e0", "#fcfcfb"


def format_ratio(t, ours):
    ratio = max(t, ours) / min(t, ours)
    digits = 2 if ratio < 10 else 1
    return f"{ratio:,.{digits}f}× {'slower' if t >= ours else 'faster'}"


def format_time(seconds):
    for unit, scale in (("s", 1), ("ms", 1e-3), ("µs", 1e-6)):
        if seconds >= scale:
            return f"{seconds / scale:.3g} {unit}"
    return f"{seconds / 1e-9:.3g} ns"


if len(sys.argv) > 1:
    path = Path(sys.argv[1])
else:
    path = max((Path(__file__).parent / "results").glob("*.json"), key=lambda p: p.stat().st_mtime)

benchmarks = pyperf.BenchmarkSuite.load(str(path)).get_benchmarks()
means = {b.get_name(): b.mean() for b in benchmarks}
metadata = benchmarks[0].get_metadata()
signals = list(dict.fromkeys(name.split("/")[0] for name in means))
variants = list(dict.fromkeys(name.split("/")[1] for name in means))  # fixed order in every panel
baseline = variants[0]

fig, axes = plt.subplots(len(signals), 1, figsize=(9, 0.5 + 0.45 * len(variants) * len(signals) + 0.4 * len(signals)), sharex=True, squeeze=False)
axes = axes[:, 0]
fig.patch.set_facecolor(SURFACE)
label_gap = max(means.values()) * 0.01
for ax, signal in zip(axes, signals):
    times = [means[f"{signal}/{v}"] for v in variants]
    base = means[f"{signal}/{baseline}"]
    rows = range(len(variants))
    ax.barh(rows, times, height=0.6, color=[BASELINE_COLOR if v == baseline else OTHER_COLOR for v in variants])
    for row, (v, t) in enumerate(zip(variants, times)):
        ratio = "" if v == baseline else f"   {format_ratio(t, base)}"
        ax.text(t + label_gap, row, f"{format_time(t)}{ratio}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(rows), variants, color=INK)
    ax.invert_yaxis()
    ax.set_title(signal.replace("_", " "), loc="left", fontsize=11, color=INK)
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, length=0)

# Room on the right for the labels of the slowest bar.
axes[0].set_xlim(0, max(means.values()) * 1.45)
axes[-1].xaxis.set_major_formatter(FuncFormatter(lambda s, _: f"{s * 1e3:g}"))
axes[-1].set_xlabel("mean time per call (ms, lower is faster)", color=INK_MUTED)
title = f"ApEn speed, N = {metadata.get('signal_length', '?')}, m = {metadata.get('embedding_dimension', '?')}"
if len(variants) > 1:
    title += f" (ratios vs {baseline})"
title += f"\n{metadata.get('cpu_model_name', 'unknown CPU')}, {metadata.get('cpu_count', '?')} cores, {metadata.get('platform', '')}"
fig.suptitle(title, x=0.01, ha="left", color=INK)
fig.tight_layout()

out = path.with_suffix(".png")
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(f"saved {out}")
for name, mean in sorted(means.items()):
    print(f"{name:28s} {format_time(mean)}")
