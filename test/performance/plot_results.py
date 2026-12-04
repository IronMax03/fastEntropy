"""Plot a run_benchmark.py result: one panel per signal, mean time per library.

    python test/performance/plot_results.py                 # latest results/apen_*.json
    python test/performance/plot_results.py path/to/run.json

Saves the figure next to the JSON file, with the same name and a .png extension.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pyperf

from run_benchmark import LIBRARIES, SIGNALS

OURS = "fastentropy"
OURS_COLOR = "#2a78d6"  # highlight: the library under test
OTHER_COLOR = "#a8a7a2"  # neutral: the libraries it is compared against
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
    path = max((Path(__file__).parent / "results").glob("apen_*.json"))

means = {b.get_name(): b.mean() for b in pyperf.BenchmarkSuite.load(str(path)).get_benchmarks()}
libraries = list(LIBRARIES)  # fixed order in every panel

fig, axes = plt.subplots(len(SIGNALS), 1, figsize=(9, 2.1 * len(SIGNALS)), sharex=True)
fig.patch.set_facecolor(SURFACE)
label_gap = max(means.values()) * 0.01
for ax, signal in zip(axes, SIGNALS):
    times = [means[f"{signal}/{lib}"] for lib in libraries]
    ours = means[f"{signal}/{OURS}"]
    rows = range(len(libraries))
    ax.barh(rows, times, height=0.6, color=[OURS_COLOR if lib == OURS else OTHER_COLOR for lib in libraries])
    for row, (lib, t) in enumerate(zip(libraries, times)):
        ratio = "" if lib == OURS else f"   {format_ratio(t, ours)}"
        ax.text(t + label_gap, row, f"{format_time(t)}{ratio}", va="center", fontsize=9, color=INK)
    ax.set_yticks(list(rows), libraries, color=INK)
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
fig.suptitle(f"ApEn speed, N = {len(next(iter(SIGNALS.values())))}, m = 2", x=0.01, ha="left", color=INK)
fig.tight_layout()

out = path.with_suffix(".png")
fig.savefig(out, dpi=150, facecolor=SURFACE)
print(f"saved {out}")
for name, mean in sorted(means.items()):
    print(f"{name:28s} {format_time(mean)}")
