"""Benchmark ApEn: fastentropy vs AntroPy, NeuroKit2 and EntropyHub.

Build the extension in release mode first, or fastentropy is measured unoptimised:
    maturin develop --release

Run (results land in test/performance/results/apen_libraries_<timestamp>.json):
    python test/performance/run_benchmark.py
Plot the latest results:
    python test/performance/plot_results.py
"""

import antropy
import EntropyHub as EH
import fastentropy
import neurokit2 as nk
import numpy as np
import pyperf

from common import METADATA, M, SIGNALS, add_default_output

# Every library gets the same m and r (0.2 * std, AntroPy's default). The first one is the plot's baseline.
LIBRARIES = {
    "fastentropy": lambda x, r: fastentropy.apen(x, M, r, "exact"),
    "AntroPy": lambda x, r: antropy.app_entropy(x, order=M, tolerance=r),
    "NeuroKit2": lambda x, r: nk.entropy_approximate(x, dimension=M, tolerance=r),
    "EntropyHub": lambda x, r: EH.ApEn(x, m=M, r=r),
}

if __name__ == "__main__":
    add_default_output("apen_libraries")
    runner = pyperf.Runner(metadata=METADATA)
    for signal_name, x in SIGNALS.items():
        r = 0.2 * float(np.std(x))
        for library, func in LIBRARIES.items():
            runner.bench_func(f"{signal_name}/{library}", func, x, r)
