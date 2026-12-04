"""Benchmark fastentropy's own ApEn implementations against each other.

Build the extension in release mode first:
    maturin develop --release

Run (results land in test/performance/results/apen_implementations_<timestamp>.json):
    python test/performance/run_implementations.py
Plot the latest results:
    python test/performance/plot_results.py
"""

import fastentropy
import numpy as np
import pyperf

from common import METADATA, M, SIGNALS, add_default_output

# `algorithm` names accepted by fastentropy.apen(). The first one is the plot's baseline.
# To benchmark a new implementation, add its name here once apen() accepts it.
IMPLEMENTATIONS = ["naive"]

if __name__ == "__main__":
    add_default_output("apen_implementations")
    runner = pyperf.Runner(metadata=METADATA)
    for signal_name, x in SIGNALS.items():
        r = 0.2 * float(np.std(x))
        for algorithm in IMPLEMENTATIONS:
            runner.bench_func(f"{signal_name}/{algorithm}", fastentropy.apen, x, M, r, algorithm)
