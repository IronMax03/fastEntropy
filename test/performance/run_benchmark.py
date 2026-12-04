"""Benchmark ApEn: fastentropy vs AntroPy, NeuroKit2 and EntropyHub.

Build the extension in release mode first, or fastentropy is measured unoptimised:
    maturin develop --release

Run (results land in test/performance/results/apen_<timestamp>.json):
    python test/performance/run_benchmark.py
Plot the latest results:
    python test/performance/plot_results.py
"""

import sys
from datetime import datetime
from pathlib import Path

import antropy
import EntropyHub as EH
import fastentropy
import neurokit2 as nk
import numpy as np
import pyperf

N = 1000  # samples per signal
M = 2  # embedding dimension
SAMPLING_RATE = 100  # Hz, so the simulated signals are N / SAMPLING_RATE seconds long
DURATION = N / SAMPLING_RATE

# Generated identically in every pyperf worker (fixed seeds).
SIGNALS = {
    "white_noise": np.random.default_rng(0).normal(size=N),
    "pink_noise": nk.signal_noise(duration=DURATION, sampling_rate=SAMPLING_RATE, beta=1, random_state=0),
    "ecg": nk.ecg_simulate(duration=DURATION, sampling_rate=SAMPLING_RATE, random_state=0),
    "lorenz": nk.complexity_simulate(duration=DURATION, sampling_rate=SAMPLING_RATE, method="lorenz"),
}
SIGNALS = {name: np.ascontiguousarray(x[:N], dtype=np.float64) for name, x in SIGNALS.items()}

# Every library gets the same m and r (0.2 * std, AntroPy's default).
LIBRARIES = {
    "fastentropy": lambda x, r: fastentropy.apen(x, M, r, "exact"),
    "AntroPy": lambda x, r: antropy.app_entropy(x, order=M, tolerance=r),
    "NeuroKit2": lambda x, r: nk.entropy_approximate(x, dimension=M, tolerance=r),
    "EntropyHub": lambda x, r: EH.ApEn(x, m=M, r=r),
}

if __name__ == "__main__":
    output_given = any(a in ("-o", "--output") or a.startswith("--output=") for a in sys.argv)
    if "--worker" not in sys.argv and not output_given:
        results = Path(__file__).parent / "results"
        results.mkdir(exist_ok=True)
        sys.argv += ["--output", str(results / f"apen_{datetime.now():%Y%m%d_%H%M%S}.json")]

    runner = pyperf.Runner(metadata={"signal_length": N, "embedding_dimension": M})
    for signal_name, x in SIGNALS.items():
        r = 0.2 * float(np.std(x))
        for library, func in LIBRARIES.items():
            runner.bench_func(f"{signal_name}/{library}", func, x, r)
