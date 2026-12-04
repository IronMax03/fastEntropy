"""Shared setup for the benchmark scripts: signals, ApEn parameters and the results path."""

import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import mne
import neurokit2 as nk
import numpy as np

N = 1000  # samples per signal
M = 2  # embedding dimension
SAMPLING_RATE = 100  # Hz, so the simulated signals are N / SAMPLING_RATE seconds long
DURATION = N / SAMPLING_RATE
RESULTS = Path(__file__).parent / "results"

# Stored in every result file. pyperf fills cpu_model_name itself only on Linux.
METADATA = {"signal_length": N, "embedding_dimension": M}
if sys.platform == "darwin":
    METADATA["cpu_model_name"] = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True
    ).stdout.strip()
elif sys.platform == "win32":
    METADATA["cpu_model_name"] = platform.processor()

# Real EEG: PhysioNet EEG Motor Movement/Imagery, subject 1, run 1 (baseline, eyes open), channel Cz.
# Downloaded once (1.2 MB) to ~/mne_data, then read from disk.
_eeg_path = mne.datasets.eegbci.load_data(1, [1], update_path=False, verbose="error")[0]
_eeg_raw = mne.io.read_raw_edf(_eeg_path, preload=True, verbose="error")
mne.datasets.eegbci.standardize(_eeg_raw)

# Generated identically in every pyperf worker (fixed seeds).
SIGNALS = {
    "white_noise": np.random.default_rng(0).normal(size=N),
    "pink_noise": nk.signal_noise(duration=DURATION, sampling_rate=SAMPLING_RATE, beta=1, random_state=0),
    "ecg": nk.ecg_simulate(duration=DURATION, sampling_rate=SAMPLING_RATE, random_state=0),
    "eeg": _eeg_raw.get_data(picks=["Cz"])[0],
    "lorenz": nk.complexity_simulate(duration=DURATION, sampling_rate=SAMPLING_RATE, method="lorenz"),
}
SIGNALS = {name: np.ascontiguousarray(x[:N], dtype=np.float64) for name, x in SIGNALS.items()}


def add_default_output(prefix):
    """Unless -o/--output is given, make pyperf write to results/<prefix>_<timestamp>.json."""
    output_given = any(a in ("-o", "--output") or a.startswith("--output=") for a in sys.argv)
    if "--worker" not in sys.argv and not output_given:
        RESULTS.mkdir(exist_ok=True)
        sys.argv += ["--output", str(RESULTS / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.json")]
