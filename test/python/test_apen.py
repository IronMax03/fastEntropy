from pathlib import Path

import EntropyHub as EH
import neurokit2 as nk
import numpy as np
import pytest
import yaml

from fastentropy import apen

CASES = yaml.safe_load((Path(__file__).parent.parent / "cases" / "naive.yaml").read_text())["cases"]

# Every YAML case runs once per input kind and algorithm.
INPUTS = {
    "list": lambda x: x,
    "np_default": np.array,
    "f16": lambda x: np.array(x, dtype=np.float16),
    "f32": lambda x: np.array(x, dtype=np.float32),
    "f64": lambda x: np.array(x, dtype=np.float64),
}
ALGORITHMS = ["naive", "exact"]

# References run in f64; f16/f32 results differ by the rounding of ln and the sums.
TOLERANCE = {"list": 1e-12, "np_default": 1e-12, "f64": 1e-12, "f32": 1e-5, "f16": 1e-2}


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_yaml_cases(case, kind, algorithm):
    x, m, r = INPUTS[kind](case["x"]), case["m"], case["r"]
    if "error" in case:
        with pytest.raises(ValueError, match=case["error"]):
            apen(x, m, r, algorithm)
        return

    result = apen(x, m, r, algorithm)
    x64 = np.asarray(x, dtype=np.float64)

    # NeuroKit2 returns |ApEn|
    neurokit_ref, _ = nk.entropy_approximate(x64, dimension=m, tolerance=r)
    assert abs(result) == pytest.approx(neurokit_ref, abs=TOLERANCE[kind])

    # EntropyHub asserts N > 10; Ap[k] is the ApEn for embedding dimension k
    if len(x64) > 10:
        entropyhub_ref = EH.ApEn(x64, m=m, r=float(r))[0][m]
        assert result == pytest.approx(entropyhub_ref, abs=TOLERANCE[kind])


@pytest.mark.parametrize("algorithm", ALGORITHMS)
@pytest.mark.parametrize("m", [1, 2, 3])
def test_random_data(m, algorithm):
    x = np.random.default_rng(m).normal(size=300)
    r = 0.2 * float(np.std(x))
    result = apen(x, m, r, algorithm)

    neurokit_ref, _ = nk.entropy_approximate(x, dimension=m, tolerance=r)
    assert abs(result) == pytest.approx(neurokit_ref, abs=1e-12)

    entropyhub_ref = EH.ApEn(x, m=m, r=r)[0][m]
    assert result == pytest.approx(entropyhub_ref, abs=1e-12)


def test_unknown_algorithm_raises():
    with pytest.raises(ValueError, match="Unknown algorithm 'foo'"):
        apen([1.0, 2.0, 3.0], 1, 0.5, "foo")


def test_nan_r_raises():
    with pytest.raises(ValueError, match="InvalidR"):
        apen([1.0, 2.0, 3.0], 1, float("nan"), "naive")
