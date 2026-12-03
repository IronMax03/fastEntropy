from scipy.spatial.distance import chebyshev as scipy_chebyshev
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.metrics import DistanceMetric

from fastentropy import chebyshev

SKLEARN_F64 = DistanceMetric.get_metric("chebyshev")
SKLEARN_F32 = DistanceMetric.get_metric("chebyshev", dtype=np.float32)


def sklearn_chebyshev(x1, x2):
    # Match our native f32 path; everything else (including f16) runs in f64 in scikit-learn
    both_f32 = np.asarray(x1).dtype == np.float32 and np.asarray(x2).dtype == np.float32
    metric = SKLEARN_F32 if both_f32 else SKLEARN_F64
    return metric.pairwise([x1], [x2])[0, 0]


def checked_chebyshev(x1, x2):
    """chebyshev(x1, x2), asserted equal to SciPy's and scikit-learn's results."""
    result = chebyshev(x1, x2)
    # SciPy and scikit-learn raise on empty input; ours returns 0.0
    if len(x1) > 0:
        assert result == scipy_chebyshev(x1, x2)
        assert result == sklearn_chebyshev(x1, x2)
    return result


CASES = yaml.safe_load((Path(__file__).parent.parent / "cases" / "chebyshev.yaml").read_text())["cases"]

# Every YAML case runs once per input kind.
INPUTS = {
    "list": lambda x: x,
    "np_default": np.array,
    "f16": lambda x: np.array(x, dtype=np.float16),
    "f32": lambda x: np.array(x, dtype=np.float32),
    "f64": lambda x: np.array(x, dtype=np.float64),
}


@pytest.mark.parametrize("kind", INPUTS)
@pytest.mark.parametrize("case", CASES, ids=lambda c: c["name"])
def test_yaml_cases(case, kind):
    x1, x2 = INPUTS[kind](case["x1"]), INPUTS[kind](case["x2"])
    if "error" in case:
        # No SciPy comparison: SciPy broadcasts mismatched lengths instead of raising
        with pytest.raises(ValueError, match=case["error"]):
            chebyshev(x1, x2)
        with pytest.raises(ValueError):
            sklearn_chebyshev(x1, x2)
    else:
        assert checked_chebyshev(x1, x2) == case["expected"]


def test_f64_precision():
    # Rust computes in f64, so the result matches plain Python floats exactly
    assert checked_chebyshev([3.3], [10.1]) == abs(10.1 - 3.3)


def test_numpy_arrays():
    assert checked_chebyshev(np.array([1.0, 5.0, 2.0]), np.array([4.0, 3.0, 2.5])) == 3.0


def test_other_dtypes_are_converted():
    assert checked_chebyshev(np.array([1, 5, 2], dtype=np.float32), np.array([4, 3, 2], dtype=np.int64)) == 3.0


def test_matches_numpy_reference():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=1000), rng.normal(size=1000)
    assert checked_chebyshev(a, b) == np.max(np.abs(a - b))


@pytest.mark.xfail(raises=TypeError, strict=True, reason="as_slice() rejects non-contiguous arrays")
def test_non_contiguous_array():
    assert chebyshev(np.arange(6.0)[::2], np.zeros(3)) == 4.0


def test_2d_input_raises_type_error():
    with pytest.raises(TypeError):
        chebyshev(np.zeros((2, 2)), np.zeros((2, 2)))


def test_non_numeric_raises_value_error():
    with pytest.raises(ValueError):
        chebyshev(["a"], [1.0])


def test_f32_computed_natively():
    a, b = np.array([0.1], dtype=np.float32), np.array([0.3], dtype=np.float32)
    # f32 subtraction differs from f64 subtraction of the same values
    assert checked_chebyshev(a, b) == float(b[0] - a[0])
    assert chebyshev(a, b) != float(b[0]) - float(a[0])
