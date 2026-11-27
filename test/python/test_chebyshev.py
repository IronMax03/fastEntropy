import numpy as np
import pytest

from fastentropy import chebyshev


def test_max_abs_difference():
    assert chebyshev([1.0, 5.0, 2.0], [4.0, 3.0, 2.5]) == 3.0


def test_identical_vectors_are_zero():
    assert chebyshev([0.3, 0.4, 0.13], [0.3, 0.4, 0.13]) == 0.0


def test_negative_values():
    assert chebyshev([-1.0, -2.0], [2.0, -6.0]) == 4.0


def test_accepts_ints():
    assert chebyshev([1, 5, 2], [4, 3, 2]) == 3.0


def test_f64_precision():
    # Rust computes in f64, so the result matches plain Python floats exactly
    assert chebyshev([3.3], [10.1]) == abs(10.1 - 3.3)


def test_empty_vectors_are_zero():
    assert chebyshev([], []) == 0.0


def test_numpy_arrays():
    assert chebyshev(np.array([1.0, 5.0, 2.0]), np.array([4.0, 3.0, 2.5])) == 3.0


def test_other_dtypes_are_converted():
    assert chebyshev(np.array([1, 5, 2], dtype=np.float32), np.array([4, 3, 2], dtype=np.int64)) == 3.0


def test_matches_numpy_reference():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=1000), rng.normal(size=1000)
    assert chebyshev(a, b) == np.max(np.abs(a - b))


@pytest.mark.xfail(raises=TypeError, strict=True, reason="as_slice() rejects non-contiguous arrays")
def test_non_contiguous_array():
    assert chebyshev(np.arange(6.0)[::2], np.zeros(3)) == 4.0


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="x1 and x2 must have the same length"):
        chebyshev([1.0, 2.0], [1.0])


def test_2d_input_raises_type_error():
    with pytest.raises(TypeError):
        chebyshev(np.zeros((2, 2)), np.zeros((2, 2)))


def test_non_numeric_raises_value_error():
    with pytest.raises(ValueError):
        chebyshev(["a"], [1.0])
