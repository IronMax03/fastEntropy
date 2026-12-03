pub mod core;
use crate::core::utils::SP;
use crate::core::utils::chebyshev_distance;
use half::f16;
use numpy::{AllowTypeChange, Element, PyArrayLike1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn checked_distance<T: SP>(a: &[T], b: &[T]) -> PyResult<T> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err("x1 and x2 must have the same length"));
    }
    Ok(chebyshev_distance(a, b))
}

/// Computes in T when both inputs are already 1-D arrays of dtype T; None otherwise.
fn distance_as<T: SP + Element>(x1: &Bound<'_, PyAny>, x2: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    match (x1.extract::<PyReadonlyArray1<T>>(), x2.extract::<PyReadonlyArray1<T>>()) {
        (Ok(a), Ok(b)) => Ok(checked_distance(a.as_slice()?, b.as_slice()?)?.to_f64()),
        _ => Ok(None),
    }
}

#[pyfunction]
fn chebyshev(x1: &Bound<'_, PyAny>, x2: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Some(d) = distance_as::<f16>(x1, x2)? {
        return Ok(d);
    }
    if let Some(d) = distance_as::<f32>(x1, x2)? {
        return Ok(d);
    }
    // Everything else (f64, ints, lists, mixed dtypes) is computed in f64.
    // No copy for f64 C-contiguous arrays; other inputs are converted by NumPy.
    let a: PyArrayLike1<'_, f64, AllowTypeChange> = x1.extract()?;
    let b: PyArrayLike1<'_, f64, AllowTypeChange> = x2.extract()?;
    checked_distance(a.as_slice()?, b.as_slice()?)
}

#[pymodule]
fn fastentropy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(chebyshev, module)?)?;
    Ok(())
}
