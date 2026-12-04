pub mod core;
use crate::core::apen::{Algorithm, apen_algo};
use crate::core::utils::{SP, chebyshev_distance};
use half::f16;
use numpy::{AllowTypeChange, Element, PyArrayLike1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyString};

fn checked_distance<T: SP>(a: &[T], b: &[T]) -> PyResult<T> {
    if a.len() != b.len() {
        return Err(PyValueError::new_err("x1 and x2 must have the same length"));
    }
    Ok(chebyshev_distance(a, b))
}

/// Computes in T when both inputs are already 1-D arrays of dtype T; None otherwise.
fn distance_as<T: SP + Element>(
    x1: &Bound<'_, PyAny>,
    x2: &Bound<'_, PyAny>,
) -> PyResult<Option<f64>> {
    match (
        x1.extract::<PyReadonlyArray1<T>>(),
        x2.extract::<PyReadonlyArray1<T>>(),
    ) {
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

// Computes in T when x is already a 1-D array of dtype T; None otherwise.
fn apen_as<T: SP + Element>(
    x: &Bound<'_, PyAny>,
    m: &Bound<'_, PyInt>,
    r: &Bound<'_, PyFloat>,
    algorithm: &Bound<'_, PyString>,
) -> PyResult<Option<f64>> {
    let algo: Algorithm = match algorithm.to_str()? {
        "naive" | "pincus" => Algorithm::Pincus,
        "exact" => Algorithm::Exact,
        other => {
            return Err(PyValueError::new_err(format!(
                "Unknown algorithm '{}'. Expected 'naive' or 'exact'.",
                other
            )));
        }
    };

    let Ok(_x) = x.extract::<PyReadonlyArray1<T>>() else {
        return Ok(None);
    };
    let _m: usize = m.extract()?;
    let _r = T::from(r.value())
        .ok_or_else(|| PyValueError::new_err("r does not fit the array dtype"))?;
    let result = apen_algo(_x.as_slice()?, _m, _r, algo)
        .map_err(|e| PyValueError::new_err(format!("{e:?}")))?;

    Ok(result.to_f64())
}

#[pyfunction]
fn apen(
    x: &Bound<'_, PyAny>,
    m: &Bound<'_, PyInt>,
    r: &Bound<'_, PyFloat>,
    algorithm: &Bound<'_, PyString>,
) -> PyResult<f64> {
    if let Some(result) = apen_as::<f16>(x, m, r, algorithm)? {
        return Ok(result);
    }
    if let Some(result) = apen_as::<f32>(x, m, r, algorithm)? {
        return Ok(result);
    }
    // Everything else (f64, ints, lists) is converted to an f64 array first.
    let _x: PyArrayLike1<'_, f64, AllowTypeChange> = x.extract()?;
    Ok(apen_as::<f64>(_x.as_any(), m, r, algorithm)?.expect("converted to f64 above"))
}

#[pymodule]
fn fastentropy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(chebyshev, module)?)?;
    module.add_function(wrap_pyfunction!(apen, module)?)?;
    Ok(())
}
