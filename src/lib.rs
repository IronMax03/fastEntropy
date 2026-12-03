pub mod core;
use crate::core::utils::chebyshev_distance;
use numpy::{AllowTypeChange, PyArrayLike1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[pyfunction]
fn chebyshev(
    x1: PyArrayLike1<'_, f64, AllowTypeChange>,
    x2: PyArrayLike1<'_, f64, AllowTypeChange>,
) -> PyResult<f64> {
    let a = x1.as_slice()?; // &[f64] pointing at NumPy's memory, no copy
    let b = x2.as_slice()?;
    if a.len() != b.len() {
        return Err(PyValueError::new_err("x1 and x2 must have the same length"));
    }
    Ok(chebyshev_distance(a, b))
}

#[pymodule]
fn fastentropy(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(chebyshev, module)?)?;
    Ok(())
}
