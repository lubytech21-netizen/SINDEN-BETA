use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

#[pyfunction]
fn health_check() -> &'static str {
    "SINDEN Rust Core Engine: operational"
}

#[pyfunction]
fn engine_info(py: Python<'_>) -> PyResult<Py<PyDict>> {
    let info = PyDict::new(py);

    info.set_item("engine", "SINDEN Rust Core")?;
    info.set_item("version", "0.2.0")?;
    info.set_item("language", "Rust")?;
    info.set_item("bridge", "PyO3")?;
    info.set_item("context_strategy", "lossless")?;

    Ok(info.unbind())
}

#[pyfunction]
fn prepare_context(
    py: Python<'_>,
    messages: &Bound<'_, PyList>,
) -> PyResult<Py<PyList>> {
    let result = PyList::empty(py);

    for item in messages.iter() {
        item.cast::<PyDict>()?;
        result.append(item)?;
    }

    Ok(result.unbind())
}

#[pymodule]
fn sinden_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(health_check, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    m.add_function(wrap_pyfunction!(prepare_context, m)?)?;

    Ok(())
}
