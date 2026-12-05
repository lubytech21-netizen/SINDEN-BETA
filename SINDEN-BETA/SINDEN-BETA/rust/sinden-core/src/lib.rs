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
    info.set_item("version", "0.1.0")?;
    info.set_item("language", "Rust")?;
    info.set_item("bridge", "PyO3")?;

    Ok(info.unbind())
}

#[pyfunction]
fn estimate_message_cost(message: &Bound<'_, PyDict>) -> PyResult<usize> {
    let mut total = 4usize;

    for (_, value) in message.iter() {
        let text = value.str()?.to_string();
        total = total.saturating_add((text.chars().count() + 2) / 3);
    }

    Ok(total)
}

#[pyfunction]
fn select_context(
    py: Python<'_>,
    messages: &Bound<'_, PyList>,
    context_limit: usize,
    reserved_tokens: usize,
) -> PyResult<Py<PyList>> {
    if context_limit == 0 || reserved_tokens >= context_limit {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Invalid context budget",
        ));
    }

    let budget = context_limit - reserved_tokens;
    let mut system_messages = Vec::new();
    let mut other_messages = Vec::new();

    for item in messages.iter() {
        let message = item.cast::<PyDict>()?;
        let role = message
            .get_item("role")?
            .map(|value| value.extract::<String>())
            .transpose()?
            .unwrap_or_default();

        if role == "system" {
            system_messages.push(message.clone());
        } else {
            other_messages.push(message.clone());
        }
    }

    let mut used = 0usize;

    for message in &system_messages {
        let cost = estimate_message_cost(message)?;
        used = used.saturating_add(cost);
    }

    if used > budget {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "System messages exceed context budget",
        ));
    }

    let mut selected = Vec::new();

    for message in other_messages.iter().rev() {
        let cost = estimate_message_cost(message)?;

        if used.saturating_add(cost) > budget {
            break;
        }

        used = used.saturating_add(cost);
        selected.push(message.clone());
    }

    selected.reverse();

    let result = PyList::empty(py);

    for message in system_messages.iter().chain(selected.iter()) {
        result.append(message)?;
    }

    Ok(result.unbind())
}

#[pymodule]
fn sinden_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(health_check, m)?)?;
    m.add_function(wrap_pyfunction!(engine_info, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_message_cost, m)?)?;
    m.add_function(wrap_pyfunction!(select_context, m)?)?;

    Ok(())
}