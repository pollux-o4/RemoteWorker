use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyInt},
};

fn tensor(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .py()
        .import("torch")?
        .call_method1("is_tensor", (value,))?
        .is_truthy()
}
fn nested(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    value
        .getattr("is_nested")
        .map(|v| v.is_truthy())
        .unwrap_or(Ok(false))
}
#[pyfunction]
pub(super) fn vae_dumps(value: &Bound<'_, PyAny>, max_bytes: usize) -> PyResult<Py<PyBytes>> {
    Ok(crate::tensor_codec::dumps(value, Some(max_bytes))?.unbind())
}
#[pyfunction]
pub(super) fn vae_loads(data: &Bound<'_, PyBytes>, max_bytes: usize) -> PyResult<Py<PyAny>> {
    Ok(crate::tensor_codec::loads(data.as_any(), Some(max_bytes))?.unbind())
}
pub fn latent(value: &Bound<'_, PyAny>) -> PyResult<()> {
    let valid = if let Ok(dict) = value.cast::<PyDict>() {
        if let Some(samples) = dict.get_item("samples")? {
            tensor(&samples)? || nested(&samples)?
        } else {
            false
        }
    } else {
        false
    };
    if valid {
        Ok(())
    } else {
        Err(PyValueError::new_err(
            "Remote VAE requires a LATENT dictionary with tensor samples",
        ))
    }
}
#[pyfunction]
fn vae_validate_latent(value: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    latent(value)?;
    Ok(value.clone().unbind())
}
#[pyfunction]
pub(super) fn vae_validate_result(value: &Bound<'_, PyAny>, kind: &str) -> PyResult<Py<PyAny>> {
    let valid = if kind == "image" {
        tensor(value)?
            && value.getattr("ndim")?.extract::<usize>()? == 4
            && [3, 4].contains(&value.getattr("shape")?.get_item(-1)?.extract::<usize>()?)
    } else {
        if let Ok(dict) = value.cast::<PyDict>() {
            match (dict.get_item("waveform")?, dict.get_item("sample_rate")?) {
                (Some(wave), Some(rate)) => {
                    tensor(&wave)?
                        && wave.getattr("ndim")?.extract::<usize>()? == 3
                        && rate.is_instance_of::<PyInt>()
                        && !rate.is_instance_of::<PyBool>()
                        && rate.extract::<i64>()? > 0
                }
                _ => false,
            }
        } else {
            false
        }
    };
    if !valid {
        return Err(PyValueError::new_err(format!(
            "Remote VAE returned invalid {kind} data"
        )));
    }
    Ok(value.clone().unbind())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vae_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(vae_loads, m)?)?;
    m.add_function(wrap_pyfunction!(vae_validate_latent, m)?)?;
    m.add_function(wrap_pyfunction!(vae_validate_result, m)?)?;
    Ok(())
}
