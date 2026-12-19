#[path = "workflows/conditioning.rs"]
mod conditioning;
#[path = "workflows/minimax.rs"]
mod minimax;
#[path = "workflows/moss.rs"]
mod moss;
#[path = "workflows/prompt.rs"]
mod prompt;
#[path = "workflows/qwen.rs"]
mod qwen;
use crate::protocol::RequestId;
use crate::{from_python, to_python};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};
use serde_json::{Value, json};
fn invalid(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}
fn runtime(message: impl Into<String>) -> PyErr {
    PyRuntimeError::new_err(message.into())
}
fn text<'a>(v: &'a Value, key: &str) -> Option<&'a str> {
    v.get(key).and_then(Value::as_str)
}
fn nonempty(v: &Value, key: &str) -> bool {
    text(v, key).is_some_and(|s| !s.trim().is_empty() && !s.contains('\0'))
}
fn array<'a>(v: &'a Value, key: &str) -> &'a [Value] {
    v.get(key)
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[])
}
fn link(name: &str, slot: u32) -> Value {
    json!([name, slot])
}
fn node(class: &str, inputs: Value) -> Value {
    json!({"class_type":class,"inputs":inputs})
}
fn has(v: &Value, path: &str, keys: &[&str]) -> bool {
    v.pointer(path).is_some_and(|value| {
        keys.iter().all(|key| {
            value.get(*key).is_some()
                || value
                    .as_array()
                    .is_some_and(|items| items.contains(&json!(key)))
        })
    })
}
struct ClipSelection {
    name: String,
    kind: String,
    device: String,
}
impl ClipSelection {
    fn parse(v: &Value) -> PyResult<Self> {
        let c = array(v, "clip");
        if c.len() != 3
            || c.iter()
                .any(|s| s.as_str().is_none_or(|s| s.trim().is_empty()))
        {
            return Err(invalid(
                "Remote Conditioning CLIP selection requires non-empty clip_name, clip_type, and device",
            ));
        }
        if c.iter().any(|s| s.as_str().unwrap().contains('\0')) {
            return Err(invalid(
                "Remote Conditioning CLIP selection contains a null byte",
            ));
        }
        Ok(Self {
            name: c[0].as_str().unwrap().into(),
            kind: c[1].as_str().unwrap().into(),
            device: c[2].as_str().unwrap().into(),
        })
    }
    fn node(self) -> Value {
        node(
            "CLIPLoader",
            json!({"clip_name": self.name, "type": self.kind, "device": self.device}),
        )
    }
}
fn scope<'a>(v: &'a Value, prefix: &str) -> PyResult<&'a str> {
    let request = text(v, "request_id").unwrap_or("");
    if RequestId::parse(request).is_none() {
        return Err(invalid(format!(
            "{prefix} request_id must be 1-64 URL-safe characters"
        )));
    }
    Ok(request)
}
#[pyfunction]
#[pyo3(signature=(kind,payload,template=None))]
fn workflow_build(
    kind: &str,
    payload: &Bound<'_, PyAny>,
    template: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let v = from_python(payload)?;
    let graph = match kind {
        "conditioning" => conditioning::build(&v, template.map(from_python).transpose()?)?,
        "qwen" => qwen::build(&v)?,
        "moss" => moss::build(&v)?,
        "minimax-reference" => minimax::build(&v, true)?,
        "minimax-i2v" => minimax::build(&v, false)?,
        "prompt" => prompt::build(&v)?,
        _ => return Err(invalid("Unknown remote workflow kind")),
    };
    to_python(payload.py(), &graph)
}
#[pyfunction]
fn workflow_validate(
    kind: &str,
    info: &Bound<'_, PyAny>,
    name: &str,
    image_count: usize,
) -> PyResult<()> {
    let v = from_python(info)?;
    match kind {
        "conditioning" => conditioning::validate(&v, name, image_count)?,
        "qwen" => qwen::validate(&v)?,
        "moss" => moss::validate(&v)?,
        "minimax-reference" => minimax::validate(&v)?,
        _ => return Err(invalid("Unknown remote capability kind")),
    }
    Ok(())
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(workflow_build, m)?)?;
    m.add_function(wrap_pyfunction!(workflow_validate, m)?)?;
    prompt::register(m)?;
    Ok(())
}
