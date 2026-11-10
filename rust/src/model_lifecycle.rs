use crate::{from_python, to_python};
use pyo3::{exceptions::*, prelude::*, types::*};
use serde_json::{Value, json};

pub(crate) const DEFAULT_PEER_MEMORY_POLICY: &str = "keep";
pub(crate) const PEER_MEMORY_POLICIES: [&str; 2] = ["release_after_result", "keep"];

pub(crate) fn cache_budgets(total_ram: f64, overrides: &[f64]) -> (f64, f64) {
    let active = overrides
        .first()
        .copied()
        .unwrap_or((total_ram * 0.10 / 1024.0).clamp(2.0, 10.0));
    // 전체 RAM을 여유로 요구하면 교대마다 로더가 폐기되므로 실제 압력 기준을 공유한다.
    (active, overrides.get(1).copied().unwrap_or(active))
}

#[pyfunction]
fn model_cache_budgets(total_ram: f64, overrides: Vec<f64>) -> PyResult<(f64, f64)> {
    if !total_ram.is_finite()
        || total_ram < 0.0
        || overrides.len() > 2
        || overrides
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(PyValueError::new_err("Invalid model cache RAM headroom"));
    }
    Ok(cache_budgets(total_ram, &overrides))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PeerMemoryPolicy {
    Keep,
    ReleaseAfterResult,
}

pub(crate) fn parse_policy(value: Option<&Value>, prefix: &str) -> PyResult<PeerMemoryPolicy> {
    let value = match value {
        None => DEFAULT_PEER_MEMORY_POLICY,
        Some(Value::String(value)) => value,
        Some(_) => {
            return Err(PyValueError::new_err(format!(
                "{prefix} peer_memory_policy must be one of: {}",
                PEER_MEMORY_POLICIES.join(", ")
            )));
        }
    };
    match value {
        "keep" => Ok(PeerMemoryPolicy::Keep),
        "release_after_result" => Ok(PeerMemoryPolicy::ReleaseAfterResult),
        _ => Err(PyValueError::new_err(format!(
            "{prefix} peer_memory_policy must be one of: {}",
            PEER_MEMORY_POLICIES.join(", ")
        ))),
    }
}

pub(crate) fn cleanup_node(
    anything: Value,
    clip: Option<Value>,
    vae: Option<Value>,
    audio_vae: Option<Value>,
) -> Value {
    let mut inputs = serde_json::Map::new();
    inputs.insert("anything".into(), anything);
    for (name, value) in [("clip", clip), ("vae", vae), ("audio_vae", audio_vae)] {
        if let Some(value) = value {
            inputs.insert(name.into(), value);
        }
    }
    json!({"class_type":"RemoteModelRelease","inputs":inputs})
}

pub(crate) fn apply_policy(
    graph: &mut Value,
    policy: PeerMemoryPolicy,
    after: &str,
    clip: Option<&str>,
    vae: Option<&str>,
    audio_vae: Option<&str>,
) {
    if policy == PeerMemoryPolicy::Keep {
        if let Some(nodes) = graph.as_object_mut() {
            nodes.remove("cleanup");
        }
        return;
    }
    graph["cleanup"] = cleanup_node(
        json!([after, 0]),
        clip.map(|name| json!([name, 0])),
        vae.map(|name| json!([name, 0])),
        audio_vae.map(|name| json!([name, 0])),
    );
}

pub(crate) fn apply_workflow_policy(graph: &mut Value, policy: PeerMemoryPolicy, after: &str) {
    let Some(nodes) = graph.as_object() else {
        return;
    };
    let mut clip = None;
    let mut vae = None;
    let mut audio_vae = None;
    for (name, node) in nodes {
        match node.get("class_type").and_then(Value::as_str) {
            Some("CLIPLoader") => clip = Some(name.clone()),
            Some("VAELoader") if name == "audio_vae" => audio_vae = Some(name.clone()),
            Some("VAELoader") if vae.is_none() => vae = Some(name.clone()),
            _ => {}
        }
    }
    apply_policy(
        graph,
        policy,
        after,
        clip.as_deref(),
        vae.as_deref(),
        audio_vae.as_deref(),
    );
}

fn port_type<'a>(inputs: &'a Value, group: &str, name: &str) -> Option<&'a str> {
    inputs
        .pointer(&format!("/{group}/{name}"))?
        .as_array()?
        .first()?
        .as_str()
}

fn validate_capability_value(info: &Value) -> Result<(), &'static str> {
    let inputs = info.get("input").ok_or("missing input declarations")?;
    if port_type(inputs, "required", "anything") != Some("*") {
        return Err("required anything input must have type *");
    }
    for (name, expected) in [("clip", "CLIP"), ("vae", "VAE"), ("audio_vae", "VAE")] {
        if port_type(inputs, "optional", name) != Some(expected) {
            return Err("optional clip, vae, and audio_vae inputs have invalid types");
        }
    }
    Ok(())
}

pub(crate) fn validate_release_capability(info: &Bound<'_, PyAny>) -> PyResult<()> {
    let value = from_python(info)?;
    validate_capability_value(&value).map_err(|reason| {
        PyRuntimeError::new_err(format!(
            "Peer does not support RemoteModelRelease: {reason}"
        ))
    })
}

pub(crate) fn release_preflight(
    api: &Bound<'_, PyAny>,
    policy: &Bound<'_, PyAny>,
    validate: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let value = from_python(policy)?;
    if parse_policy(Some(&value), "Remote Worker")? == PeerMemoryPolicy::ReleaseAfterResult {
        validate.call1((api.call_method1("require_node", ("RemoteModelRelease",))?,))?;
    }
    Ok(())
}

#[pyfunction]
#[pyo3(signature=(anything,clip=None,vae=None,audio_vae=None))]
fn build_release_cleanup_node(
    anything: &Bound<'_, PyAny>,
    clip: Option<&Bound<'_, PyAny>>,
    vae: Option<&Bound<'_, PyAny>>,
    audio_vae: Option<&Bound<'_, PyAny>>,
) -> PyResult<Py<PyAny>> {
    let convert = |value: Option<&Bound<'_, PyAny>>| -> PyResult<Option<Value>> {
        value.map(from_python).transpose()
    };
    to_python(
        anything.py(),
        &cleanup_node(
            from_python(anything)?,
            convert(clip)?,
            convert(vae)?,
            convert(audio_vae)?,
        ),
    )
}

#[pyfunction]
pub(crate) fn validate_cleanup_capability(info: &Bound<'_, PyAny>) -> PyResult<()> {
    validate_release_capability(info)
}

#[pyfunction]
fn release_capability_native(
    api: &Bound<'_, PyAny>,
    policy: &Bound<'_, PyAny>,
    validate: &Bound<'_, PyAny>,
) -> PyResult<()> {
    release_preflight(api, policy, validate)
}

#[pyfunction]
fn add_release_cleanup_native(
    workflow: &Bound<'_, PyDict>,
    policy: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let policy_value = from_python(policy)?;
    let policy = parse_policy(Some(&policy_value), "Remote MiniMax H3")?;
    let py = workflow.py();
    let mut graph = from_python(workflow)?;
    if policy == PeerMemoryPolicy::ReleaseAfterResult {
        let inputs = workflow
            .get_item("save_latent")?
            .and_then(|v| v.get_item("inputs").ok())
            .ok_or_else(|| {
                PyRuntimeError::new_err(
                    "Remote MiniMax H3 workflow is missing SaveRemoteLatent for cleanup ordering",
                )
            })?;
        inputs.set_item("dependency", ("save", 0).into_pyobject(py)?.to_list())?;
    }
    apply_workflow_policy(&mut graph, policy, "save_latent");
    if let Some(cleanup) = graph.get("cleanup") {
        workflow.set_item("cleanup", to_python(py, cleanup)?)?;
    } else {
        workflow.del_item("cleanup").ok();
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add("DEFAULT_PEER_MEMORY_POLICY", DEFAULT_PEER_MEMORY_POLICY)?;
    m.add_function(wrap_pyfunction!(model_cache_budgets, m)?)?;
    m.add(
        "PEER_MEMORY_POLICIES",
        PyTuple::new(py, PEER_MEMORY_POLICIES)?.unbind(),
    )?;
    m.add_function(wrap_pyfunction!(build_release_cleanup_node, m)?)?;
    m.add_function(wrap_pyfunction!(validate_cleanup_capability, m)?)?;
    m.add_function(wrap_pyfunction!(release_capability_native, m)?)?;
    m.add_function(wrap_pyfunction!(add_release_cleanup_native, m)?)?;
    Ok(())
}

#[cfg(test)]
mod tests;
