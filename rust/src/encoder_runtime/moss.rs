use super::*;
use pyo3::{prelude::*, types::*};

pub(super) fn moss_run<'py>(
    m: &Bound<'py, PyAny>,
    v: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let conn = m.getattr("_validate_connection")?.call1((
        field(v, "server_url")?,
        field(v, "timeout_seconds")?,
        field(v, "remote_text_encoder")?,
        field(v, "vae_name")?,
    ))?;
    let normalized = v.copy()?;
    for (index, key) in [
        "server_url",
        "timeout_seconds",
        "remote_text_encoder",
        "vae_name",
    ]
    .iter()
    .enumerate()
    {
        normalized.set_item(*key, conn.get_item(index)?)?;
    }
    m.getattr("_validate_models")?.call1((
        field(&normalized, "remote_text_encoder")?,
        field(v, "device")?,
        field(&normalized, "vae_name")?,
    ))?;
    m.getattr("_validate_choice")?
        .call1(("positive_prompt", field(v, "positive_prompt")?))?;
    if !field(v, "negative_prompt")?.is_instance_of::<PyString>() {
        return Err(PyValueError::new_err(
            "Remote MOSS Image Edit negative_prompt must be a string",
        ));
    }
    let images = field(v, "images")?.cast_into::<PyDict>()?;
    let frames = m.getattr("_ordered_moss_frames")?.call((), Some(&images))?;
    let clip = m.getattr("ClipSelection")?.call1((
        field(&normalized, "remote_text_encoder")?,
        "moss_image",
        field(v, "device")?,
    ))?;
    let args = selected(
        &normalized,
        &[
            "vae_name",
            "positive_prompt",
            "negative_prompt",
            "server_url",
        ],
    )?;
    args.set_item("clip", clip)?;
    args.set_item("frames", frames)?;
    args.del_item("server_url")?;
    args.set_item("api", api(m, &normalized)?)?;
    args.set_item("request_id", uuid(m)?)?;
    args.set_item(
        "peer_memory_policy",
        m.getattr("DEFAULT_PEER_MEMORY_POLICY")?,
    )?;
    let result = call(m, "execute", &args)?;
    m.getattr("_decode")?.call(result.cast::<PyTuple>()?, None)
}

pub(super) fn moss_execute<'py>(
    m: &Bound<'py, PyAny>,
    v: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let api = field(v, "api")?;
    let info = api.call_method1("require_node", (m.getattr("MOSS_ENCODER")?,))?;
    m.getattr("_validate_moss_capability")?.call1((info,))?;
    let normalized = m.getattr("_validate_peer_loaders")?.call1((
        &api,
        field(v, "clip")?,
        field(v, "vae_name")?,
    ))?;
    release_preflight(m, &api, &field(v, "peer_memory_policy")?)?;
    let request = m
        .getattr("RequestInputs")?
        .call1((&api, field(v, "request_id")?))?;
    with_context(&request, |request| {
        let refs = PyList::empty(m.py());
        for (index, frame) in field(v, "frames")?.try_iter()?.enumerate() {
            refs.append(upload_image(m, request, index + 1, &frame?)?)?;
        }
        let args = selected(
            v,
            &[
                "positive_prompt",
                "negative_prompt",
                "request_id",
                "peer_memory_policy",
            ],
        )?;
        args.set_item("clip", normalized.get_item(0)?)?;
        args.set_item("vae_name", normalized.get_item(1)?)?;
        args.set_item("image_refs", refs)?;
        let workflow = call(m, "build_workflow", &args)?;
        artifacts(
            m,
            v,
            &workflow,
            vec![
                m.getattr("POSITIVE_ARTIFACT")?,
                m.getattr("NEGATIVE_ARTIFACT")?,
            ],
            |blobs| {
                Ok(PyTuple::new(
                    m.py(),
                    [blobs.get_item("positive")?, blobs.get_item("negative")?],
                )?
                .into_any())
            },
        )
    })
}
