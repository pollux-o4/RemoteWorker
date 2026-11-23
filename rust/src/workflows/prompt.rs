use super::*;

fn batch(graph: &mut Value, prefix: &str, refs: &[Value], empty: &str) -> PyResult<Value> {
    if refs.is_empty() {
        return Err(invalid(empty));
    }
    let mut previous = Value::Null;
    for (i, r) in refs.iter().enumerate() {
        let name = format!("{prefix}_{i}");
        graph[&name] = node("LoadImage", json!({"image":r}));
        let current = link(&name, 0);
        if i == 0 {
            previous = current;
        } else {
            let name = format!("{prefix}_batch_{i}");
            graph[&name] = node("ImageBatch", json!({"image1":previous,"image2":current}));
            previous = link(&name, 0);
        }
    }
    Ok(previous)
}
pub(super) fn build(v: &Value) -> PyResult<Value> {
    let request = scope(v, "Remote Prompt Enhancer")?;
    let p = &v["profile"];
    if !p.is_object() {
        return Err(invalid("Remote Prompt Enhancer profile is invalid"));
    }
    let images = array(v, "image_refs");
    let videos = array(v, "video_refs");
    let media = array(p, "accepted_media");
    let id = text(p, "id").unwrap_or("");
    if !images.is_empty() && !media.contains(&json!("image")) {
        return Err(invalid(format!(
            "Remote Prompt Enhancer profile {id} does not accept images"
        )));
    }
    if !videos.is_empty() && !media.contains(&json!("video")) {
        return Err(invalid(format!(
            "Remote Prompt Enhancer profile {id} does not accept video"
        )));
    }
    let mut graph = json!({"clip":node("CLIPLoader",json!({"clip_name":p["clip_name"],"type":p["clip_type"],"device":p["device"]})),"generate":node("RemotePromptGenerate",json!({"clip":link("clip",0),"prompt":v["prompt"],"system_prompt":p["system_prompt"],"media_strategy":if p["clip_type"]=="minimax"{"minimax-ref2va"}else{"qwen-image"},"max_length":p["max_length"]})),"save":node("SaveRemoteText",json!({"text":link("generate",0),"filename_prefix":format!("remote-conditioning/{request}/prompt")}))});
    if !images.is_empty() {
        graph["generate"]["inputs"]["image"] = batch(
            &mut graph,
            "image",
            images,
            "Remote Prompt Enhancer image batch cannot be empty",
        )?;
    }
    for (i, frames) in videos.iter().enumerate() {
        let refs = frames.as_array().map(Vec::as_slice).unwrap_or(&[]);
        graph["generate"]["inputs"][format!("video_{i}")] = batch(
            &mut graph,
            &format!("video_{i}"),
            refs,
            "Remote Prompt Enhancer image batch cannot be empty",
        )?;
    }
    Ok(graph)
}
#[pyfunction]
fn generated_prompt(
    prompt: &Bound<'_, PyAny>,
    system_prompt: &Bound<'_, PyAny>,
) -> PyResult<String> {
    let prompt = prompt
        .extract::<String>()
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid("Remote Prompt Enhancer prompt must be a non-empty string"))?;
    if prompt.contains('\0') || prompt.len() > 128 * 1024 {
        return Err(invalid(
            "Remote Prompt Enhancer prompt is invalid or too large",
        ));
    }
    let system = system_prompt
        .extract::<String>()
        .ok()
        .filter(|s| !s.trim().is_empty() && !s.contains('\0'))
        .ok_or_else(|| invalid("Remote Prompt Enhancer system_prompt is invalid"))?;
    Ok(format!(
        "{}\n\nUser request:\n{}",
        system.trim(),
        prompt.trim()
    ))
}
#[pyfunction]
fn decode_generated_prompt_native(data: &Bound<'_, PyAny>) -> PyResult<String> {
    if !data.is_instance_of::<pyo3::types::PyBytes>() {
        return Err(runtime(
            "Remote Prompt Enhancer returned an invalid prompt artifact",
        ));
    }
    let bytes: Vec<u8> = data.extract()?;
    if bytes.is_empty() || bytes.len() > 128 * 1024 {
        return Err(runtime(
            "Remote Prompt Enhancer returned an invalid prompt artifact",
        ));
    }
    let result = std::str::from_utf8(&bytes)
        .map_err(|_| runtime("Remote Prompt Enhancer returned a non-UTF-8 prompt artifact"))?
        .trim();
    if result.is_empty() || result.contains('\0') {
        return Err(runtime("Remote Prompt Enhancer returned an empty prompt"));
    }
    Ok(result.to_owned())
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(generated_prompt, m)?)?;
    m.add_function(wrap_pyfunction!(decode_generated_prompt_native, m)?)?;
    Ok(())
}
