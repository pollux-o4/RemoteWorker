use super::*;
use crate::model_lifecycle;

const MAX_IMAGES: usize = 4;
const EDIT_FORMAT: &str = "Moss-Image-Edit";
const IMAGE_STRENGTH: f64 = 1.0;

pub(super) fn build(v: &Value) -> PyResult<Value> {
    let memory =
        model_lifecycle::parse_policy(v.get("peer_memory_policy"), "Remote MOSS Image Edit")?;
    let images = array(v, "image_refs");
    if images.is_empty() || images.len() > MAX_IMAGES {
        return Err(invalid(format!(
            "Remote MOSS Image Edit requires one source and at most {} references",
            MAX_IMAGES - 1
        )));
    }
    if images
        .iter()
        .any(|image| image.as_str().is_none_or(|path| !path.ends_with(" [temp]")))
    {
        return Err(invalid(
            "Remote MOSS Image Edit images must use validated temporary uploads",
        ));
    }
    for name in [
        "positive_prompt",
        "negative_prompt",
        "vae_name",
        "request_id",
    ] {
        if name == "negative_prompt" && v[name] == "" {
            continue;
        }
        if !nonempty(v, name) {
            return Err(invalid(format!(
                "Remote MOSS Image Edit {name} must be a non-empty string"
            )));
        }
    }
    let request = scope(v, "Remote MOSS Image Edit")?;
    let mut graph = json!({
        "clip": ClipSelection::parse(v)?.node(),
        "vae": node("VAELoader", json!({"vae_name": v["vae_name"]}))
    });
    let mut image_inputs = serde_json::Map::new();
    for (index, reference) in images.iter().enumerate() {
        let name = format!("image_{index}_loader");
        graph[&name] = node("LoadImage", json!({"image": reference}));
        image_inputs.insert(format!("images.image_{index}"), link(&name, 0));
    }
    for (name, prompt, save) in [
        ("positive", "positive_prompt", "save_positive"),
        ("negative", "negative_prompt", "save_negative"),
    ] {
        let mut inputs = image_inputs.clone();
        inputs.insert("clip".into(), link("clip", 0));
        inputs.insert("vae".into(), link("vae", 0));
        inputs.insert("prompt".into(), v[prompt].clone());
        inputs.insert("edit_format".into(), EDIT_FORMAT.into());
        inputs.insert("image_strength".into(), IMAGE_STRENGTH.into());
        graph[name] = node("TextEncodeMOSSImageEdit", Value::Object(inputs));
        let mut save_inputs = json!({
            "conditioning": link(name, 0),
            "filename_prefix": format!("remote-conditioning/{request}/{name}")
        });
        if name == "negative" {
            save_inputs["dependency"] = link("save_positive", 0);
        }
        graph[save] = node("SaveRemoteConditioning", save_inputs);
    }
    model_lifecycle::apply_workflow_policy(&mut graph, memory, "save_negative");
    Ok(graph)
}

pub(super) fn validate(v: &Value) -> PyResult<()> {
    if v.pointer("/input/required").is_none() || v.get("output").is_none() {
        return Err(runtime(
            "Remote MOSS Image Edit peer capability is malformed",
        ));
    }
    if !has(
        v,
        "/input/required",
        &["clip", "prompt", "edit_format", "images", "image_strength"],
    ) || !has(v, "/input/optional", &["vae"])
        || !has(v, "/output", &["CONDITIONING"])
    {
        return Err(runtime(
            "Remote MOSS Image Edit peer is incompatible with TextEncodeMOSSImageEdit",
        ));
    }
    let images = v
        .pointer("/input/required/images")
        .and_then(Value::as_array)
        .and_then(|field| field.first())
        .and_then(Value::as_str);
    let prefix = v
        .pointer("/input/required/images/1/template/prefix")
        .and_then(Value::as_str);
    let minimum = v
        .pointer("/input/required/images/1/template/min")
        .and_then(Value::as_u64);
    let template = v
        .pointer("/input/required/images/1/template/input/required/image")
        .and_then(Value::as_array)
        .and_then(|field| field.first())
        .and_then(Value::as_str);
    let max = v
        .pointer("/input/required/images/1/template/max")
        .and_then(Value::as_u64);
    let format_options = v
        .pointer("/input/required/edit_format/1/options")
        .and_then(Value::as_array);
    let image_strength = v
        .pointer("/input/required/image_strength/1/default")
        .and_then(Value::as_f64);
    if images != Some("COMFY_AUTOGROW_V3")
        || prefix != Some("image_")
        || minimum != Some(1)
        || template != Some("IMAGE")
        || max.is_none_or(|n| n < MAX_IMAGES as u64)
        || !format_options.is_some_and(|values| values.iter().any(|value| value == EDIT_FORMAT))
        || image_strength != Some(IMAGE_STRENGTH)
    {
        return Err(runtime(format!(
            "Remote MOSS Image Edit peer must expose at least {MAX_IMAGES} autogrow IMAGE inputs"
        )));
    }
    Ok(())
}
