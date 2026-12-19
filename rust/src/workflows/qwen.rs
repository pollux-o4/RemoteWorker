use super::*;
use crate::model_lifecycle;

pub(super) fn build(v: &Value) -> PyResult<Value> {
    let memory =
        model_lifecycle::parse_policy(v.get("peer_memory_policy"), "Remote Qwen Image 2.1")?;
    let images = array(v, "image_refs");
    if images.len() > 16 {
        return Err(invalid("Remote Qwen Image 2.1 accepts at most 16 images"));
    }
    if v.get("resolution")
        .and_then(Value::as_u64)
        .is_none_or(|n| n > 4096)
    {
        return Err(invalid(
            "Remote Qwen Image 2.1 resolution must be 0 to 4096",
        ));
    }
    for name in ["prompt", "negative_prompt", "vae_name", "request_id"] {
        if name == "negative_prompt" && v[name] == "" {
            continue;
        }
        if !nonempty(v, name) {
            return Err(invalid(format!(
                "Remote Qwen Image 2.1 {name} must be a non-empty string"
            )));
        }
    }
    let request = scope(v, "Remote Qwen Image 2.1")?;
    let mut graph = json!({"clip":ClipSelection::parse(v)?.node(),"vae":node("VAELoader",json!({"vae_name":v["vae_name"]})),"encode":node("RemoteQwenImage21Encode",json!({"clip":link("clip",0),"vae":link("vae",0),"prompt":v["prompt"],"negative_prompt":v["negative_prompt"],"resolution":v["resolution"],"negative_vision":v["negative_vision"].as_bool().unwrap_or(false)}))});
    for (name, field, slot, prior, suffix) in [
        ("save_positive", "conditioning", 0, None, "positive"),
        (
            "save_negative",
            "conditioning",
            1,
            Some("save_positive"),
            "negative",
        ),
        ("save_latent", "samples", 2, Some("save_negative"), "latent"),
    ] {
        let mut inputs = json!({field:link("encode",slot),"filename_prefix":format!("remote-conditioning/{request}/{suffix}")});
        if let Some(prior) = prior {
            inputs["dependency"] = link(prior, 0);
        }
        graph[name] = node(
            if field == "samples" {
                "SaveRemoteLatent"
            } else {
                "SaveRemoteConditioning"
            },
            inputs,
        );
    }
    for (i, r) in images.iter().enumerate() {
        let name = format!("image_{}_loader", i + 1);
        graph[&name] = node("LoadImage", json!({"image":r}));
        graph["encode"]["inputs"][format!("image_{}", i + 1)] = link(&name, 0);
    }
    model_lifecycle::apply_workflow_policy(&mut graph, memory, "save_latent");
    Ok(graph)
}

pub(super) fn validate(v: &Value) -> PyResult<()> {
    if v.pointer("/input/required").is_none() || v.get("output").is_none() {
        return Err(runtime(
            "Remote Qwen Image 2.1 peer capability is malformed",
        ));
    }
    if !has(
        v,
        "/input/required",
        &["clip", "prompt", "negative_prompt", "resolution"],
    ) || !has(v, "/input/optional", &["vae", "negative_vision", "image_1"])
        || !has(v, "/output", &["CONDITIONING", "LATENT"])
    {
        return Err(runtime(
            "Remote Qwen Image 2.1 peer is incompatible; update custom-nodes on the peer",
        ));
    }
    Ok(())
}
