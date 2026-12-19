use super::*;
use crate::model_lifecycle;

#[derive(Clone, Copy, PartialEq)]
enum ConditioningStrategy {
    Text,
    Grounded,
}
impl ConditioningStrategy {
    fn parse(name: &str) -> PyResult<Self> {
        match name {
            "text" => Ok(Self::Text),
            "krea2-grounded" => Ok(Self::Grounded),
            _ => Err(invalid(format!(
                "Remote Conditioning strategy is not registered: {name:?}"
            ))),
        }
    }
    fn bounds(self) -> (usize, usize) {
        match self {
            Self::Text => (0, 0),
            Self::Grounded => (1, 2),
        }
    }
}
pub(super) fn build(v: &Value, template: Option<Value>) -> PyResult<Value> {
    let memory = model_lifecycle::parse_policy(v.get("peer_memory_policy"), "Remote Conditioning")?;
    let clip_node = ClipSelection::parse(v)?.node();
    let request = scope(v, "Remote Conditioning")?;
    let prompt = text(v, "prompt")
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid("Remote Conditioning prompt must be a non-empty string"))?;
    let strategy = text(v, "strategy_name").unwrap_or("text");
    let selected = ConditioningStrategy::parse(strategy)?;
    let images = array(v, "image_refs");
    let (minimum, maximum) = selected.bounds();
    if images.len() < minimum || images.len() > maximum {
        return Err(invalid(format!(
            "Remote Conditioning {strategy} requires {minimum} to {maximum} images; got {}",
            images.len()
        )));
    }
    if selected == ConditioningStrategy::Text {
        let raw = template.ok_or_else(|| runtime("Remote Conditioning template is malformed"))?;
        let mut graph = if let Some(path) = raw.as_str() {
            let bytes = std::fs::read(path)
                .map_err(|_| runtime(format!("Remote Conditioning template is invalid: {path}")))?;
            serde_json::from_slice(&bytes)
                .map_err(|_| runtime(format!("Remote Conditioning template is invalid: {path}")))?
        } else {
            raw
        };
        for path in [
            "/clip/inputs",
            "/encode/inputs/text",
            "/save/inputs/filename_prefix",
        ] {
            if graph.pointer(path).is_none() {
                return Err(runtime("Remote Conditioning template is malformed"));
            }
        }
        let filename = graph["save"]["inputs"]["filename_prefix"]
            .as_str()
            .ok_or_else(|| runtime("Remote Conditioning template is malformed"))?;
        if graph["clip"]["inputs"]["clip_name"] != "__REMOTE_CONDITIONING_CLIP_NAME__"
            || graph["clip"]["inputs"]["type"] != "__REMOTE_CONDITIONING_CLIP_TYPE__"
            || graph["clip"]["inputs"]["device"] != "__REMOTE_CONDITIONING_CLIP_DEVICE__"
            || graph["encode"]["inputs"]["text"] != "__REMOTE_CONDITIONING_TEXT__"
            || filename
                .matches("__REMOTE_CONDITIONING_REQUEST_ID__")
                .count()
                != 1
        {
            return Err(runtime(
                "Remote Conditioning template has unexpected injection markers",
            ));
        }
        let filename = filename.replace("__REMOTE_CONDITIONING_REQUEST_ID__", request);
        graph["clip"]["inputs"] = clip_node["inputs"].clone();
        graph["encode"]["inputs"]["text"] = prompt.into();
        graph["save"]["inputs"]["filename_prefix"] = filename.into();
        model_lifecycle::apply_workflow_policy(&mut graph, memory, "save");
        return Ok(graph);
    }
    if v.get("grounding_px")
        .and_then(Value::as_u64)
        .is_none_or(|n| n > 4096)
    {
        return Err(invalid(
            "Remote Conditioning grounding_px must be 0 to 4096",
        ));
    }
    if text(v, "system_prompt").is_none() {
        return Err(invalid(
            "Remote Conditioning system_prompt must be a string",
        ));
    }
    if images
        .iter()
        .any(|s| s.as_str().is_none_or(|s| !s.ends_with(" [temp]")))
    {
        return Err(invalid(
            "Remote Conditioning image references must use validated temp uploads",
        ));
    }
    let mut graph = json!({"clip":clip_node,"encode":node("Krea2EditGroundedEncode",json!({"clip":link("clip",0),"prompt":prompt,"image":link("image_1",0),"grounding_px":v["grounding_px"],"system_prompt":v["system_prompt"]})),"save":node("SaveRemoteConditioning",json!({"conditioning":link("encode",0),"filename_prefix":format!("remote-conditioning/{request}/cond")}))});
    for (i, r) in images.iter().enumerate() {
        graph[format!("image_{}", i + 1)] = node("LoadImage", json!({"image":r}));
    }
    if images.len() == 2 {
        graph["encode"]["inputs"]["image_b"] = link("image_2", 0);
    }
    model_lifecycle::apply_workflow_policy(&mut graph, memory, "save");
    Ok(graph)
}

pub(super) fn validate(v: &Value, name: &str, image_count: usize) -> PyResult<()> {
    let remote = if name == "text" {
        "CLIPTextEncode"
    } else {
        "Krea2EditGroundedEncode"
    };
    if v.pointer("/input/required").is_none() || v.get("output").is_none() {
        return Err(runtime(format!(
            "Remote Conditioning {remote} capability is malformed"
        )));
    }
    if !has(v, "/input/required", &["clip", "prompt"])
        || !has(
            v,
            "/input/optional",
            if image_count > 1 {
                &["image", "image_b"]
            } else {
                &["image"]
            },
        )
        || !has(v, "/output", &["CONDITIONING"])
    {
        return Err(runtime(format!(
            "Remote Conditioning peer {remote} is incompatible with {name}"
        )));
    }
    Ok(())
}
