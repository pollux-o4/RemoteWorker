use super::*;
use crate::model_lifecycle::{self, PeerMemoryPolicy};

struct Dimensions {
    width: i64,
    height: i64,
    length: i64,
}
impl Dimensions {
    fn parse(v: &Value, reference: bool) -> PyResult<Self> {
        let width = v["width"].as_i64().unwrap_or(0);
        let height = v["height"].as_i64().unwrap_or(0);
        let length = v["length"].as_i64().unwrap_or(0);
        if width < 32
            || height < 32
            || length < 5
            || (!reference && (width % 32 != 0 || height % 32 != 0))
        {
            return Err(invalid(if reference {
                "Remote MiniMax H3 dimensions or ref_image_size are invalid"
            } else {
                "Remote MiniMax H3 Image to Video dimensions are invalid"
            }));
        }
        Ok(Self {
            width,
            height,
            length,
        })
    }
}
pub(super) fn build(v: &Value, reference: bool) -> PyResult<Value> {
    let memory =
        model_lifecycle::parse_h3_policy(v.get("peer_memory_policy"), "Remote MiniMax H3")?;
    if !nonempty(v, "vae_name")
        || !nonempty(v, "prompt")
        || reference && !nonempty(v, "audio_vae_name")
    {
        return Err(invalid(if reference {
            "Remote MiniMax H3 requires non-empty VAE names and prompt"
        } else {
            "Remote MiniMax H3 Image to Video requires a non-empty prompt and VAE name"
        }));
    }
    let Dimensions {
        width,
        height,
        length,
    } = Dimensions::parse(v, reference)?;
    if reference && !matches!(text(v, "ref_image_size"), Some("match" | "max")) {
        return Err(invalid(
            "Remote MiniMax H3 dimensions or ref_image_size are invalid",
        ));
    }
    let request = scope(v, "Remote MiniMax H3")?;
    let mut encode = json!({"clip":link("clip",0),"vae":link("vae",0),"prompt":v["prompt"],"width":width,"height":height,"length":length});
    let mut graph = json!({"clip":ClipSelection::parse(v)?.node(),"vae":node("VAELoader",json!({"vae_name":v["vae_name"]})),"save":node("SaveRemoteConditioning",json!({"conditioning":link("encode",0),"filename_prefix":format!("remote-conditioning/{request}/cond")})),"save_latent":node("SaveRemoteLatent",json!({"samples":link("encode",1),"filename_prefix":format!("remote-conditioning/{request}/latent")}))});
    if reference {
        let images = array(v, "image_refs");
        let videos = array(v, "video_refs");
        let va = array(v, "video_audio_refs");
        let audios = array(v, "audio_refs");
        if images.len() > 9 || videos.len() > 3 {
            return Err(invalid("Remote MiniMax H3 reference count is invalid"));
        }
        if va.len() > 3 || audios.len() > 3 {
            return Err(invalid(
                "Remote MiniMax H3 audio reference count is invalid",
            ));
        }
        if va.len() > videos.len() {
            return Err(invalid(
                "Remote MiniMax H3 video audio cannot exceed reference videos",
            ));
        }
        graph["audio_vae"] = node("VAELoader", json!({"vae_name":v["audio_vae_name"]}));
        encode["audio_vae"] = link("audio_vae", 0);
        encode["ref_image_size"] = v["ref_image_size"].clone();
        for (i, r) in images.iter().enumerate() {
            let name = format!("ref_image_{i}");
            graph[&name] = node("LoadImage", json!({"image":r}));
            encode[format!("ref_images.{name}")] = link(&name, 0);
        }
        for (i, frames) in videos.iter().enumerate() {
            let refs = frames
                .as_array()
                .ok_or_else(|| invalid("Remote MiniMax H3 reference video has no frames"))?;
            let prefix = format!("ref_video_{i}_frame");
            let mut previous = Value::Null;
            for (fi, frame) in refs.iter().enumerate() {
                let name = format!("{prefix}_{fi}");
                graph[&name] = node("LoadImage", json!({"image":frame}));
                let current = link(&name, 0);
                if fi == 0 {
                    previous = current;
                } else {
                    let name = format!("ref_video_{i}_batch_{fi}");
                    graph[&name] = node("ImageBatch", json!({"image1":previous,"image2":current}));
                    previous = link(&name, 0);
                }
            }
            if refs.is_empty() {
                return Err(invalid("Remote MiniMax H3 reference video has no frames"));
            }
            encode[format!("ref_videos.ref_video_{i}")] = previous;
        }
        for (values, prefix, group) in [
            (va, "ref_video_audio", "ref_video_audios"),
            (audios, "ref_audio", "ref_audios"),
        ] {
            for (i, r) in values.iter().enumerate() {
                let name = format!("{prefix}_{i}");
                graph[&name] = node("LoadAudio", json!({"audio":r}));
                encode[format!("{group}.{name}")] = link(&name, 0);
            }
        }
    } else {
        for field in ["first_frame", "last_frame"] {
            if !v[field].is_null() {
                let name = format!("{field}_loader");
                graph[&name] = node("LoadImage", json!({"image":v[field]}));
                encode[field] = link(&name, 0);
            }
        }
    }
    graph["encode"] = node(
        if reference {
            "MiniMaxH3ReferenceToVideo"
        } else {
            "MiniMaxH3ImageToVideo"
        },
        encode,
    );
    if memory != PeerMemoryPolicy::Keep {
        graph["save_latent"]["inputs"]["dependency"] = link("save", 0);
    }
    model_lifecycle::apply_workflow_policy(&mut graph, memory, "save_latent");
    Ok(graph)
}

pub(super) fn validate(v: &Value) -> PyResult<()> {
    if !has(v, "/output", &["CONDITIONING", "LATENT"]) {
        return Err(runtime("Remote MiniMax H3 peer is incompatible"));
    }
    if v.pointer("/input/optional").is_none() {
        return Err(runtime(
            "Remote MiniMax H3 peer ref2va capability is malformed",
        ));
    }
    if !has(
        v,
        "/input/optional",
        &["ref_images", "ref_videos", "ref_video_audios", "ref_audios"],
    ) {
        return Err(runtime(
            "Remote MiniMax H3 peer does not support the nested reference input contract",
        ));
    }
    Ok(())
}
