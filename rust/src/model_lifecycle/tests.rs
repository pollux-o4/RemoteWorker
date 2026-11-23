use super::*;

#[test]
fn default_and_explicit_policy_parse_centrally() {
    assert_eq!(
        parse_policy(None, "Remote Worker").unwrap(),
        PeerMemoryPolicy::Keep
    );
    assert_eq!(
        parse_policy(Some(&json!("release_after_result")), "Remote Worker").unwrap(),
        PeerMemoryPolicy::ReleaseAfterResult
    );
    assert_eq!(
        parse_h3_policy(Some(&json!(H3_CACHE_RELEASE_POLICY)), "Remote MiniMax H3").unwrap(),
        PeerMemoryPolicy::ReleaseAfterResultAndCache
    );
    assert!(parse_policy(Some(&json!(H3_CACHE_RELEASE_POLICY)), "Remote Qwen").is_err());
    assert!(parse_policy(Some(&json!("unknown")), "Remote Worker").is_err());
    for invalid in [json!(null), json!(1), json!({})] {
        assert!(parse_policy(Some(&invalid), "Remote Worker").is_err());
    }
}

#[test]
fn cleanup_links_only_models_found_in_workflow() {
    let mut graph = json!({
        "clip":{"class_type":"CLIPLoader"},
        "vae":{"class_type":"VAELoader"},
        "audio_vae":{"class_type":"VAELoader"},
        "save":{"class_type":"SaveRemoteOutput"}
    });
    apply_workflow_policy(&mut graph, PeerMemoryPolicy::ReleaseAfterResult, "save");
    assert_eq!(
        graph["cleanup"],
        json!({"class_type":"RemoteModelRelease","inputs":{"anything":["save",0],"clip":["clip",0],"vae":["vae",0],"audio_vae":["audio_vae",0]}})
    );
    apply_workflow_policy(&mut graph, PeerMemoryPolicy::Keep, "save");
    assert!(graph.get("cleanup").is_none());

    let mut h3 = json!({
        "clip":{"class_type":"CLIPLoader"},
        "vae":{"class_type":"VAELoader"},
        "encode":{"class_type":"MiniMaxH3ImageToVideo"},
        "save":{"class_type":"SaveRemoteConditioning"},
        "save_latent":{"class_type":"SaveRemoteLatent"}
    });
    apply_workflow_policy(
        &mut h3,
        PeerMemoryPolicy::ReleaseAfterResultAndCache,
        "save_latent",
    );
    assert_eq!(h3["cleanup"]["inputs"]["release_cpu_cache"], true);
    assert!(h3["cleanup"]["inputs"].get("clip").is_none());
}

#[test]
fn release_capability_requires_typed_ports() {
    let valid = json!({"input":{"required":{"anything":["*"]},"optional":{"clip":["CLIP"],"vae":["VAE"],"audio_vae":["VAE"]}}});
    assert!(validate_capability_value(&valid, false).is_ok());
    assert!(validate_capability_value(&valid, true).is_err());
    let with_cache = json!({"input":{"required":{"anything":["*"]},"optional":{"clip":["CLIP"],"vae":["VAE"],"audio_vae":["VAE"],"release_cpu_cache":["BOOLEAN"]}}});
    assert!(validate_capability_value(&with_cache, true).is_ok());
    let legacy = json!({"input":{"required":{"offload_model":["BOOLEAN"],"offload_cache":["BOOLEAN"]},"optional":{"anything":["*"]}}});
    assert!(validate_capability_value(&legacy, false).is_err());
}
