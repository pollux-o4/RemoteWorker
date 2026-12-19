use pyo3::{prelude::*, types::*};
use std::collections::HashSet;

#[derive(Debug)]
struct Candidate {
    key: String,
    signature: Option<String>,
    lineage: Vec<String>,
    unresolved: bool,
    eligible: bool,
}

fn candidate(value: &Bound<'_, PyDict>) -> PyResult<Candidate> {
    let signature = value.get_item("signature")?;
    let lineage = value.get_item("lineage")?;
    Ok(Candidate {
        key: value
            .get_item("key")?
            .ok_or_else(|| {
                pyo3::exceptions::PyValueError::new_err("model candidate key is required")
            })?
            .extract()?,
        signature: signature
            .and_then(|value| {
                if value.is_none() {
                    None
                } else {
                    Some(value.extract())
                }
            })
            .transpose()?,
        lineage: lineage
            .map(|value| value.extract())
            .transpose()?
            .unwrap_or_default(),
        unresolved: value
            .get_item("unresolved")?
            .is_some_and(|v| v.is_truthy().unwrap_or(true)),
        eligible: value
            .get_item("eligible")?
            .is_none_or(|v| v.is_truthy().unwrap_or(false)),
    })
}

fn evictions(
    candidates: Vec<Candidate>,
    signatures: HashSet<String>,
    lineages: HashSet<String>,
) -> (Vec<String>, Vec<String>) {
    let mut retired = Vec::new();
    let mut preserved_lineage = lineages.clone();
    for candidate in candidates {
        let protected = candidate.unresolved
            || candidate
                .signature
                .as_ref()
                .is_some_and(|key| signatures.contains(key))
            || candidate
                .lineage
                .iter()
                .any(|token| lineages.contains(token));
        if candidate.eligible && !protected {
            retired.push(candidate.key);
        } else {
            preserved_lineage.extend(candidate.lineage);
        }
    }
    (retired, preserved_lineage.into_iter().collect())
}

#[pyfunction]
fn plan_model_evictions(
    candidates: &Bound<'_, PyList>,
    current_signatures: Vec<String>,
    active_signatures: Vec<String>,
    next_signatures: Vec<String>,
    active_lineage: Vec<String>,
) -> PyResult<Py<PyDict>> {
    let py = candidates.py();
    let candidates = candidates
        .try_iter()?
        .map(|value| {
            let value = value?.cast_into::<PyDict>()?;
            candidate(&value)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let protected_signatures = current_signatures
        .into_iter()
        .chain(active_signatures)
        .chain(next_signatures)
        .collect();
    let (retired, preserved_lineage) = evictions(
        candidates,
        protected_signatures,
        active_lineage.into_iter().collect(),
    );
    let result = PyDict::new(py);
    result.set_item("retired", retired)?;
    result.set_item("preserved_lineage", preserved_lineage)?;
    Ok(result.unbind())
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(plan_model_evictions, module)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn planner_preserves_exact_future_models_and_live_patchers() {
        let clip = Candidate {
            key: "clip".into(),
            signature: Some("clip:a".into()),
            lineage: vec!["patcher:11".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let vae = Candidate {
            key: "vae".into(),
            signature: Some("vae:a".into()),
            lineage: vec!["clone:shared".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let unet = Candidate {
            key: "unet".into(),
            signature: Some("unet:a".into()),
            lineage: vec!["patcher:13".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let unknown = Candidate {
            key: "unknown".into(),
            signature: None,
            lineage: Vec::new(),
            unresolved: true,
            eligible: true,
        };
        let (evict, preserved) = evictions(
            vec![clip, vae, unet, unknown],
            HashSet::from(["clip:a".to_owned()]),
            HashSet::from(["clone:shared".to_owned()]),
        );
        assert_eq!(evict, vec!["unet"]);
        assert!(preserved.contains(&"patcher:11".to_owned()));
        assert!(preserved.contains(&"clone:shared".to_owned()));
    }

    #[test]
    fn unused_wrapper_is_evicted_without_unloading_a_protected_base_clone() {
        let base = Candidate {
            key: "base".into(),
            signature: Some("model:base".into()),
            lineage: vec!["clone:shared".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let wrapper = Candidate {
            key: "wrapper".into(),
            signature: Some("model:patched".into()),
            lineage: vec!["clone:shared".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let (retired, preserved) = evictions(
            vec![base, wrapper],
            HashSet::from(["model:base".to_owned()]),
            HashSet::new(),
        );
        assert_eq!(retired, vec!["wrapper"]);
        assert_eq!(preserved, vec!["clone:shared"]);
    }

    #[test]
    fn ineligible_cache_entries_contribute_lineage_without_blocking_target_eviction() {
        let clip = Candidate {
            key: "clip".into(),
            signature: Some("clip:h3".into()),
            lineage: vec!["clone:shared".to_owned()],
            unresolved: false,
            eligible: true,
        };
        let base = Candidate {
            key: "base".into(),
            signature: Some("model:base".into()),
            lineage: vec!["clone:shared".to_owned()],
            unresolved: false,
            eligible: false,
        };
        let (retired, preserved) = evictions(vec![clip, base], HashSet::new(), HashSet::new());
        assert_eq!(retired, vec!["clip"]);
        assert_eq!(preserved, vec!["clone:shared"]);
    }
}
