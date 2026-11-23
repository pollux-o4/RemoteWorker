//! Native CPU terminal chains eligible for cooperative sampler handoff.
use pyo3::{
    prelude::*,
    types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString},
};
use std::collections::HashSet;

fn scalar(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    Ok(value.is_none()
        || value.is_instance_of::<PyBool>()
        || value.is_instance_of::<PyInt>()
        || value.is_instance_of::<PyString>()
        || (value.is_instance_of::<PyFloat>() && value.extract::<f64>()?.is_finite()))
}

#[pyfunction]
fn pipeline_cpu_tail(
    classes: &Bound<'_, PyDict>,
    allowed_classes: &Bound<'_, PyDict>,
    dynprompt: &Bound<'_, PyAny>,
    decoder_id: &str,
    outputs: &Bound<'_, PyAny>,
) -> PyResult<bool> {
    let Ok(outputs) = outputs.extract::<Vec<String>>() else {
        return Ok(false);
    };
    if outputs.is_empty() {
        return Ok(false);
    }
    let mut crops = HashSet::new();
    for output in outputs {
        // The current decoder is already evaluated when its CPU result is marked.
        if output == decoder_id {
            continue;
        }
        let mut key = output;
        let mut path = HashSet::new();
        let mut terminal = true;
        let mut crop_path = Vec::new();
        loop {
            if key == decoder_id {
                break;
            }
            if !terminal && crops.contains(&key) {
                break;
            }
            if !path.insert(key.clone()) {
                return Ok(false);
            }
            let Ok(node) = dynprompt.call_method1("get_node", (&key,)) else {
                return Ok(false);
            };
            let Ok(node) = node.cast::<PyDict>() else {
                return Ok(false);
            };
            let Some(name) = node
                .get_item("class_type")?
                .and_then(|name| name.extract::<String>().ok())
            else {
                return Ok(false);
            };
            if (terminal && !matches!(name.as_str(), "SaveImage" | "PreviewImage"))
                || (!terminal && name != "ImageCrop")
            {
                return Ok(false);
            }
            let Some(class) = classes.get_item(&name)? else {
                return Ok(false);
            };
            let Some(allowed) = allowed_classes.get_item(&name)? else {
                return Ok(false);
            };
            if !class.is(&allowed) {
                return Ok(false);
            }
            let Some(inputs) = node.get_item("inputs")? else {
                return Ok(false);
            };
            let Ok(inputs) = inputs.cast::<PyDict>() else {
                return Ok(false);
            };
            let mut upstream = None;
            let image_field = if terminal { "images" } else { "image" };
            for (field, value) in inputs.iter() {
                let Ok(field) = field.extract::<String>() else {
                    return Ok(false);
                };
                if field == image_field {
                    let Ok(link) = value.cast::<PyList>() else {
                        return Ok(false);
                    };
                    if link.len() != 2 {
                        return Ok(false);
                    }
                    let slot = link.get_item(1)?;
                    if slot.is_instance_of::<PyBool>() || slot.extract::<u64>().ok() != Some(0) {
                        return Ok(false);
                    }
                    upstream = link.get_item(0)?.extract::<String>().ok();
                } else if !(match name.as_str() {
                    "ImageCrop" => matches!(field.as_str(), "width" | "height" | "x" | "y"),
                    "SaveImage" => field == "filename_prefix",
                    "PreviewImage" => false,
                    _ => false,
                }) || !scalar(&value)?
                {
                    return Ok(false);
                }
            }
            let Some(upstream) = upstream else {
                return Ok(false);
            };
            if !terminal {
                crop_path.push(key);
            }
            key = upstream;
            terminal = false;
        }
        crops.extend(crop_path);
    }
    Ok(true)
}

pub(super) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pipeline_cpu_tail, m)?)?;
    Ok(())
}
