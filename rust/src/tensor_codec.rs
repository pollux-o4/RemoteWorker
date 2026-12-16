//! 텐서 구조 코덱: CONDITIONING·LATENT·VAE 결과를 피클 없이 safetensors 한 덩어리로 주고받는다.
//!
//! 형식: safetensors 텐서 표 + `__metadata__["remoteworker.tree"]`(구조 JSON).
//! 구조 노드: 텐서 `{"$t":키}` · NestedTensor `{"$n":[..]}` · dict `{"$d":{..}}` · tuple `{"$u":[..]}` · torch.Size `{"$s":[..]}`
//! · 유한하지 않은 실수 `{"$f":"nan"}` · 그 밖의 JSON 값(list·str·int·float·bool·null)은 그대로.
//! 다른 형식(피클 등)은 읽지 않는다: 로드는 코드 실행 없이 데이터만 복원한다.
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
    types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple},
};
use serde_json::{Map, Value, json};
use std::path::Path;

const TREE_KEY: &str = "remoteworker.tree";
const FORMAT_KEY: &str = "remoteworker.format";
const FORMAT: &str = "tensor-tree/1";
/// safetensors 헤더 상한(구조 JSON 포함). 잘못된 길이로 큰 할당을 하지 않게 막는다.
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

struct Encoder<'py> {
    py: Python<'py>,
    /// 저장 순서대로 `(dtype, shape, 바이트 뷰)`. 키는 순번(`t{i}`).
    tensors: Vec<(&'static str, Vec<usize>, Bound<'py, PyAny>)>,
    bytes: usize,
}

/// torch dtype → safetensors dtype. 표에 없는 dtype은 거절한다.
fn dtype_tag(dtype: &str) -> PyResult<&'static str> {
    Ok(match dtype {
        "torch.float64" => "F64",
        "torch.float32" => "F32",
        "torch.float16" => "F16",
        "torch.bfloat16" => "BF16",
        "torch.float8_e4m3fn" => "F8_E4M3",
        "torch.float8_e5m2" => "F8_E5M2",
        "torch.int64" => "I64",
        "torch.int32" => "I32",
        "torch.int16" => "I16",
        "torch.int8" => "I8",
        "torch.uint64" => "U64",
        "torch.uint32" => "U32",
        "torch.uint16" => "U16",
        "torch.uint8" => "U8",
        "torch.bool" => "BOOL",
        "torch.complex64" => "C64",
        other => {
            return Err(PyTypeError::new_err(format!(
                "tensor codec: unsupported dtype {other}"
            )));
        }
    })
}

impl<'py> Encoder<'py> {
    fn tensor(&mut self, value: &Bound<'py, PyAny>) -> PyResult<Value> {
        let t = value
            .call_method0("detach")?
            .call_method0("cpu")?
            .call_method0("contiguous")?;
        let dtype = dtype_tag(&t.getattr("dtype")?.str()?.to_string())?;
        let shape: Vec<usize> = t.getattr("shape")?.extract()?;
        // 같은 메모리를 바이트로 보는 뷰: 쓰기 때 사본 없이 파일로 나간다.
        let raw = t
            .call_method1("reshape", (-1,))?
            .call_method1("view", (self.py.import("torch")?.getattr("uint8")?,))?
            .call_method0("numpy")?;
        let size: usize = raw.getattr("nbytes")?.extract()?;
        self.bytes = self.bytes.saturating_add(size);
        let key = format!("t{}", self.tensors.len());
        self.tensors.push((dtype, shape, raw));
        Ok(json!({ "$t": key }))
    }

    fn encode(&mut self, value: &Bound<'py, PyAny>, at: &str) -> PyResult<Value> {
        let torch = self.py.import("torch")?;
        if value
            .getattr("is_nested")
            .map(|v| v.is_truthy())
            .unwrap_or(Ok(false))?
            && !torch.call_method1("is_tensor", (value,))?.is_truthy()?
        {
            let parts = value
                .call_method0("unbind")?
                .try_iter()?
                .enumerate()
                .map(|(i, p)| self.encode(&p?, &format!("{at}[{i}]")))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(json!({ "$n": parts }));
        }
        if torch.call_method1("is_tensor", (value,))?.is_truthy()? {
            return self.tensor(value);
        }
        if let Ok(dict) = value.cast::<PyDict>() {
            let mut out = Map::new();
            for (k, v) in dict.iter() {
                let key: String = k.extract().map_err(|_| {
                    PyTypeError::new_err(format!("tensor codec: {at} has a non-string key"))
                })?;
                let child = self.encode(&v, &format!("{at}.{key}"))?;
                out.insert(key, child);
            }
            return Ok(json!({ "$d": out }));
        }
        if value.is_instance(&torch.getattr("Size")?)? {
            return Ok(json!({ "$s": value.extract::<Vec<i64>>()? }));
        }
        let is_tuple = value.is_instance_of::<PyTuple>();
        if is_tuple || value.is_instance_of::<PyList>() {
            let items = value
                .try_iter()?
                .enumerate()
                .map(|(i, p)| self.encode(&p?, &format!("{at}[{i}]")))
                .collect::<PyResult<Vec<_>>>()?;
            return Ok(if is_tuple {
                json!({ "$u": items })
            } else {
                Value::Array(items)
            });
        }
        if value.is_none() {
            return Ok(Value::Null);
        }
        if value.is_instance_of::<PyBool>() {
            return Ok(Value::Bool(value.extract()?));
        }
        if value.is_instance_of::<PyInt>() {
            let n: i64 = value.extract().map_err(|_| {
                PyValueError::new_err(format!("tensor codec: {at} integer out of range"))
            })?;
            return Ok(json!(n));
        }
        if value.is_instance_of::<PyFloat>() {
            let f: f64 = value.extract()?;
            return Ok(if f.is_finite() {
                json!(f)
            } else {
                json!({ "$f": value.repr()?.to_string() })
            });
        }
        if value.is_instance_of::<PyString>() {
            return Ok(Value::String(value.extract()?));
        }
        Err(PyTypeError::new_err(format!(
            "tensor codec: unsupported {} at {at}",
            value.get_type().name()?
        )))
    }
}

fn decode<'py>(
    py: Python<'py>,
    node: &Value,
    tensors: &Bound<'py, PyDict>,
) -> PyResult<Bound<'py, PyAny>> {
    let bad = || PyValueError::new_err("tensor codec: malformed tree");
    Ok(match node {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.into_pyobject(py)?.into_any(),
            None => n.as_f64().ok_or_else(bad)?.into_pyobject(py)?.into_any(),
        },
        Value::String(s) => PyString::new(py, s).into_any(),
        Value::Array(items) => PyList::new(
            py,
            items
                .iter()
                .map(|v| decode(py, v, tensors))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Value::Object(map) if map.len() == 1 => {
            let (tag, inner) = map.iter().next().ok_or_else(bad)?;
            match (tag.as_str(), inner) {
                ("$t", Value::String(key)) => tensors.get_item(key)?.ok_or_else(bad)?,
                ("$d", Value::Object(fields)) => {
                    let out = PyDict::new(py);
                    for (k, v) in fields {
                        out.set_item(k, decode(py, v, tensors)?)?;
                    }
                    out.into_any()
                }
                ("$u", Value::Array(items)) => PyTuple::new(
                    py,
                    items
                        .iter()
                        .map(|v| decode(py, v, tensors))
                        .collect::<PyResult<Vec<_>>>()?,
                )?
                .into_any(),
                ("$s", Value::Array(_)) => py
                    .import("torch")?
                    .getattr("Size")?
                    .call1((decode(py, inner, tensors)?,))?,
                ("$n", Value::Array(items)) => {
                    let parts = items
                        .iter()
                        .map(|v| decode(py, v, tensors))
                        .collect::<PyResult<Vec<_>>>()?;
                    py.import("comfy.nested_tensor")?
                        .getattr("NestedTensor")?
                        .call1((PyList::new(py, parts)?,))?
                }
                ("$f", Value::String(text)) => {
                    py.import("builtins")?.getattr("float")?.call1((text,))?
                }
                _ => return Err(bad()),
            }
        }
        Value::Object(_) => return Err(bad()),
    })
}

/// safetensors 형식 그대로 쓴다: 8바이트 헤더 길이 + 헤더 JSON(8바이트 정렬) + 텐서 본문(사본 없이 뷰를 바로 씀).
fn write<'py>(
    value: &Bound<'py, PyAny>,
    max_bytes: Option<usize>,
    sink: &Bound<'py, PyAny>,
) -> PyResult<()> {
    let py = value.py();
    let mut enc = Encoder {
        py,
        tensors: Vec::new(),
        bytes: 0,
    };
    let tree = enc.encode(value, "$")?;
    if max_bytes.is_some_and(|max| enc.bytes > max) {
        return Err(PyValueError::new_err(format!(
            "tensor codec: {} bytes exceed the transfer limit",
            enc.bytes
        )));
    }
    let mut header = Map::new();
    header.insert(
        "__metadata__".into(),
        json!({ FORMAT_KEY: FORMAT, TREE_KEY: tree.to_string() }),
    );
    let mut offset = 0usize;
    for (i, (dtype, shape, raw)) in enc.tensors.iter().enumerate() {
        let end = offset + raw.getattr("nbytes")?.extract::<usize>()?;
        header.insert(
            format!("t{i}"),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, end] }),
        );
        offset = end;
    }
    let mut text = Value::Object(header).to_string().into_bytes();
    text.resize(text.len().div_ceil(8) * 8, b' ');
    sink.call_method1(
        "write",
        (PyBytes::new(py, &(text.len() as u64).to_le_bytes()),),
    )?;
    sink.call_method1("write", (PyBytes::new(py, &text),))?;
    for (_, _, raw) in &enc.tensors {
        sink.call_method1("write", (raw,))?;
    }
    Ok(())
}

/// safetensors 헤더에서 구조 JSON만 읽는다. 이 코덱 형식이 아니면 거절한다.
fn tree_of(header: &[u8]) -> PyResult<Value> {
    let bad = |why: &str| {
        PyValueError::new_err(format!(
            "tensor codec: not a RemoteWorker tensor artifact ({why})"
        ))
    };
    let header: Value = serde_json::from_slice(header).map_err(|_| bad("header"))?;
    let meta = header.get("__metadata__").ok_or_else(|| bad("metadata"))?;
    if meta.get(FORMAT_KEY).and_then(Value::as_str) != Some(FORMAT) {
        return Err(bad("format"));
    }
    serde_json::from_str(
        meta.get(TREE_KEY)
            .and_then(Value::as_str)
            .ok_or_else(|| bad("tree"))?,
    )
    .map_err(|_| bad("tree"))
}

fn header_len(prefix: &[u8]) -> PyResult<usize> {
    let n = u64::from_le_bytes(prefix.get(..8).and_then(|p| p.try_into().ok()).ok_or_else(
        || PyValueError::new_err("tensor codec: not a RemoteWorker tensor artifact (truncated)"),
    )?);
    if n > MAX_HEADER_BYTES {
        return Err(PyValueError::new_err(
            "tensor codec: not a RemoteWorker tensor artifact (header size)",
        ));
    }
    Ok(n as usize)
}

pub fn dumps<'py>(
    value: &Bound<'py, PyAny>,
    max_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    let sink = value.py().import("io")?.getattr("BytesIO")?.call0()?;
    write(value, max_bytes, &sink)?;
    Ok(sink.call_method0("getvalue")?.cast_into::<PyBytes>()?)
}

pub fn loads<'py>(
    data: &Bound<'py, PyAny>,
    max_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = data.py();
    let raw = data.cast::<PyBytes>()?.as_bytes();
    if raw.is_empty() || max_bytes.is_some_and(|max| raw.len() > max) {
        return Err(PyValueError::new_err(
            "tensor codec: artifact size is invalid",
        ));
    }
    let n = header_len(raw)?;
    let tree = tree_of(raw.get(8..8 + n).ok_or_else(|| {
        PyValueError::new_err("tensor codec: not a RemoteWorker tensor artifact (truncated)")
    })?)?;
    let tensors = py
        .import("safetensors.torch")?
        .call_method1("load", (data,))?
        .cast_into::<PyDict>()?;
    decode(py, &tree, &tensors)
}

pub fn save_file(value: &Bound<'_, PyAny>, path: &Bound<'_, PyAny>) -> PyResult<()> {
    let sink = value
        .py()
        .import("builtins")?
        .getattr("open")?
        .call1((path, "wb"))?;
    let result = write(value, None, &sink);
    sink.call_method0("close")?;
    result
}

pub fn load_file<'py>(path: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    use std::io::Read;
    let py = path.py();
    let p: std::path::PathBuf = path.extract()?;
    let mut file = std::fs::File::open(Path::new(&p))?;
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let mut header = vec![0u8; header_len(&prefix)?];
    file.read_exact(&mut header)?;
    let tree = tree_of(&header)?;
    // 텐서 본문은 safetensors가 메모리 매핑으로 읽는다(중간 바이트 사본 없음).
    let tensors = py
        .import("safetensors.torch")?
        .call_method1("load_file", (path,))?
        .cast_into::<PyDict>()?;
    decode(py, &tree, &tensors)
}

#[pyfunction]
#[pyo3(signature=(value, max_bytes=None))]
fn tensor_dumps<'py>(
    value: &Bound<'py, PyAny>,
    max_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyBytes>> {
    dumps(value, max_bytes)
}
#[pyfunction]
#[pyo3(signature=(data, max_bytes=None))]
fn tensor_loads<'py>(
    data: &Bound<'py, PyAny>,
    max_bytes: Option<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    loads(data, max_bytes)
}
#[pyfunction]
fn tensor_save_file(value: &Bound<'_, PyAny>, path: &Bound<'_, PyAny>) -> PyResult<()> {
    save_file(value, path)
}
#[pyfunction]
fn tensor_load_file<'py>(path: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    load_file(path)
}
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tensor_dumps, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_loads, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_save_file, m)?)?;
    m.add_function(wrap_pyfunction!(tensor_load_file, m)?)?;
    Ok(())
}
