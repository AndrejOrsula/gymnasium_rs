//! Validation and decoding for the site's small, checked-in policy artifacts.
//!
//! Each `policies/<name>.policy.json` is an `oniro.policy/0-draft` manifest written by
//! `oniro export-policy`; Oniro's `policy_export.rs` owns the format, so update this reader when
//! it settles. `build.rs` checks the adjacent weights' SHA-256, tensor names and shapes, chained
//! layer widths, activations, action rule, normalization vectors and declared costs, then embeds
//! the numbers; no artifact is fetched at runtime and an empty directory ships no policies.
//! Manifests are public build inputs: keep provenance factual and free of local paths,
//! credentials and machine data.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub struct ArtifactLayer {
    pub input: usize,
    pub output: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub activation: String,
}

#[derive(Clone, Debug)]
pub struct ArtifactObsNorm {
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub clip: Option<f32>,
}

#[derive(Clone, Debug)]
pub struct ArtifactPolicy {
    pub env_id: String,
    pub family: String,
    pub weights_sha256: String,
    pub layers: Vec<ArtifactLayer>,
    pub obs_norm: Option<ArtifactObsNorm>,
    pub action_rule: String,
    pub oniro_commit: Option<String>,
    pub gymnasium_commit: Option<String>,
    pub report_sha256: Option<String>,
    pub held_out_return: f64,
    pub eval_seeds: Vec<u64>,
    pub solve_bar: f64,
    pub note: String,
    pub parameters: usize,
    pub multiply_adds: usize,
    pub bytes: usize,
    /// JSON metadata exposed by the demo for inspection.
    pub info_json: String,
}

fn err(path: &Path, message: impl std::fmt::Display) -> String {
    format!("{}: {message}", path.display())
}

fn string<'a>(value: &'a Value, key: &str, path: &Path) -> Result<&'a str, String> {
    value
        .get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| err(path, format!("missing/string field {key:?}")))
}

fn number(value: &Value, key: &str, path: &Path) -> Result<f64, String> {
    value
        .get(key)
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
        .ok_or_else(|| err(path, format!("missing/finite number field {key:?}")))
}

fn count(value: &Value, key: &str, path: &Path) -> Result<usize, String> {
    value
        .get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| err(path, format!("missing/nonnegative integer field {key:?}")))
}

struct TensorFile<'a> {
    payload: &'a [u8],
    tensors: std::collections::BTreeMap<String, (Vec<usize>, usize, usize)>,
}

impl<'a> TensorFile<'a> {
    fn parse(bytes: &'a [u8], path: &Path) -> Result<Self, String> {
        let raw_len = bytes
            .get(..8)
            .ok_or_else(|| err(path, "truncated safetensors header length"))?;
        let header_len =
            usize::try_from(u64::from_le_bytes(raw_len.try_into().expect("eight bytes")))
                .map_err(|_| err(path, "safetensors header too large"))?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| err(path, "safetensors header length overflow"))?;
        let header: Value = serde_json::from_slice(
            bytes
                .get(8..data_start)
                .ok_or_else(|| err(path, "truncated safetensors header"))?,
        )
        .map_err(|e| err(path, format!("invalid safetensors header: {e}")))?;
        let header = header
            .as_object()
            .ok_or_else(|| err(path, "safetensors header must be an object"))?;
        let payload = bytes
            .get(data_start..)
            .ok_or_else(|| err(path, "invalid safetensors payload start"))?;
        let mut tensors = std::collections::BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, descriptor) in header {
            if name == "__metadata__" {
                continue;
            }
            if descriptor.get("dtype").and_then(Value::as_str) != Some("F32") {
                return Err(err(path, format!("tensor {name:?} must have F32 dtype")));
            }
            let shape = descriptor
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| err(path, format!("tensor {name:?} has no shape")))?
                .iter()
                .map(|dim| {
                    dim.as_u64()
                        .and_then(|n| usize::try_from(n).ok())
                        .filter(|n| *n > 0)
                        .ok_or_else(|| err(path, format!("tensor {name:?} has invalid shape")))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let offsets = descriptor
                .get("data_offsets")
                .and_then(Value::as_array)
                .filter(|v| v.len() == 2)
                .ok_or_else(|| err(path, format!("tensor {name:?} has invalid data_offsets")))?;
            let start = offsets[0]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| err(path, format!("tensor {name:?} has invalid start offset")))?;
            let end = offsets[1]
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n >= start)
                .ok_or_else(|| err(path, format!("tensor {name:?} has invalid end offset")))?;
            let elements = shape
                .iter()
                .try_fold(1usize, |size, dim| size.checked_mul(*dim))
                .ok_or_else(|| err(path, format!("tensor {name:?} shape overflow")))?;
            if elements.checked_mul(4) != Some(end - start) || end > payload.len() {
                return Err(err(
                    path,
                    format!("tensor {name:?} shape and data range disagree"),
                ));
            }
            ranges.push((start, end, name.clone()));
            tensors.insert(name.clone(), (shape, start, end));
        }
        ranges.sort_by_key(|(start, _, _)| *start);
        let mut cursor = 0;
        for (start, end, name) in ranges {
            if start != cursor {
                return Err(err(
                    path,
                    format!("tensor {name:?} has overlapping or non-contiguous data"),
                ));
            }
            cursor = end;
        }
        if cursor != payload.len() {
            return Err(err(path, "unreferenced or truncated safetensors payload"));
        }
        Ok(Self { payload, tensors })
    }

    fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    fn tensor(&self, name: &str, path: &Path) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (shape, start, end) = self
            .tensors
            .get(name)
            .ok_or_else(|| err(path, format!("missing tensor {name:?}")))?;
        let values = self.payload[*start..*end]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|bytes| f32::from_le_bytes(*bytes))
            .collect::<Vec<_>>();
        if values.iter().any(|v| !v.is_finite()) {
            return Err(err(
                path,
                format!("tensor {name:?} contains a non-finite value"),
            ));
        }
        Ok((shape.clone(), values))
    }
}

fn tensor(
    tensors: &TensorFile<'_>,
    name: &str,
    path: &Path,
) -> Result<(Vec<usize>, Vec<f32>), String> {
    tensors.tensor(name, path)
}

/// Read and fully validate one manifest and its F32 safetensors payload.
#[allow(clippy::too_many_lines)]
pub fn validate_policy(manifest_path: &Path) -> Result<ArtifactPolicy, String> {
    let raw = std::fs::read(manifest_path).map_err(|e| err(manifest_path, e))?;
    let manifest: Value = serde_json::from_slice(&raw).map_err(|e| err(manifest_path, e))?;
    if string(&manifest, "schema", manifest_path)? != "oniro.policy/0-draft" {
        return Err(err(manifest_path, "unsupported schema"));
    }
    let env_id = string(&manifest, "env_id", manifest_path)?.to_owned();
    let family = string(&manifest, "family", manifest_path)?.to_owned();
    if string(&manifest, "weight_layout", manifest_path)? != "in_out" {
        return Err(err(manifest_path, "weight_layout must be \"in_out\""));
    }
    let weights_name = string(&manifest, "weights", manifest_path)?;
    let manifest_stem = manifest_path
        .file_name()
        .and_then(|name| name.to_str())
        .and_then(|name| name.strip_suffix(".policy.json"))
        .filter(|stem| !stem.is_empty())
        .ok_or_else(|| {
            err(
                manifest_path,
                "manifest filename must be <name>.policy.json",
            )
        })?;
    let expected_weights = format!("{manifest_stem}.safetensors");
    if Path::new(weights_name).components().count() != 1
        || weights_name.contains('/')
        || weights_name.contains('\\')
        || !weights_name.ends_with(".safetensors")
        || weights_name != expected_weights
    {
        return Err(err(
            manifest_path,
            "weights must be the adjacent <name>.safetensors file",
        ));
    }
    let weights_path = manifest_path
        .parent()
        .unwrap_or(Path::new("."))
        .join(weights_name);
    let weights_bytes = std::fs::read(&weights_path).map_err(|e| err(&weights_path, e))?;
    let actual_hash = format!("{:x}", Sha256::digest(&weights_bytes));
    let weights_sha256 = string(&manifest, "weights_sha256", manifest_path)?.to_ascii_lowercase();
    if actual_hash != weights_sha256 {
        return Err(err(
            manifest_path,
            format!("weights_sha256 mismatch: expected {weights_sha256}, got {actual_hash}"),
        ));
    }
    let tensors = TensorFile::parse(&weights_bytes, &weights_path)?;
    let layer_values = manifest
        .get("layers")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| err(manifest_path, "layers must be a non-empty array"))?;
    let mut layers = Vec::with_capacity(layer_values.len());
    let mut previous_output = None;
    let mut parameters = 0usize;
    let mut multiply_adds = 0usize;
    let mut used_tensors = std::collections::BTreeSet::new();
    for (index, layer) in layer_values.iter().enumerate() {
        let weight_tensor = string(layer, "weight", manifest_path)?;
        let bias_name = string(layer, "bias", manifest_path)?;
        let activation = string(layer, "activation", manifest_path)?.to_owned();
        if !matches!(activation.as_str(), "relu" | "tanh" | "none") {
            return Err(err(
                manifest_path,
                format!("unsupported activation {activation:?}"),
            ));
        }
        let (weight_shape, weights) = tensor(&tensors, weight_tensor, &weights_path)?;
        let (bias_shape, bias) = tensor(&tensors, bias_name, &weights_path)?;
        if weight_shape.len() != 2 || bias_shape.len() != 1 || weight_shape[1] != bias_shape[0] {
            return Err(err(
                manifest_path,
                format!("layer {index} tensor shapes must be [in,out] weights and [out] bias"),
            ));
        }
        let input = weight_shape[0];
        let output = weight_shape[1];
        if input == 0 || output == 0 || previous_output.is_some_and(|n| n != input) {
            return Err(err(
                manifest_path,
                format!("layer {index} has invalid or unchained dimensions"),
            ));
        }
        previous_output = Some(output);
        let layer_parameters = weights
            .len()
            .checked_add(bias.len())
            .ok_or_else(|| err(manifest_path, "parameter count overflow"))?;
        parameters = parameters
            .checked_add(layer_parameters)
            .ok_or_else(|| err(manifest_path, "parameter count overflow"))?;
        multiply_adds = multiply_adds
            .checked_add(
                input
                    .checked_mul(output)
                    .ok_or_else(|| err(manifest_path, "multiply-add count overflow"))?,
            )
            .ok_or_else(|| err(manifest_path, "multiply-add count overflow"))?;
        used_tensors.insert(weight_tensor.to_owned());
        used_tensors.insert(bias_name.to_owned());
        layers.push(ArtifactLayer {
            input,
            output,
            weights,
            bias,
            activation,
        });
    }
    let obs_norm = match manifest.get("obs_norm") {
        None => return Err(err(manifest_path, "missing obs_norm field")),
        Some(Value::Null) => None,
        Some(norm) => {
            let mean = number_array(norm, "mean", manifest_path)?;
            let std = number_array(norm, "std", manifest_path)?;
            if mean.len() != layers[0].input || std.len() != layers[0].input {
                return Err(err(
                    manifest_path,
                    "obs_norm mean/std must match the network input",
                ));
            }
            if std.iter().any(|v| *v <= 0.0) {
                return Err(err(manifest_path, "obs_norm std values must be positive"));
            }
            let clip =
                match norm.get("clip") {
                    None | Some(Value::Null) => None,
                    Some(value) => Some(value.as_f64().ok_or_else(|| {
                        err(manifest_path, "obs_norm.clip must be a number or null")
                    })? as f32),
                };
            if clip.is_some_and(|v| !v.is_finite() || v <= 0.0) {
                return Err(err(
                    manifest_path,
                    "obs_norm clip must be a positive finite number",
                ));
            }
            let scale = std.iter().map(|value| 1.0 / value).collect::<Vec<_>>();
            if scale.iter().any(|value| !value.is_finite()) {
                return Err(err(manifest_path, "obs_norm std reciprocal is not finite"));
            }
            Some(ArtifactObsNorm { mean, scale, clip })
        }
    };
    if tensors.names().any(|name| !used_tensors.contains(name)) {
        return Err(err(&weights_path, "contains unreferenced tensors"));
    }
    let action_rule = string(&manifest, "action_rule", manifest_path)?.to_owned();
    if !matches!(action_rule.as_str(), "argmax" | "tanh_mean") {
        return Err(err(
            manifest_path,
            format!("unsupported action_rule {action_rule:?}"),
        ));
    }
    // `tanh_mean` reads Oniro's `[mean | log_std]` head, so the output width is even.
    if action_rule == "tanh_mean" && previous_output.is_none_or(|n| n % 2 != 0) {
        return Err(err(
            manifest_path,
            "tanh_mean needs an even [mean | log_std] output width",
        ));
    }
    let provenance = manifest
        .get("provenance")
        .ok_or_else(|| err(manifest_path, "missing provenance object"))?;
    if !provenance.is_object() {
        return Err(err(manifest_path, "provenance must be an object"));
    }
    for required in [
        "oniro_commit",
        "gymnasium_commit",
        "report_sha256",
        "held_out_return",
        "eval_seeds",
        "solve_bar",
    ] {
        if !provenance
            .as_object()
            .is_some_and(|object| object.contains_key(required))
        {
            return Err(err(
                manifest_path,
                format!("missing provenance field {required:?}"),
            ));
        }
    }
    let oniro_commit = match provenance.get("oniro_commit") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_str()
                .ok_or_else(|| {
                    err(
                        manifest_path,
                        "provenance.oniro_commit must be a string or null",
                    )
                })?
                .to_owned(),
        ),
    };
    let gymnasium_commit = nullable_string(provenance, "gymnasium_commit", manifest_path)?;
    let report_sha256 = nullable_string(provenance, "report_sha256", manifest_path)?;
    if report_sha256.as_deref().is_some_and(|digest| {
        digest.len() != 64 || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
    }) {
        return Err(err(
            manifest_path,
            "provenance.report_sha256 must be a 64-character SHA-256 digest or null",
        ));
    }
    let held_out_return = number(provenance, "held_out_return", manifest_path)?;
    let eval_seeds = provenance
        .get("eval_seeds")
        .and_then(Value::as_array)
        .ok_or_else(|| err(manifest_path, "provenance.eval_seeds must be an array"))?
        .iter()
        .map(|v| {
            v.as_u64().ok_or_else(|| {
                err(
                    manifest_path,
                    "eval_seeds values must be nonnegative integers",
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let solve_bar = number(provenance, "solve_bar", manifest_path)?;
    let note = provenance
        .get("note")
        .and_then(Value::as_str)
        .ok_or_else(|| err(manifest_path, "provenance.note must be a string"))?
        .to_owned();
    let cost = manifest
        .get("cost")
        .ok_or_else(|| err(manifest_path, "missing cost object"))?;
    let declared_parameters = count(cost, "parameters", manifest_path)?;
    let declared_multiply_adds = count(cost, "multiply_adds", manifest_path)?;
    let declared_bytes = count(cost, "bytes", manifest_path)?;
    let tensor_bytes = tensors
        .tensors
        .values()
        .try_fold(0usize, |sum, (_, start, end)| sum.checked_add(end - start))
        .ok_or_else(|| err(manifest_path, "tensor byte count overflow"))?;
    if declared_parameters != parameters
        || declared_multiply_adds != multiply_adds
        || declared_bytes != tensor_bytes
    {
        return Err(err(
            manifest_path,
            format!(
                "cost mismatch: declared ({declared_parameters}, {declared_multiply_adds}, {declared_bytes}), computed ({parameters}, {multiply_adds}, {tensor_bytes})"
            ),
        ));
    }
    let info_json = serde_json::to_string(&manifest).map_err(|e| err(manifest_path, e))?;
    Ok(ArtifactPolicy {
        env_id,
        family,
        weights_sha256,
        layers,
        obs_norm,
        action_rule,
        oniro_commit,
        gymnasium_commit,
        report_sha256,
        held_out_return,
        eval_seeds,
        solve_bar,
        note,
        parameters,
        multiply_adds,
        bytes: tensor_bytes,
        info_json,
    })
}

fn number_array(value: &Value, key: &str, path: &Path) -> Result<Vec<f32>, String> {
    value
        .get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| err(path, format!("obs_norm.{key} must be an array")))?
        .iter()
        .map(|value| {
            value
                .as_f64()
                .filter(|n| n.is_finite())
                .map(|n| n as f32)
                .filter(|n| n.is_finite())
                .ok_or_else(|| {
                    err(
                        path,
                        format!("obs_norm.{key} values must be finite numbers"),
                    )
                })
        })
        .collect()
}

fn nullable_string(value: &Value, key: &str, path: &Path) -> Result<Option<String>, String> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| err(path, format!("provenance.{key} must be a string or null"))),
    }
}

/// Discover manifest files in deterministic order; an absent or empty policies directory is valid.
pub fn policy_manifests(directory: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = match std::fs::read_dir(directory) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(err(directory, error)),
    };
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| err(directory, e))?;
        let path = entry.path();
        if path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.ends_with(".policy.json"))
        {
            paths.push(path);
        }
    }
    paths.sort();
    Ok(paths)
}
