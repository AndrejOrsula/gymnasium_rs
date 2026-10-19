//! Validation and decoding for the site's small, checked-in policy artifacts.
//!
//! Each `policies/<name>.policy.json` is an `oniro.policy/*-draft` manifest written by
//! `oniro export-policy`; Oniro's `policy_export.rs` owns the format, so update this reader when
//! it settles. Version 0 uses identity inputs, version 1 handles Flappy pixels, and version 2
//! handles Taxi's one-hot state index. `build.rs` checks the adjacent weights' SHA-256, tensor
//! names and shapes, chained layer widths, activations, action rule, normalization vectors and
//! declared costs, then embeds the numbers; no artifact is fetched at runtime and an empty
//! directory ships no policies.
//! Manifests are public build inputs: keep provenance factual and free of local paths,
//! credentials and machine data.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub(crate) struct ArtifactLayer {
    pub input: usize,
    pub output: usize,
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
    pub activation: String,
}

#[derive(Clone, Debug)]
pub(crate) struct ArtifactObsNorm {
    pub mean: Vec<f32>,
    pub scale: Vec<f32>,
    pub clip: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArtifactPreprocessing {
    Identity,
    FlappyPixelsV1,
    TaxiOneHotV1,
}

#[derive(Clone, Debug)]
pub(crate) struct ArtifactPolicy {
    pub env_id: String,
    /// The validated adjacent `<name>.safetensors` file.
    pub weights_path: PathBuf,
    pub preprocessing: ArtifactPreprocessing,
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

pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
    const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in &digest {
        let byte = usize::from(*byte);
        hex.push(char::from(HEX_DIGITS[byte >> 4]));
        hex.push(char::from(HEX_DIGITS[byte & 0x0f]));
    }
    hex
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
#[expect(
    clippy::too_many_lines,
    reason = "one linear validation pass over the manifest"
)]
pub(crate) fn validate_policy(manifest_path: &Path) -> Result<ArtifactPolicy, String> {
    let raw = std::fs::read(manifest_path).map_err(|e| err(manifest_path, e))?;
    let manifest: Value = serde_json::from_slice(&raw).map_err(|e| err(manifest_path, e))?;
    let schema = string(&manifest, "schema", manifest_path)?;
    let env_id = string(&manifest, "env_id", manifest_path)?.to_owned();
    let preprocessing = match schema {
        "oniro.policy/0-draft" => {
            if manifest
                .get("preprocessing")
                .is_some_and(|value| !value.is_null())
            {
                return Err(err(
                    manifest_path,
                    "oniro.policy/0-draft does not support preprocessing metadata",
                ));
            }
            if env_id == "rs/classic_control/flappy" {
                return Err(err(
                    manifest_path,
                    "Flappy policies require oniro.policy/1-draft preprocessing metadata",
                ));
            }
            ArtifactPreprocessing::Identity
        }
        "oniro.policy/1-draft" => {
            if env_id != "rs/classic_control/flappy" {
                return Err(err(
                    manifest_path,
                    "oniro.policy/1-draft preprocessing is only supported for Flappy",
                ));
            }
            let metadata = manifest
                .get("preprocessing")
                .and_then(Value::as_object)
                .ok_or_else(|| err(manifest_path, "missing preprocessing object"))?;
            if metadata.get("id").and_then(Value::as_str) != Some("gymnasium.flappy_pixels_v1")
                || metadata.get("raw_input").and_then(Value::as_u64) != Some(256)
                || metadata.get("model_input").and_then(Value::as_u64) != Some(6)
            {
                return Err(err(
                    manifest_path,
                    "unsupported Flappy preprocessing metadata; expected gymnasium.flappy_pixels_v1 with raw_input 256 and model_input 6",
                ));
            }
            ArtifactPreprocessing::FlappyPixelsV1
        }
        "oniro.policy/2-draft" => {
            if env_id != "rs/toy_text/taxi" {
                return Err(err(
                    manifest_path,
                    "oniro.policy/2-draft preprocessing is only supported for Taxi",
                ));
            }
            let metadata = manifest
                .get("preprocessing")
                .and_then(Value::as_object)
                .ok_or_else(|| err(manifest_path, "missing preprocessing object"))?;
            if metadata.get("id").and_then(Value::as_str) != Some("gymnasium.taxi_one_hot_v1")
                || metadata.get("raw_input").and_then(Value::as_u64) != Some(4)
                || metadata.get("model_input").and_then(Value::as_u64) != Some(500)
            {
                return Err(err(
                    manifest_path,
                    "unsupported Taxi preprocessing metadata; expected gymnasium.taxi_one_hot_v1 with raw_input 4 and model_input 500",
                ));
            }
            ArtifactPreprocessing::TaxiOneHotV1
        }
        _ => return Err(err(manifest_path, "unsupported schema")),
    };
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
    let actual_hash = sha256_hex(&weights_bytes);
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
    match preprocessing {
        ArtifactPreprocessing::Identity => {}
        ArtifactPreprocessing::FlappyPixelsV1 => {
            if layers[0].input != 6 || previous_output != Some(2) || action_rule != "argmax" {
                return Err(err(
                    manifest_path,
                    "Flappy preprocessing requires a 6-input, 2-output argmax policy",
                ));
            }
        }
        #[expect(
            clippy::float_cmp,
            reason = "The Taxi artifact contract requires exact identity entries and zero biases."
        )]
        ArtifactPreprocessing::TaxiOneHotV1 => {
            if layers.len() != 2
                || layers[0].input != 500
                || layers[0].output != 6
                || layers[1].input != 6
                || layers[1].output != 6
                || layers.iter().any(|layer| layer.activation != "none")
                || layers[1]
                    .weights
                    .iter()
                    .enumerate()
                    .any(|(index, value)| *value != if index / 6 == index % 6 { 1.0 } else { 0.0 })
                || layers
                    .iter()
                    .any(|layer| layer.bias.iter().any(|value| *value != 0.0))
                || obs_norm.is_some()
                || action_rule != "argmax"
                || family != "q_learning"
            {
                return Err(err(
                    manifest_path,
                    "Taxi preprocessing requires the q_learning 500→6 Q-table followed by a 6×6 identity layer, zero biases, no normalization, and argmax",
                ));
            }
        }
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
    if eval_seeds
        .iter()
        .copied()
        .collect::<std::collections::BTreeSet<_>>()
        .len()
        != eval_seeds.len()
    {
        return Err(err(
            manifest_path,
            "provenance.eval_seeds values must be unique",
        ));
    }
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
    let mut info = manifest.clone();
    let info_object = info
        .as_object_mut()
        .ok_or_else(|| err(manifest_path, "manifest must be an object"))?;
    info_object.insert(
        "evaluation_seed_strings".to_owned(),
        Value::Array(
            eval_seeds
                .iter()
                .map(|seed| Value::String(seed.to_string()))
                .collect(),
        ),
    );
    let info_json = serde_json::to_string(&info).map_err(|e| err(manifest_path, e))?;
    Ok(ArtifactPolicy {
        env_id,
        weights_path,
        preprocessing,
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
pub(crate) fn policy_manifests(directory: &Path) -> Result<Vec<PathBuf>, String> {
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

#[cfg(test)]
mod tests {
    use super::{ArtifactPreprocessing, sha256_hex, validate_policy};
    use serde_json::Value;
    use std::path::Path;

    #[test]
    fn sha256_hex_encodes_digest_as_lowercase_hex() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    fn taxi_fixture(directory: &Path) -> std::path::PathBuf {
        let tensors = [
            ("layer0.bias", vec![6], vec![0.0_f32; 6]),
            ("layer0.weight", vec![500, 6], vec![-1.0_f32; 500 * 6]),
            ("layer1.bias", vec![6], vec![0.0_f32; 6]),
            (
                "layer1.weight",
                vec![6, 6],
                (0..6 * 6)
                    .map(|index| if index / 6 == index % 6 { 1.0 } else { 0.0 })
                    .collect(),
            ),
        ];
        let mut offset = 0_usize;
        let mut descriptors = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, values) in &tensors {
            let end = offset + values.len() * 4;
            descriptors.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": "F32",
                    "shape": shape,
                    "data_offsets": [offset, end]
                }),
            );
            for value in values {
                payload.extend_from_slice(&value.to_le_bytes());
            }
            offset = end;
        }
        let mut header = serde_json::to_vec(&Value::Object(descriptors)).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut safetensors = (header.len() as u64).to_le_bytes().to_vec();
        safetensors.extend_from_slice(&header);
        safetensors.extend_from_slice(&payload);
        let digest = sha256_hex(&safetensors);
        std::fs::write(directory.join("taxi.safetensors"), safetensors).unwrap();
        let manifest = serde_json::json!({
            "schema": "oniro.policy/2-draft",
            "env_id": "rs/toy_text/taxi",
            "family": "q_learning",
            "weights": "taxi.safetensors",
            "weights_sha256": digest,
            "weight_layout": "in_out",
            "preprocessing": {
                "id": "gymnasium.taxi_one_hot_v1",
                "raw_input": 4,
                "model_input": 500
            },
            "layers": [
                {"weight": "layer0.weight", "bias": "layer0.bias", "activation": "none"},
                {"weight": "layer1.weight", "bias": "layer1.bias", "activation": "none"}
            ],
            "obs_norm": null,
            "action_rule": "argmax",
            "provenance": {
                "oniro_commit": null,
                "gymnasium_commit": null,
                "report_sha256": null,
                "held_out_return": 0.0,
                "eval_seeds": [2000, 2001, 2002, 2003, 2004],
                "solve_bar": 0.0,
                "note": "test fixture, not trained"
            },
            "cost": {
                "parameters": 3048,
                "multiply_adds": 3036,
                "bytes": 12192
            }
        });
        let path = directory.join("taxi.policy.json");
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        path
    }

    #[test]
    fn info_json_preserves_large_evaluation_seeds_as_exact_strings() {
        const SEED: u64 = 9_007_199_254_740_993;

        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-seed-string-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::copy(
            source.parent().unwrap().join("cartpole.safetensors"),
            scratch.join("cartpole.safetensors"),
        )
        .unwrap();
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
        manifest["provenance"]["eval_seeds"] = Value::Array(vec![Value::from(SEED)]);
        let manifest_path = scratch.join("cartpole.policy.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let policy = validate_policy(&manifest_path).unwrap();
        assert_eq!(policy.eval_seeds, vec![SEED]);
        let info: Value = serde_json::from_str(&policy.info_json).unwrap();
        assert_eq!(
            info["evaluation_seed_strings"],
            serde_json::json!(["9007199254740993"])
        );
        assert_eq!(info["provenance"]["eval_seeds"][0].as_u64(), Some(SEED));
        std::fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn duplicate_evaluation_seeds_are_rejected_but_empty_list_remains_valid() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-duplicate-seed-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        std::fs::copy(
            source.parent().unwrap().join("cartpole.safetensors"),
            scratch.join("cartpole.safetensors"),
        )
        .unwrap();
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
        manifest["provenance"]["eval_seeds"] = serde_json::json!([17, 17]);
        let manifest_path = scratch.join("cartpole.policy.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let error = validate_policy(&manifest_path).unwrap_err();
        assert!(error.contains("provenance.eval_seeds values must be unique"));

        manifest["provenance"]["eval_seeds"] = serde_json::json!([]);
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        assert_eq!(
            validate_policy(&manifest_path).unwrap().eval_seeds,
            [] as [u64; 0]
        );
        std::fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn taxi_v2_contract_accepts_exact_shape_and_cost() {
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-taxi-v2-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let path = taxi_fixture(&scratch);
        let policy = validate_policy(&path).unwrap();
        assert_eq!(policy.preprocessing, ArtifactPreprocessing::TaxiOneHotV1);
        assert_eq!(policy.family, "q_learning");
        assert_eq!(policy.layers[0].input, 500);
        assert_eq!(policy.layers[0].output, 6);
        assert_eq!(policy.layers[1].input, 6);
        assert_eq!(policy.layers[1].output, 6);
        assert_eq!(
            (policy.parameters, policy.multiply_adds, policy.bytes),
            (3048, 3036, 12_192)
        );
        std::fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn taxi_v2_rejects_unknown_cross_environment_shape_and_cost() {
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-taxi-v2-invalid-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let path = taxi_fixture(&scratch);
        let original = std::fs::read(&path).unwrap();
        for (name, mutate) in [
            ("version", 0),
            ("environment", 1),
            ("preprocessing", 2),
            ("raw-input", 3),
            ("model-input", 4),
            ("cost", 5),
            ("family", 6),
            ("activation", 7),
            ("shape", 8),
        ] {
            let mut manifest: Value = serde_json::from_slice(&original).unwrap();
            match mutate {
                0 => manifest["schema"] = Value::String("oniro.policy/3-draft".into()),
                1 => manifest["env_id"] = Value::String("rs/classic_control/cart_pole".into()),
                2 => manifest["preprocessing"]["id"] = Value::String("unknown".into()),
                3 => manifest["preprocessing"]["raw_input"] = Value::from(3),
                4 => manifest["preprocessing"]["model_input"] = Value::from(499),
                5 => manifest["cost"]["multiply_adds"] = Value::from(3035),
                6 => manifest["family"] = Value::String("ppo".into()),
                7 => manifest["layers"][0]["activation"] = Value::String("relu".into()),
                8 => manifest["layers"][0]["weight"] = Value::String("layer1.weight".into()),
                _ => unreachable!(),
            }
            std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            assert!(
                validate_policy(&path).is_err(),
                "accepted malformed Taxi v2 {name}"
            );
        }
        std::fs::write(&path, original).unwrap();
        std::fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn taxi_v2_rejects_nonzero_bias_even_with_valid_digest() {
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-taxi-v2-bias-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let path = taxi_fixture(&scratch);
        let weights_path = scratch.join("taxi.safetensors");
        let mut weights = std::fs::read(&weights_path).unwrap();
        let header_len = u64::from_le_bytes(weights[..8].try_into().unwrap()) as usize;
        let bias_start = 8 + header_len;
        weights[bias_start..bias_start + 4].copy_from_slice(&0.25_f32.to_le_bytes());
        std::fs::write(&weights_path, &weights).unwrap();
        let mut manifest: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        manifest["weights_sha256"] = Value::String(sha256_hex(&weights));
        std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
        let error = validate_policy(&path).unwrap_err();
        assert!(error.contains("zero biases"));
        std::fs::remove_dir_all(scratch).unwrap();
    }

    #[test]
    fn taxi_v2_rejects_identity_layer_off_diagonal_and_diagonal_corruption() {
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-taxi-v2-identity-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let path = taxi_fixture(&scratch);
        let weights_path = scratch.join("taxi.safetensors");
        let original_weights = std::fs::read(&weights_path).unwrap();
        let header_len = u64::from_le_bytes(original_weights[..8].try_into().unwrap()) as usize;
        let payload_start = 8 + header_len;
        // layer1.weight begins after 6 + 3,000 + 6 preceding F32 values.
        let layer1_start = payload_start + (6 + 500 * 6 + 6) * 4;
        for (index, value) in [(6 + 1, 0.5_f32), (2 * 6 + 2, -1.0_f32)] {
            let mut weights = original_weights.clone();
            weights[layer1_start + index * 4..layer1_start + index * 4 + 4]
                .copy_from_slice(&value.to_le_bytes());
            std::fs::write(&weights_path, &weights).unwrap();
            let mut manifest: Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            manifest["weights_sha256"] = Value::String(sha256_hex(&weights));
            std::fs::write(&path, serde_json::to_vec(&manifest).unwrap()).unwrap();
            let error = validate_policy(&path).unwrap_err();
            assert!(error.contains("identity layer"));
        }
        std::fs::remove_dir_all(scratch).unwrap();
    }
}
