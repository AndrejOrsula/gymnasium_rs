//! Small, dependency-free actor inference for the policies embedded in the web demo.
//!
//! The build script validates artifacts and writes plain Rust constants to `OUT_DIR`. This
//! module only evaluates those constants; it has no runtime file, JSON, or tensor dependency.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "the format allows `tanh` layers; no shipped policy has one yet"
)]
pub(crate) enum Activation {
    Relu,
    Tanh,
    None,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActionRule {
    /// Choose the lowest output index with the greatest score.
    Argmax,
    /// Apply tanh to each continuous output; the caller maps `[-1, 1]` to action bounds.
    TanhMean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Preprocessing {
    Identity,
    FlappyPixelsV1,
    TaxiOneHotV1,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct DenseLayer {
    pub(crate) input: usize,
    pub(crate) output: usize,
    /// Burn's `[input, output]` layout, contiguous by output column.
    pub(crate) weights: &'static [f32],
    pub(crate) bias: &'static [f32],
    pub(crate) activation: Activation,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct ObsNorm {
    pub(crate) mean: &'static [f32],
    pub(crate) scale: &'static [f32],
    pub(crate) clip: Option<f32>,
}

#[derive(Clone, Copy, Debug)]
#[allow(
    dead_code,
    reason = "generated provenance and cost fields feed the static browser metadata JSON"
)]
pub(crate) struct PretrainedPolicy {
    pub(crate) short_name: &'static str,
    pub(crate) env_id: &'static str,
    pub(crate) family: &'static str,
    pub(crate) preprocessing: Preprocessing,
    pub(crate) layers: &'static [DenseLayer],
    pub(crate) obs_norm: Option<ObsNorm>,
    pub(crate) action_rule: ActionRule,
    pub(crate) oniro_commit: Option<&'static str>,
    pub(crate) gymnasium_commit: Option<&'static str>,
    pub(crate) report_sha256: Option<&'static str>,
    pub(crate) held_out_return: f64,
    pub(crate) eval_seeds: &'static [u64],
    pub(crate) solve_bar: f64,
    pub(crate) note: &'static str,
    pub(crate) parameter_count: usize,
    pub(crate) multiply_adds: usize,
    pub(crate) bytes: usize,
    pub(crate) sha256: &'static str,
    pub(crate) info_json: &'static str,
}

impl PretrainedPolicy {
    /// Number of values accepted from the environment before feature extraction.
    #[must_use]
    pub(crate) fn raw_input_dim(&self) -> usize {
        match self.preprocessing {
            Preprocessing::Identity => self.feature_input_dim(),
            Preprocessing::FlappyPixelsV1 => 256,
            Preprocessing::TaxiOneHotV1 => 4,
        }
    }

    /// Number of values consumed by dense inference after preprocessing.
    #[must_use]
    pub(crate) fn feature_input_dim(&self) -> usize {
        self.layers.first().map_or(0, |layer| layer.input)
    }

    /// Required length of reusable activation storage. Each lane reuses the same two buffers.
    #[must_use]
    pub(crate) fn scratch_len(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.output)
            .max()
            .unwrap_or(0)
            .saturating_mul(2)
    }

    /// Number of values in the action output buffer.
    #[must_use]
    pub(crate) fn action_dim(&self) -> usize {
        match self.action_rule {
            ActionRule::Argmax => 1,
            // Oniro's `TanhGaussianPolicy` emits `[mean | log_std]`; only the mean acts.
            ActionRule::TanhMean => self.layers.last().map_or(0, |layer| layer.output / 2),
        }
    }

    /// Static provenance and cost metadata, encoded as JSON during the build.
    #[must_use]
    pub(crate) fn info_json(&self) -> &'static str {
        self.info_json
    }

    /// Evaluate one observation without allocating. `scratch` and `action` must have the lengths
    /// returned by [`scratch_len`](Self::scratch_len) and [`action_dim`](Self::action_dim).
    /// Returns `false` for incompatible dimensions or non-finite inputs/results.
    #[must_use = "false means the observation or output was refused"]
    #[expect(
        clippy::too_many_lines,
        reason = "one forward pass over every supported layer and preprocessing kind"
    )]
    pub(crate) fn act(&self, observation: &[f32], scratch: &mut [f32], action: &mut [f32]) -> bool {
        let Some(first) = self.layers.first() else {
            return false;
        };
        let taxi_state = if self.preprocessing == Preprocessing::TaxiOneHotV1 {
            if observation.len() != 4 {
                return false;
            }
            match gymnasium::envs::taxi_state_index(observation) {
                Ok(state) if state < gymnasium::envs::TAXI_STATE_COUNT => Some(state),
                Err(_) | Ok(_) => return false,
            }
        } else {
            None
        };
        if observation.len() != if taxi_state.is_some() { 4 } else { first.input }
            || scratch.len() < self.scratch_len()
            || action.len() != self.action_dim()
            || observation.iter().any(|value| !value.is_finite())
        {
            return false;
        }
        if let Some(norm) = self.obs_norm
            && (norm.mean.len() != observation.len()
                || norm.scale.len() != observation.len()
                || norm.mean.iter().any(|value| !value.is_finite())
                || norm.scale.iter().any(|value| !value.is_finite())
                || norm
                    .clip
                    .is_some_and(|clip| !(clip.is_finite() && clip > 0.0)))
        {
            return false;
        }

        let width = scratch.len() / 2;
        let (left, right) = scratch.split_at_mut(width);
        let mut current_slot = None;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            if layer.input
                != if layer_index == 0 {
                    taxi_state.map_or(observation.len(), |_| gymnasium::envs::TAXI_STATE_COUNT)
                } else {
                    self.layers[layer_index - 1].output
                }
                || layer.weights.len() != layer.input.saturating_mul(layer.output)
                || layer.bias.len() != layer.output
                || layer.output > width
            {
                return false;
            }
            let (target, target_slot, source_values) = match current_slot {
                None => (&mut *left, 0, None),
                Some(0) => (
                    &mut *right,
                    1,
                    Some(&left[..self.layers[layer_index - 1].output]),
                ),
                Some(_) => (
                    &mut *left,
                    0,
                    Some(&right[..self.layers[layer_index - 1].output]),
                ),
            };

            for (out, target_value) in target.iter_mut().take(layer.output).enumerate() {
                let mut value = layer.bias[out];
                if layer_index == 0
                    && let Some(state) = taxi_state
                {
                    value += layer.weights[state * layer.output + out];
                } else {
                    for input in 0..layer.input {
                        let mut sample = match source_values {
                            Some(values) => values[input],
                            None => observation[input],
                        };
                        if layer_index == 0
                            && let Some(norm) = self.obs_norm
                        {
                            sample = (sample - norm.mean[input]) * norm.scale[input];
                            if let Some(clip) = norm.clip {
                                sample = sample.clamp(-clip, clip);
                            }
                        }
                        value += sample * layer.weights[input * layer.output + out];
                    }
                }
                // Check before activating: ReLU would turn a NaN preactivation into zero.
                if !value.is_finite() {
                    return false;
                }
                *target_value = activate(value, layer.activation);
            }
            if target[..layer.output]
                .iter()
                .any(|value| !value.is_finite())
            {
                return false;
            }
            current_slot = Some(target_slot);
        }

        let output_layer = self.layers.last().expect("non-empty layers checked above");
        let values = if current_slot == Some(0) {
            &left[..output_layer.output]
        } else {
            &right[..output_layer.output]
        };
        match self.action_rule {
            ActionRule::Argmax => {
                if values.is_empty() {
                    return false;
                }
                let mut best = 0;
                for index in 1..values.len() {
                    if values[index] > values[best] {
                        best = index;
                    }
                }
                action[0] = best as f32;
            }
            ActionRule::TanhMean => {
                if values.len() != 2 * action.len() {
                    return false;
                }
                for (dst, value) in action.iter_mut().zip(values) {
                    *dst = value.tanh();
                }
            }
        }
        action.iter().all(|value| value.is_finite())
    }
}

fn activate(value: f32, activation: Activation) -> f32 {
    match activation {
        Activation::Relu => value.max(0.0),
        Activation::Tanh => value.tanh(),
        Activation::None => value,
    }
}

include!(concat!(env!("OUT_DIR"), "/pretrained_generated.rs"));

/// Look up the shipped actor by the web catalog's short environment name.
#[must_use]
pub(crate) fn for_env(short_name: &str) -> Option<&'static PretrainedPolicy> {
    SHIPPED
        .iter()
        .find(|policy| policy.short_name == short_name)
}

#[cfg(test)]
#[path = "pretrained/artifact.rs"]
#[expect(
    dead_code,
    reason = "`policy_manifests` is build-script-only; the validator is shared here"
)]
mod artifact_validation;

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "producer outputs and exact arithmetic must reproduce bit for bit"
)]
mod tests {
    use super::{
        ActionRule, Activation, DenseLayer, ObsNorm, Preprocessing, PretrainedPolicy,
        artifact_validation,
    };
    use std::collections::BTreeSet;
    use std::path::Path;

    type Mutation = (&'static str, fn(&mut serde_json::Value));

    static LAYERS: [DenseLayer; 2] = [
        DenseLayer {
            input: 2,
            output: 2,
            // x·W with Burn's [input, output] layout.
            weights: &[1.0, -1.0, 0.5, 2.0],
            bias: &[0.0, 0.0],
            activation: Activation::Relu,
        },
        DenseLayer {
            input: 2,
            output: 2,
            weights: &[1.0, 0.0, 0.0, 1.0],
            bias: &[0.0, 0.0],
            activation: Activation::None,
        },
    ];

    fn sample_policy(norm: Option<ObsNorm>, rule: ActionRule) -> PretrainedPolicy {
        PretrainedPolicy {
            short_name: "unit",
            env_id: "unit",
            family: "fixture",
            preprocessing: Preprocessing::Identity,
            layers: &LAYERS,
            obs_norm: norm,
            action_rule: rule,
            oniro_commit: None,
            gymnasium_commit: None,
            report_sha256: None,
            held_out_return: 1.0,
            eval_seeds: &[1000],
            solve_bar: 1.0,
            note: "unit fixture",
            parameter_count: 0,
            multiply_adds: 0,
            bytes: 0,
            sha256: "",
            info_json: "{}",
        }
    }

    #[test]
    fn forward_uses_burn_weight_layout_and_relu() {
        let policy = sample_policy(None, ActionRule::Argmax);
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(policy.act(&[2.0, 1.0], &mut scratch, &mut action));
        // Hidden values [2.5, 0], final scores [2.5, 0].
        assert_eq!(action, [0.0]);
    }

    #[test]
    fn normalization_applies_scale_then_clips() {
        let policy = sample_policy(
            Some(ObsNorm {
                mean: &[1.0, 1.0],
                scale: &[2.0, 2.0],
                clip: Some(1.0),
            }),
            ActionRule::Argmax,
        );
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(policy.act(&[4.0, 0.0], &mut scratch, &mut action));
        // Clipped normalized observation [1, -1] yields [1, 0] after the hidden ReLU.
        assert_eq!(action, [0.0]);
    }

    #[test]
    fn continuous_rule_squashes_the_mean_half() {
        // Outputs are `[mean | log_std]` = [2.5, 0]; only the mean becomes the action.
        let policy = sample_policy(None, ActionRule::TanhMean);
        assert_eq!(policy.action_dim(), 1);
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(policy.act(&[2.0, 1.0], &mut scratch, &mut action));
        assert!((action[0] - 2.5_f32.tanh()).abs() < 1e-6);
    }

    #[test]
    fn nan_preactivation_is_refused_before_relu() {
        // inf + -inf: finite inputs and weights whose products overflow in opposite directions.
        static OVERFLOW: [DenseLayer; 1] = [DenseLayer {
            input: 2,
            output: 2,
            weights: &[2.0, 0.0, -2.0, 0.0],
            bias: &[0.0, 0.0],
            activation: Activation::Relu,
        }];
        let policy = PretrainedPolicy {
            layers: &OVERFLOW,
            ..sample_policy(None, ActionRule::Argmax)
        };
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(!policy.act(&[f32::MAX, f32::MAX], &mut scratch, &mut action));
    }

    #[test]
    fn tanh_layer_activation_matches_hand_computed_forward_value() {
        static TANH_LAYER: [DenseLayer; 1] = [DenseLayer {
            input: 1,
            output: 2,
            weights: &[1.0, 0.0],
            bias: &[0.0, 0.0],
            activation: Activation::Tanh,
        }];
        let policy = PretrainedPolicy {
            short_name: "tanh",
            env_id: "tanh",
            family: "fixture",
            preprocessing: Preprocessing::Identity,
            layers: &TANH_LAYER,
            obs_norm: None,
            action_rule: ActionRule::TanhMean,
            oniro_commit: None,
            gymnasium_commit: None,
            report_sha256: None,
            held_out_return: 1.0,
            eval_seeds: &[],
            solve_bar: 1.0,
            note: "unit fixture",
            parameter_count: 4,
            multiply_adds: 2,
            bytes: 16,
            sha256: "",
            info_json: "{}",
        };
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(policy.act(&[0.5], &mut scratch, &mut action));
        let expected = 0.5_f32.tanh().tanh();
        assert!((action[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn bad_dimensions_and_nonfinite_observations_are_refused() {
        let policy = sample_policy(None, ActionRule::Argmax);
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = [0.0];
        assert!(!policy.act(&[0.0], &mut scratch, &mut action));
        assert!(!policy.act(&[f32::NAN, 0.0], &mut scratch, &mut action));
        assert!(!policy.act(&[0.0, 0.0], &mut scratch[..1], &mut action));
        assert!(!policy.act(&[0.0, 0.0], &mut scratch, &mut [0.0; 2]));
    }

    #[test]
    fn checked_in_fixture_loads_with_expected_digest_schema_and_cost() {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let policy = artifact_validation::validate_policy(&manifest).unwrap();
        assert_eq!(policy.env_id, "rs/classic_control/cart_pole");
        assert_eq!(policy.family, "fixture");
        assert_eq!(policy.oniro_commit, None);
        assert_eq!(policy.gymnasium_commit, None);
        assert_eq!(policy.report_sha256, None);
        assert_eq!(
            policy.weights_sha256,
            "af0407e35f63fd87ca44899110ab4d68a8185fb5ba48c1d940b26cc0e29659f7"
        );
        assert_eq!(policy.action_rule, "argmax");
        assert_eq!(policy.layers.len(), 2);
        assert_eq!(
            (policy.parameters, policy.multiply_adds, policy.bytes),
            (16, 12, 64)
        );
        assert_eq!(policy.eval_seeds, (1000..1010).collect::<Vec<_>>());
        assert_eq!(policy.note, "hand-constructed test fixture, not trained");
    }

    #[test]
    fn checked_in_fixture_rejects_bad_hash_shape_cost_and_schema() {
        fn bad_hash(manifest: &mut serde_json::Value) {
            manifest["weights_sha256"] = serde_json::Value::String("0".repeat(64));
        }
        fn bad_shape(manifest: &mut serde_json::Value) {
            manifest["layers"][1]["weight"] = serde_json::Value::String("layer0.weight".into());
        }
        fn bad_cost(manifest: &mut serde_json::Value) {
            manifest["cost"]["parameters"] = serde_json::Value::from(15);
        }
        fn bad_schema(manifest: &mut serde_json::Value) {
            manifest["schema"] = serde_json::Value::String("oniro.policy/unsupported".into());
        }

        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let cases: [Mutation; 4] = [
            ("hash", bad_hash),
            ("shape", bad_shape),
            ("cost", bad_cost),
            ("schema", bad_schema),
        ];
        for (name, mutate) in cases {
            let scratch = std::env::temp_dir().join(format!(
                "gymnasium-web-policy-test-{}-{name}-{}",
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
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
            mutate(&mut manifest);
            let malformed = scratch.join("cartpole.policy.json");
            std::fs::write(&malformed, serde_json::to_vec(&manifest).unwrap()).unwrap();
            assert!(
                artifact_validation::validate_policy(&malformed).is_err(),
                "mutated {name} fixture was accepted"
            );
            std::fs::remove_dir_all(scratch).unwrap();
        }
    }

    #[test]
    fn legacy_and_flappy_preprocessing_contracts_are_enforced() {
        fn flappy_v0(manifest: &mut serde_json::Value) {
            manifest["env_id"] = serde_json::Value::String("rs/classic_control/flappy".into());
        }
        fn v0_preprocessing(manifest: &mut serde_json::Value) {
            manifest["preprocessing"] = serde_json::json!({
                "id": "gymnasium.flappy_pixels_v1",
                "raw_input": 256,
                "model_input": 6
            });
        }
        fn v1_missing_metadata(manifest: &mut serde_json::Value) {
            manifest["schema"] = serde_json::Value::String("oniro.policy/1-draft".into());
            manifest["env_id"] = serde_json::Value::String("rs/classic_control/flappy".into());
        }
        fn v1_bad_id(manifest: &mut serde_json::Value) {
            v1_valid_metadata(manifest);
            manifest["preprocessing"]["id"] = serde_json::Value::String("unknown".into());
        }
        fn v1_bad_raw_dim(manifest: &mut serde_json::Value) {
            v1_valid_metadata(manifest);
            manifest["preprocessing"]["raw_input"] = serde_json::Value::from(255);
        }
        fn v1_bad_model_dim(manifest: &mut serde_json::Value) {
            v1_valid_metadata(manifest);
            manifest["preprocessing"]["model_input"] = serde_json::Value::from(5);
        }
        fn v1_wrong_environment(manifest: &mut serde_json::Value) {
            v1_valid_metadata(manifest);
            manifest["env_id"] = serde_json::Value::String("rs/classic_control/cart_pole".into());
        }
        fn v1_wrong_layer_dimensions(manifest: &mut serde_json::Value) {
            v1_valid_metadata(manifest);
        }
        fn v1_valid_metadata(manifest: &mut serde_json::Value) {
            manifest["schema"] = serde_json::Value::String("oniro.policy/1-draft".into());
            manifest["env_id"] = serde_json::Value::String("rs/classic_control/flappy".into());
            manifest["preprocessing"] = serde_json::json!({
                "id": "gymnasium.flappy_pixels_v1",
                "raw_input": 256,
                "model_input": 6
            });
        }

        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let cases: [Mutation; 8] = [
            ("flappy-v0", flappy_v0),
            ("v0-preprocessing", v0_preprocessing),
            ("v1-missing", v1_missing_metadata),
            ("v1-id", v1_bad_id),
            ("v1-raw-dim", v1_bad_raw_dim),
            ("v1-model-dim", v1_bad_model_dim),
            ("v1-environment", v1_wrong_environment),
            ("v1-layer-dimensions", v1_wrong_layer_dimensions),
        ];
        for (name, mutate) in cases {
            let scratch = std::env::temp_dir().join(format!(
                "gymnasium-web-preprocessing-test-{}-{name}-{}",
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
            let mut manifest: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&source).unwrap()).unwrap();
            mutate(&mut manifest);
            let malformed = scratch.join("cartpole.policy.json");
            std::fs::write(&malformed, serde_json::to_vec(&manifest).unwrap()).unwrap();
            assert!(
                artifact_validation::validate_policy(&malformed).is_err(),
                "mutated {name} fixture was accepted"
            );
            std::fs::remove_dir_all(scratch).unwrap();
        }
    }

    #[test]
    fn valid_flappy_v1_metadata_loads_with_raw_and_feature_dimensions() {
        let scratch = std::env::temp_dir().join(format!(
            "gymnasium-web-preprocessing-valid-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&scratch).unwrap();
        let weights_path = scratch.join("flappy.safetensors");
        let header = serde_json::json!({
            "layer.weight": {"dtype": "F32", "shape": [6, 2], "data_offsets": [0, 48]},
            "layer.bias": {"dtype": "F32", "shape": [2], "data_offsets": [48, 56]}
        });
        let header = serde_json::to_vec(&header).unwrap();
        let mut weights = Vec::with_capacity(8 + header.len() + 56);
        weights.extend_from_slice(&(header.len() as u64).to_le_bytes());
        weights.extend_from_slice(&header);
        weights.extend(std::iter::repeat_n(0_u8, 56));
        std::fs::write(&weights_path, &weights).unwrap();

        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/policies/cartpole.policy.json");
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(source).unwrap()).unwrap();
        manifest["schema"] = serde_json::Value::String("oniro.policy/1-draft".into());
        manifest["env_id"] = serde_json::Value::String("rs/classic_control/flappy".into());
        manifest["preprocessing"] = serde_json::json!({
            "id": "gymnasium.flappy_pixels_v1",
            "raw_input": 256,
            "model_input": 6
        });
        manifest["weights"] = serde_json::Value::String("flappy.safetensors".into());
        manifest["weights_sha256"] =
            serde_json::Value::String(artifact_validation::sha256_hex(&weights));
        manifest["layers"] = serde_json::json!([{
            "weight": "layer.weight",
            "bias": "layer.bias",
            "activation": "none"
        }]);
        manifest["cost"] = serde_json::json!({
            "parameters": 14,
            "multiply_adds": 12,
            "bytes": 56
        });
        let manifest_path = scratch.join("flappy.policy.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest).unwrap()).unwrap();

        let loaded = artifact_validation::validate_policy(&manifest_path).unwrap();
        assert_eq!(
            loaded.preprocessing,
            artifact_validation::ArtifactPreprocessing::FlappyPixelsV1
        );
        assert_eq!(loaded.env_id, "rs/classic_control/flappy");
        assert_eq!((loaded.layers[0].input, loaded.layers[0].output), (6, 2));
        assert_eq!(
            (loaded.parameters, loaded.multiply_adds, loaded.bytes),
            (14, 12, 56)
        );
        let runtime = load_policy(&manifest_path, "flappy");
        assert_eq!(runtime.preprocessing, Preprocessing::FlappyPixelsV1);
        assert_eq!(runtime.raw_input_dim(), 256);
        assert_eq!(runtime.feature_input_dim(), 6);
        let mut scratch_buffer = vec![0.0; runtime.scratch_len()];
        let mut action = [0.0];
        assert!(runtime.act(&[0.0; 6], &mut scratch_buffer, &mut action));
        assert!(!runtime.act(&[0.0; 256], &mut scratch_buffer, &mut action));
        let info: serde_json::Value = serde_json::from_str(runtime.info_json()).unwrap();
        assert_eq!(info["preprocessing"]["id"], "gymnasium.flappy_pixels_v1");
        assert_eq!(info["preprocessing"]["raw_input"], 256);
        assert_eq!(info["preprocessing"]["model_input"], 6);
        std::fs::remove_dir_all(scratch).unwrap();
    }

    /// Validate an artifact and build the same policy the build script would embed.
    fn load_policy(manifest: &Path, short_name: &'static str) -> PretrainedPolicy {
        fn leak_slice(values: Vec<f32>) -> &'static [f32] {
            Box::leak(values.into_boxed_slice())
        }
        fn leak_str(value: String) -> &'static str {
            Box::leak(value.into_boxed_str())
        }

        let loaded = artifact_validation::validate_policy(manifest).unwrap();
        let layers: Vec<DenseLayer> = loaded
            .layers
            .into_iter()
            .map(|layer| DenseLayer {
                input: layer.input,
                output: layer.output,
                weights: leak_slice(layer.weights),
                bias: leak_slice(layer.bias),
                activation: match layer.activation.as_str() {
                    "relu" => Activation::Relu,
                    "tanh" => Activation::Tanh,
                    "none" => Activation::None,
                    other => panic!("unexpected validated activation {other:?}"),
                },
            })
            .collect();
        let layers = Box::leak(layers.into_boxed_slice());
        let obs_norm = loaded.obs_norm.map(|norm| {
            let mean = leak_slice(norm.mean);
            let scale = leak_slice(norm.scale);
            ObsNorm {
                mean,
                scale,
                clip: norm.clip,
            }
        });
        PretrainedPolicy {
            short_name,
            env_id: leak_str(loaded.env_id),
            family: leak_str(loaded.family),
            preprocessing: match loaded.preprocessing {
                artifact_validation::ArtifactPreprocessing::Identity => Preprocessing::Identity,
                artifact_validation::ArtifactPreprocessing::FlappyPixelsV1 => {
                    Preprocessing::FlappyPixelsV1
                }
                artifact_validation::ArtifactPreprocessing::TaxiOneHotV1 => {
                    Preprocessing::TaxiOneHotV1
                }
            },
            layers,
            obs_norm,
            action_rule: match loaded.action_rule.as_str() {
                "argmax" => ActionRule::Argmax,
                "tanh_mean" => ActionRule::TanhMean,
                other => panic!("unexpected validated action rule {other:?}"),
            },
            oniro_commit: loaded.oniro_commit.map(leak_str),
            gymnasium_commit: loaded.gymnasium_commit.map(leak_str),
            report_sha256: loaded.report_sha256.map(leak_str),
            held_out_return: loaded.held_out_return,
            eval_seeds: Box::leak(loaded.eval_seeds.into_boxed_slice()),
            solve_bar: loaded.solve_bar,
            note: leak_str(loaded.note),
            parameter_count: loaded.parameters,
            multiply_adds: loaded.multiply_adds,
            bytes: loaded.bytes,
            sha256: leak_str(loaded.weights_sha256),
            info_json: leak_str(loaded.info_json),
        }
    }

    /// `tests/fixtures/oniro_policy_export/` copies Oniro `3e11318`'s
    /// `crates/oniro/tests/fixtures/policy_export/` (the JSON gains only a final newline). Its
    /// weights are seeded and untrained, so they check this reader, not shippable policies.
    #[test]
    fn oniro_golden_fixtures_validate_and_reproduce_the_producer_outputs() {
        for name in [
            "dqn",
            "ppo_discrete",
            "reinforce_discrete",
            "sac_continuous",
        ] {
            let directory = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/oniro_policy_export")
                .join(name);
            let policy = load_policy(&directory.join(format!("{name}.policy.json")), "fixture");
            let golden: serde_json::Value =
                serde_json::from_slice(&std::fs::read(directory.join("golden.json")).unwrap())
                    .unwrap();
            let floats = |key: &str| -> Vec<f32> {
                golden[key]
                    .as_array()
                    .unwrap_or_else(|| panic!("{name}: golden {key} is not an array"))
                    .iter()
                    .map(|value| value.as_f64().unwrap() as f32)
                    .collect()
            };
            assert_eq!(policy.sha256, golden["weights_sha256"], "{name} weights");
            assert_eq!(
                [policy.parameter_count, policy.multiply_adds, policy.bytes]
                    .map(serde_json::Value::from),
                [
                    golden["cost"]["parameters"].clone(),
                    golden["cost"]["multiply_adds"].clone(),
                    golden["cost"]["bytes"].clone(),
                ],
                "{name} cost"
            );

            let mut scratch = vec![0.0; policy.scratch_len()];
            let mut action = vec![0.0; policy.action_dim()];
            assert!(policy.act(&floats("observation"), &mut scratch, &mut action));
            // The last layer's values sit in the second half of the scratch buffer after an even
            // number of layers and in the first half after an odd number.
            let half = scratch.len() / 2;
            let start = if policy.layers.len().is_multiple_of(2) {
                half
            } else {
                0
            };
            let actor_output = &scratch[start..start + policy.layers.last().unwrap().output];
            // f32 inference in a different summation order than Burn's; agreement is to rounding.
            let close = |a: f32, b: f32| (a - b).abs() <= 1e-5 * b.abs().max(1.0);
            let expected = floats("actor_output");
            assert_eq!(actor_output.len(), expected.len(), "{name} actor output");
            for (got, want) in actor_output.iter().zip(&expected) {
                assert!(close(*got, *want), "{name} actor output {got} != {want}");
            }
            // Oniro's greedy actions are in the environment's units; this reader emits `[-1, 1]`,
            // which the page maps to the action bounds (`swarm::ActionDomain::map_pretrained`).
            // The continuous fixture is Pendulum, whose torque bounds are symmetric.
            let scale = match policy.action_rule {
                ActionRule::Argmax => 1.0,
                ActionRule::TanhMean => {
                    assert_eq!(policy.env_id, "rs/classic_control/pendulum", "{name} env");
                    gymnasium::envs::classic_control::pendulum_params::PendulumParams::default()
                        .max_torque_f32()
                }
            };
            let expected = floats("greedy_actions");
            assert_eq!(action.len(), expected.len(), "{name} greedy action");
            for (got, want) in action.iter().zip(&expected) {
                match policy.action_rule {
                    ActionRule::Argmax => assert_eq!(got, want, "{name} greedy action"),
                    ActionRule::TanhMean => {
                        let got = got * scale;
                        assert!(close(got, *want), "{name} greedy action {got} != {want}");
                    }
                }
            }
        }
    }

    #[test]
    fn checked_in_cartpole_fixture_solves_its_held_out_seeds() {
        use gymnasium::Env;
        use gymnasium::envs::{CartPoleConfig, CartPoleEnv};

        let policy = load_policy(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/policies/cartpole.policy.json"),
            "cartpole",
        );

        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut output = [0.0];
        let mut returns = Vec::with_capacity(policy.eval_seeds.len());
        for &seed in policy.eval_seeds {
            let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(seed)).unwrap();
            let reset = env.reset().unwrap();
            let mut observation = reset.observation.as_slice().unwrap().to_vec();
            let mut episode_return = 0.0;
            for _ in 0..500 {
                assert!(policy.act(&observation, &mut scratch, &mut output));
                let step = env
                    .step(CartPoleEnv::action(output[0] as usize).unwrap())
                    .unwrap();
                episode_return += step.reward;
                observation = step.observation.as_slice().unwrap().to_vec();
                if step.terminated || step.truncated {
                    break;
                }
            }
            assert!(
                f64::from(episode_return) >= policy.solve_bar,
                "CartPole seed {seed} returned {episode_return}, solve bar {}",
                policy.solve_bar
            );
            returns.push(episode_return);
        }
        let held_out_return = returns.iter().sum::<f32>() / returns.len() as f32;
        assert_eq!(f64::from(held_out_return), policy.held_out_return);
    }

    /// One greedy episode of `policy` in this site's environment from `seed`.
    fn site_episode(policy: &PretrainedPolicy, seed: u64) -> (f64, Option<bool>) {
        let mut swarm = crate::Swarm::new(policy.short_name, 1, seed).unwrap();
        for _ in 0..10_000 {
            swarm.step(&crate::Policy::Pretrained).unwrap();
            if swarm.episodes() > 0 {
                let transition = swarm
                    .last_transition(0)
                    .expect("last transition is retained");
                return (
                    f64::from(
                        swarm
                            .lane_mean_returns()
                            .next()
                            .flatten()
                            .expect("completed episode return is retained"),
                    ),
                    task_completion(policy.short_name, transition),
                );
            }
        }
        panic!(
            "{} seed {seed} did not finish an episode",
            policy.short_name
        );
    }

    /// The per-seed floor of an environment whose bar applies to seed means (for Pendulum,
    /// whose hanging-down starts no controller lifts within the bar); `None` keeps the bar on
    /// every seed.
    fn mean_rule_floor(short_name: &str) -> Option<f64> {
        match short_name {
            "pendulum" => Some(-400.0),
            _ => None,
        }
    }

    fn new_task_mean_bar(short_name: &str) -> Option<f64> {
        match short_name {
            "taxi" => Some(0.0),
            "lander" => Some(90.0),
            "pusher" => Some(-469.3),
            "flappy" => Some(450.0),
            _ => None,
        }
    }

    fn mean(returns: &[f64]) -> f64 {
        returns.iter().sum::<f64>() / returns.len() as f64
    }

    fn assert_shipped_policy_metadata(policy: &PretrainedPolicy, total_bytes: &mut usize) {
        assert!(
            policy.bytes <= 16 * 1024,
            "{} exceeds 16 KiB",
            policy.short_name
        );
        *total_bytes = total_bytes
            .checked_add(policy.bytes)
            .expect("shipped byte count overflow");
        assert!(
            crate::ENVIRONMENTS
                .iter()
                .any(|(short_name, _)| *short_name == policy.short_name),
            "unsupported shipped environment {:?}",
            policy.short_name
        );
        assert!(
            !policy.eval_seeds.is_empty(),
            "{} has no held-out seeds",
            policy.short_name
        );
        if required_completions(policy.short_name, 1).is_some() {
            assert_eq!(
                policy.eval_seeds.len(),
                5,
                "{} must declare five held-out seeds",
                policy.short_name
            );
            assert_eq!(
                policy.eval_seeds.iter().collect::<BTreeSet<_>>().len(),
                5,
                "{} held-out seeds must be unique",
                policy.short_name
            );
            assert!(
                policy
                    .eval_seeds
                    .iter()
                    .all(|seed| !(0..10).contains(seed) && !(1000..1200).contains(seed)),
                "{} held-out seeds overlap gate or reserved audit seeds",
                policy.short_name
            );
        }
    }

    fn assert_episode_returns(
        policy: &PretrainedPolicy,
        floor: Option<f64>,
        bar: f64,
        gate_returns: &[f64],
        held_out_returns: &[f64],
    ) {
        let seed_returns = (0..10)
            .chain(policy.eval_seeds.iter().copied())
            .zip(gate_returns.iter().chain(held_out_returns));
        for (seed, episode_return) in seed_returns {
            if let Some(floor) = floor {
                assert!(
                    *episode_return >= floor,
                    "{} seed {seed} returned {episode_return}, floor {floor}",
                    policy.short_name
                );
            }
        }
        for (name, returns) in [("gate", gate_returns), ("held-out", held_out_returns)] {
            assert!(
                mean(returns) >= bar,
                "{} {name} mean {} below solve bar {bar}: {returns:?}",
                policy.short_name,
                mean(returns)
            );
        }
    }

    fn assert_completion_rate(short_name: &str, label: &str, episodes: &[(f64, Option<bool>)]) {
        let required = required_completions(short_name, episodes.len())
            .expect("completion rule exists for this task");
        let completed = episodes
            .iter()
            .filter(|(_, success)| *success == Some(true))
            .count();
        assert!(
            completed >= required,
            "{short_name} {label} completed {completed}/{} episodes; needs {required}",
            episodes.len()
        );
    }

    fn assert_reserved_audit(policy: &PretrainedPolicy, bar: f64) {
        let audit: Vec<(f64, Option<bool>)> = (1000..1200)
            .map(|seed| site_episode(policy, seed))
            .collect();
        let audit_returns: Vec<f64> = audit.iter().map(|(value, _)| *value).collect();
        assert!(
            mean(&audit_returns) >= bar,
            "{} reserved native audit mean {} below solve bar {bar}",
            policy.short_name,
            mean(&audit_returns)
        );
        assert_completion_rate(policy.short_name, "reserved native audit", &audit);
    }

    /// Completion rules use native task signals. Unknown native info cannot become success.
    fn task_completion(short_name: &str, transition: &crate::Transition) -> Option<bool> {
        match short_name {
            "taxi" => Some(transition.terminated),
            "lander" | "pusher" => Some(transition.success == Some(true)),
            "flappy" => Some(transition.truncated && transition.episode_step == 500),
            _ => None,
        }
    }

    fn required_completions(short_name: &str, episodes: usize) -> Option<usize> {
        let rate = match short_name {
            "taxi" | "lander" => 0.95,
            "pusher" | "flappy" => 0.90,
            _ => return None,
        };
        Some((rate * episodes as f64).ceil() as usize)
    }

    #[test]
    fn new_task_completion_uses_native_flags_and_ceil_rates() {
        let transition = |terminated, truncated, episode_step, success| crate::Transition {
            terminated,
            truncated,
            success,
            episode_step,
            ..crate::Transition::default()
        };
        assert_eq!(
            task_completion("taxi", &transition(true, false, 8, None)),
            Some(true)
        );
        assert_eq!(
            task_completion("lander", &transition(true, false, 55, None)),
            Some(false),
            "a crashed Lander has no success info and must fail completion"
        );
        assert_eq!(
            task_completion("pusher", &transition(true, false, 22, Some(false))),
            Some(false)
        );
        assert_eq!(
            task_completion("flappy", &transition(false, true, 500, None)),
            Some(true)
        );
        assert_eq!(
            task_completion("flappy", &transition(false, true, 499, None)),
            Some(false)
        );
        assert_eq!(required_completions("taxi", 10), Some(10));
        assert_eq!(required_completions("lander", 5), Some(5));
        assert_eq!(required_completions("pusher", 10), Some(9));
        assert_eq!(required_completions("flappy", 5), Some(5));
        assert_eq!(new_task_mean_bar("taxi"), Some(0.0));
        assert_eq!(new_task_mean_bar("lander"), Some(90.0));
        assert_eq!(new_task_mean_bar("pusher"), Some(-469.3));
        assert_eq!(new_task_mean_bar("flappy"), Some(450.0));
        assert_eq!(
            task_completion("cartpole", &transition(true, false, 9, None)),
            None
        );
    }

    /// The selection rule for pretrained policies, replayed with one greedy episode per seed
    /// for legacy actors, and set means plus completion rates for the four new tasks.
    #[test]
    fn shipped_policies_fit_budgets_and_solve_their_held_out_seeds() {
        let mut total_bytes = 0_usize;
        for policy in super::SHIPPED {
            assert_shipped_policy_metadata(policy, &mut total_bytes);
            let gate: Vec<(f64, Option<bool>)> =
                (0..10).map(|seed| site_episode(policy, seed)).collect();
            let held_out: Vec<(f64, Option<bool>)> = policy
                .eval_seeds
                .iter()
                .map(|&seed| site_episode(policy, seed))
                .collect();
            let gate_returns: Vec<f64> = gate.iter().map(|(value, _)| *value).collect();
            let held_out_returns: Vec<f64> = held_out.iter().map(|(value, _)| *value).collect();
            let floor = new_task_mean_bar(policy.short_name)
                .is_none()
                .then(|| mean_rule_floor(policy.short_name).unwrap_or(policy.solve_bar));
            let bar = new_task_mean_bar(policy.short_name).unwrap_or(policy.solve_bar);
            assert_episode_returns(policy, floor, bar, &gate_returns, &held_out_returns);
            if new_task_mean_bar(policy.short_name).is_some() {
                assert_eq!(
                    policy.solve_bar, bar,
                    "{} artifact solve bar differs from preregistration",
                    policy.short_name
                );
            }
            if required_completions(policy.short_name, gate.len()).is_some() {
                assert_completion_rate(policy.short_name, "gate", &gate);
                assert_completion_rate(policy.short_name, "held-out", &held_out);
                assert_reserved_audit(policy, bar);
            }
            assert!(
                policy.held_out_return >= bar,
                "{} producer held-out return {} below solve bar {}",
                policy.short_name,
                policy.held_out_return,
                bar
            );
        }
        assert!(total_bytes <= 64 * 1024, "shipped policies exceed 64 KiB");
    }
}
