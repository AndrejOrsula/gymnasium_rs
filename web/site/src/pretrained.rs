//! Small, dependency-free actor inference for the policies embedded in the web demo.
//!
//! The build script validates artifacts and writes plain Rust constants to `OUT_DIR`. This
//! module only evaluates those constants; it has no runtime file, JSON, or tensor dependency.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(dead_code)] // The format allows `tanh` layers; no shipped policy has one yet.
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
#[allow(dead_code)] // Generated provenance/cost fields feed the static browser metadata JSON.
pub(crate) struct PretrainedPolicy {
    pub(crate) short_name: &'static str,
    pub(crate) env_id: &'static str,
    pub(crate) family: &'static str,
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
    /// Required length of reusable activation storage. Each lane reuses the same two buffers.
    pub(crate) fn scratch_len(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.input.max(layer.output))
            .max()
            .unwrap_or(0)
            .saturating_mul(2)
    }

    /// Number of values in the action output buffer.
    pub(crate) fn action_dim(&self) -> usize {
        match self.action_rule {
            ActionRule::Argmax => 1,
            // Oniro's `TanhGaussianPolicy` emits `[mean | log_std]`; only the mean acts.
            ActionRule::TanhMean => self.layers.last().map_or(0, |layer| layer.output / 2),
        }
    }

    /// Static provenance and cost metadata, encoded as JSON during the build.
    pub(crate) fn info_json(&self) -> &'static str {
        self.info_json
    }

    /// Evaluate one observation without allocating. `scratch` and `action` must have the lengths
    /// returned by [`scratch_len`](Self::scratch_len) and [`action_dim`](Self::action_dim).
    /// Returns `false` for incompatible dimensions or non-finite inputs/results.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn act(&self, observation: &[f32], scratch: &mut [f32], action: &mut [f32]) -> bool {
        let Some(first) = self.layers.first() else {
            return false;
        };
        if observation.len() != first.input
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
                    observation.len()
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
pub(crate) fn for_env(short_name: &str) -> Option<&'static PretrainedPolicy> {
    SHIPPED
        .iter()
        .find(|policy| policy.short_name == short_name)
}

#[cfg(test)]
#[path = "pretrained/artifact.rs"]
#[allow(dead_code)] // policy_manifests is build-script-only; the validator is shared here.
mod artifact_validation;

#[cfg(test)]
#[allow(clippy::float_cmp)] // Producer outputs and exact arithmetic must reproduce bit for bit.
mod tests {
    use super::{
        ActionRule, Activation, DenseLayer, ObsNorm, PretrainedPolicy, artifact_validation,
    };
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
    fn site_episode_return(policy: &PretrainedPolicy, seed: u64) -> f64 {
        let mut swarm = crate::Swarm::new(policy.short_name, 1, seed).unwrap();
        for _ in 0..10_000 {
            swarm.step(&crate::Policy::Pretrained).unwrap();
            if swarm.episodes() > 0 {
                return f64::from(
                    swarm
                        .lane_mean_returns()
                        .next()
                        .flatten()
                        .expect("completed episode return is retained"),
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

    fn mean(returns: &[f64]) -> f64 {
        returns.iter().sum::<f64>() / returns.len() as f64
    }

    /// The selection rule for pretrained policies, replayed with one greedy episode per seed:
    /// every gate seed 0 to 9 and every held-out seed reaches the solve bar or, under the mean
    /// rule, the floor, while the gate and held-out means reach the bar.
    #[test]
    fn shipped_policies_fit_budgets_and_solve_their_held_out_seeds() {
        let mut total_bytes = 0_usize;
        for policy in super::SHIPPED {
            assert!(
                policy.bytes <= 16 * 1024,
                "{} exceeds 16 KiB",
                policy.short_name
            );
            total_bytes = total_bytes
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
            let gate: Vec<f64> = (0..10)
                .map(|seed| site_episode_return(policy, seed))
                .collect();
            let held_out: Vec<f64> = policy
                .eval_seeds
                .iter()
                .map(|&seed| site_episode_return(policy, seed))
                .collect();
            let floor = mean_rule_floor(policy.short_name).unwrap_or(policy.solve_bar);
            for (seed, episode_return) in (0..10)
                .chain(policy.eval_seeds.iter().copied())
                .zip(gate.iter().chain(&held_out))
            {
                assert!(
                    *episode_return >= floor,
                    "{} seed {seed} returned {episode_return}, floor {floor}",
                    policy.short_name
                );
            }
            for (name, returns) in [("gate", &gate), ("held-out", &held_out)] {
                assert!(
                    mean(returns) >= policy.solve_bar,
                    "{} {name} mean {} below solve bar {}: {returns:?}",
                    policy.short_name,
                    mean(returns),
                    policy.solve_bar
                );
            }
            assert!(
                policy.held_out_return >= policy.solve_bar,
                "{} producer held-out return {} below solve bar {}",
                policy.short_name,
                policy.held_out_return,
                policy.solve_bar
            );
        }
        assert!(total_bytes <= 64 * 1024, "shipped policies exceed 64 KiB");
    }
}
