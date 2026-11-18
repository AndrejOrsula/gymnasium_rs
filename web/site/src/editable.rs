//! Visitor-adjustable, bounded policies for the native bridge environments.
//!
//! This module copies shipped actor parameters into an owned flat vector, or makes a stable
//! deterministic tiny network when no actor ships for the environment. Inference reuses caller
//! storage and never allocates.

use gymnasium::{GymnasiumError, GymnasiumResult, envs};

use crate::legal::LegalActions;
use crate::pretrained::{self, ActionRule, Activation, ObsNorm, Preprocessing};
use crate::rng::SplitMix64;
use crate::wire;

const MIN_VALUE: f32 = -100.0;
const MAX_VALUE: f32 = 100.0;
const FALLBACK_HIDDEN: usize = 8;
const MAX_INPUTS: usize = 4096;
const MAX_OUTPUTS: usize = 64;
const MAX_PARAMETERS: usize = 65_536;

#[derive(Clone, Copy, Debug)]
struct LayerSpec {
    input: usize,
    output: usize,
    activation: Activation,
    weight_offset: usize,
    bias_offset: usize,
}

struct PolicyParts {
    layers: Vec<LayerSpec>,
    parameters: Vec<f32>,
    norm: Option<ObsNorm>,
    fallback_norm: bool,
    source: &'static str,
    preprocessing: Preprocessing,
    model: String,
}

/// How an actor's outputs become an action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActionKind {
    /// One logit per discrete action, chosen by legal argmax.
    Discrete,
    /// One tanh-squashed mean per box dimension.
    Continuous,
}

/// An editable actor whose parameters have stable row-major `[input, output]` ordering.
pub(crate) struct EditablePolicy {
    env: String,
    model: String,
    source: &'static str,
    continuous: bool,
    norm: Option<ObsNorm>,
    preprocessing: Preprocessing,
    fallback_norm: bool,
    layers: Vec<LayerSpec>,
    defaults: Vec<f32>,
    values: Vec<f32>,
    action_dim: usize,
    raw_input_dim: usize,
    info: String,
}

impl EditablePolicy {
    /// Copy a shipped actor when its action shape agrees, else build the documented fallback.
    pub(crate) fn try_new(
        env: &str,
        input: usize,
        outputs: usize,
        action_kind: ActionKind,
    ) -> GymnasiumResult<Self> {
        let continuous = action_kind == ActionKind::Continuous;
        if input == 0 || outputs == 0 || input > MAX_INPUTS || outputs > MAX_OUTPUTS {
            return Err(GymnasiumError::ValueError(format!(
                "editable policy dimensions must be within input 1..={MAX_INPUTS} and output \
                 1..={MAX_OUTPUTS}"
            )));
        }
        let parts = pretrained::for_env(env)
            .filter(|policy| compatible(policy, input, outputs, continuous))
            .map(|policy| clone_shipped(policy, continuous))
            .map_or_else(|| fallback(env, input, outputs, continuous), Ok)?;
        if parts.parameters.len() > MAX_PARAMETERS {
            return Err(value_error("editable policy has too many parameters"));
        }
        if parts
            .parameters
            .iter()
            .any(|value| !value.is_finite() || !(MIN_VALUE..=MAX_VALUE).contains(value))
        {
            return Err(value_error("policy parameters exceed editable bounds"));
        }
        let action_dim = if continuous { outputs } else { 1 };
        let mut result = Self {
            env: env.to_owned(),
            model: parts.model,
            source: parts.source,
            continuous,
            norm: parts.norm,
            preprocessing: parts.preprocessing,
            fallback_norm: parts.fallback_norm,
            layers: parts.layers,
            defaults: parts.parameters.clone(),
            values: parts.parameters,
            action_dim,
            raw_input_dim: input,
            info: String::new(),
        };
        result.info = result.make_info_json();
        Ok(result)
    }

    pub(crate) fn info_json(&self) -> &str {
        &self.info
    }

    pub(crate) fn values(&self) -> &[f32] {
        &self.values
    }

    /// Replace all parameters atomically after validating the complete candidate vector.
    pub(crate) fn replace(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        if values.len() != self.defaults.len() {
            return Err(value_error("editable policy parameter count mismatch"));
        }
        if values
            .iter()
            .any(|value| !value.is_finite() || !(MIN_VALUE..=MAX_VALUE).contains(value))
        {
            return Err(value_error(
                "editable policy values must be finite and within [-100, 100]",
            ));
        }
        self.values.copy_from_slice(values);
        self.info = self.make_info_json();
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.values.copy_from_slice(&self.defaults);
        self.info = self.make_info_json();
    }

    pub(crate) fn scratch_len(&self) -> usize {
        self.layers
            .iter()
            .map(|layer| layer.output)
            .max()
            .unwrap_or(0)
            .saturating_mul(2)
    }

    pub(crate) fn action_dim(&self) -> usize {
        self.action_dim
    }

    pub(crate) fn raw_input_dim(&self) -> usize {
        self.raw_input_dim
    }

    pub(crate) fn preprocessing(&self) -> Preprocessing {
        self.preprocessing
    }

    /// The Taxi state index a one-hot policy reads instead of `obs` (`Ok(None)` for every other
    /// preprocessing); `Err` when a one-hot policy gets an observation that is not a valid state.
    fn checked_taxi_state(&self, obs: &[f32]) -> Result<Option<usize>, ()> {
        if self.preprocessing != Preprocessing::TaxiOneHotV1 {
            return Ok(None);
        }
        if obs.len() != 4 {
            return Err(());
        }
        match envs::taxi_state_index(obs) {
            Ok(state) if state < envs::TAXI_STATE_COUNT => Ok(Some(state)),
            Err(_) | Ok(_) => Err(()),
        }
    }

    /// Evaluate without allocation. Invalid shapes or non-finite intermediates return `false`.
    #[must_use]
    pub(crate) fn act(&self, obs: &[f32], scratch: &mut [f32], action: &mut [f32]) -> bool {
        let Ok(taxi_state) = self.checked_taxi_state(obs) else {
            return false;
        };
        if self.layers.is_empty()
            || obs.len()
                != if taxi_state.is_some() {
                    self.raw_input_dim
                } else {
                    self.layers[0].input
                }
            || scratch.len() < self.scratch_len()
            || action.len() != self.action_dim
            || obs.iter().any(|value| !value.is_finite())
        {
            return false;
        }
        let width = scratch.len() / 2;
        let (left, right) = scratch.split_at_mut(width);
        let mut current_slot = None;
        for (layer_index, layer) in self.layers.iter().enumerate() {
            let expected_input = if layer_index == 0 {
                taxi_state.map_or(obs.len(), |_| envs::TAXI_STATE_COUNT)
            } else {
                self.layers[layer_index - 1].output
            };
            if layer.input != expected_input {
                return false;
            }
            let (target, slot, previous) = match current_slot {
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
            if layer.output > width {
                return false;
            }
            for (out, dst) in target.iter_mut().take(layer.output).enumerate() {
                let mut value = self.values[layer.bias_offset + out];
                if layer_index == 0
                    && let Some(state) = taxi_state
                {
                    value += self.values[layer.weight_offset + state * layer.output + out];
                } else {
                    for input_index in 0..layer.input {
                        let mut sample =
                            previous.map_or_else(|| obs[input_index], |values| values[input_index]);
                        if layer_index == 0 {
                            if let Some(norm) = self.norm {
                                sample =
                                    (sample - norm.mean[input_index]) * norm.scale[input_index];
                                if let Some(clip) = norm.clip {
                                    sample = sample.clamp(-clip, clip);
                                }
                            } else if self.fallback_norm {
                                sample = sample.clamp(-10.0, 10.0) * 0.1;
                            }
                        }
                        value += sample
                            * self.values[layer.weight_offset + input_index * layer.output + out];
                    }
                }
                if !value.is_finite() {
                    return false;
                }
                *dst = activate(value, layer.activation);
            }
            if target[..layer.output]
                .iter()
                .any(|value| !value.is_finite())
            {
                return false;
            }
            current_slot = Some(slot);
        }
        let Some(last) = self.layers.last() else {
            return false;
        };
        let logits = if current_slot == Some(0) {
            &left[..last.output]
        } else {
            &right[..last.output]
        };
        let Some(legal) = LegalActions::from_observation(&self.env, obs) else {
            return false;
        };
        write_action(logits, self.continuous, legal, action)
    }

    fn make_info_json(&self) -> String {
        use std::fmt::Write as _;

        let mut json = String::from("{\"version\":1,\"env\":");
        wire::json_string(&mut json, &self.env);
        json.push_str(",\"model\":");
        wire::json_string(&mut json, &self.model);
        json.push_str(",\"source\":");
        wire::json_string(&mut json, self.source);
        let _ = write!(
            json,
            ",\"edited\":{},\"parameter_count\":{},\"min\":{},\"max\":{},\"raw_input_dim\":{},\"feature_input_dim\":{},\"preprocessing\":",
            self.values != self.defaults,
            self.values.len(),
            MIN_VALUE,
            MAX_VALUE,
            self.raw_input_dim,
            self.layers.first().map_or(0, |layer| layer.input)
        );
        wire::json_string(
            &mut json,
            match self.preprocessing {
                Preprocessing::Identity => "identity",
                Preprocessing::FlappyPixelsV1 => envs::FLAPPY_FEATURES_V1_ID,
                Preprocessing::TaxiOneHotV1 => envs::TAXI_STATE_INDEX_V1_ID,
            },
        );
        json.push_str(",\"layers\":[");
        for (index, layer) in self.layers.iter().enumerate() {
            if index != 0 {
                json.push(',');
            }
            let activation = match layer.activation {
                Activation::Relu => "relu",
                Activation::Tanh => "tanh",
                Activation::None => "none",
            };
            let _ = write!(
                json,
                "{{\"label\":\"layer {}\",\"input\":{},\"output\":{},\"activation\":\"{activation}\",\"weight_offset\":{},\"bias_offset\":{}}}",
                index + 1,
                layer.input,
                layer.output,
                layer.weight_offset,
                layer.bias_offset
            );
        }
        json.push_str("],\"input_normalization\":");
        if let Some(norm) = self.norm {
            json.push_str("{\"kind\":\"mean_scale\",\"mean\":[");
            json_f32s(&mut json, norm.mean);
            json.push_str("],\"scale\":[");
            json_f32s(&mut json, norm.scale);
            json.push_str("],\"clip\":");
            match norm.clip {
                Some(clip) => {
                    let _ = write!(json, "{clip}");
                }
                None => json.push_str("null"),
            }
            json.push('}');
        } else if self.fallback_norm {
            json.push_str("{\"kind\":\"clip_scale\",\"clip\":10,\"scale\":0.1}");
        } else {
            json.push_str("{\"kind\":\"identity\"}");
        }
        json.push('}');
        json
    }
}

fn compatible(
    policy: &pretrained::PretrainedPolicy,
    input: usize,
    outputs: usize,
    continuous: bool,
) -> bool {
    matches!(policy.action_rule, ActionRule::TanhMean) == continuous
        && policy.raw_input_dim() == input
        && if continuous {
            policy.action_dim() == outputs
        } else {
            policy
                .layers
                .last()
                .is_some_and(|layer| layer.output == outputs)
        }
}

fn clone_shipped(policy: &pretrained::PretrainedPolicy, continuous: bool) -> PolicyParts {
    let mut layers = Vec::with_capacity(policy.layers.len());
    let mut parameters = Vec::with_capacity(policy.parameter_count);
    for (index, layer) in policy.layers.iter().enumerate() {
        let output = if continuous && index + 1 == policy.layers.len() {
            policy.action_dim()
        } else {
            layer.output
        };
        let weight_offset = parameters.len();
        if output == layer.output {
            parameters.extend_from_slice(layer.weights);
        } else {
            for input_index in 0..layer.input {
                parameters.extend_from_slice(
                    &layer.weights[input_index * layer.output..input_index * layer.output + output],
                );
            }
        }
        let bias_offset = parameters.len();
        parameters.extend_from_slice(&layer.bias[..output]);
        layers.push(LayerSpec {
            input: layer.input,
            output,
            activation: if continuous && index + 1 == policy.layers.len() {
                Activation::Tanh
            } else {
                layer.activation
            },
            weight_offset,
            bias_offset,
        });
    }
    let mut model = format!("{}:{}", policy.family, policy.sha256);
    if policy.preprocessing == Preprocessing::FlappyPixelsV1 {
        model.push(':');
        model.push_str(envs::FLAPPY_FEATURES_V1_ID);
    } else if policy.preprocessing == Preprocessing::TaxiOneHotV1 {
        model.push(':');
        model.push_str(envs::TAXI_STATE_INDEX_V1_ID);
    }
    PolicyParts {
        layers,
        parameters,
        norm: policy.obs_norm,
        fallback_norm: false,
        source: "trained",
        model,
        preprocessing: policy.preprocessing,
    }
}

fn fallback(
    env: &str,
    input: usize,
    outputs: usize,
    continuous: bool,
) -> GymnasiumResult<PolicyParts> {
    // RGB rows have no public RL choice. Keep their bridge fallback and full JSON exports
    // inside the existing editor budget, with exactly representable dyadic defaults.
    let rgb = matches!(env, "maze" | "wildfire");
    let hidden = if rgb { 1 } else { FALLBACK_HIDDEN };
    let mut parameters = Vec::with_capacity(input * hidden + hidden + hidden * outputs + outputs);
    let mut rng = SplitMix64(env_seed(env));
    let first = parameters.len();
    let first_weights = input
        .checked_mul(hidden)
        .ok_or_else(|| value_error("policy is too large"))?;
    parameters.extend((0..first_weights).map(|_| small_weight(&mut rng)));
    let first_bias = parameters.len();
    parameters.extend((0..hidden).map(|_| small_weight(&mut rng)));
    let second = parameters.len();
    let second_weights = hidden
        .checked_mul(outputs)
        .ok_or_else(|| value_error("policy is too large"))?;
    parameters.extend((0..second_weights).map(|_| small_weight(&mut rng)));
    let second_bias = parameters.len();
    parameters.extend((0..outputs).map(|_| small_weight(&mut rng)));
    if rgb {
        for value in &mut parameters {
            *value = (*value * 128.0).round() / 128.0;
        }
    }
    Ok(PolicyParts {
        layers: vec![
            LayerSpec {
                input,
                output: hidden,
                activation: Activation::Tanh,
                weight_offset: first,
                bias_offset: first_bias,
            },
            LayerSpec {
                input: hidden,
                output: outputs,
                activation: if continuous {
                    Activation::Tanh
                } else {
                    Activation::None
                },
                weight_offset: second,
                bias_offset: second_bias,
            },
        ],
        parameters,
        norm: None,
        fallback_norm: true,
        source: "untrained",
        model: if rgb {
            "deterministic-rgb-tiny1-dyadic-v1"
        } else {
            "deterministic-tiny8-tanh-v1"
        }
        .to_owned(),
        preprocessing: Preprocessing::Identity,
    })
}

fn value_error(message: &str) -> GymnasiumError {
    GymnasiumError::ValueError(message.to_owned())
}

fn write_action(
    logits: &[f32],
    continuous: bool,
    legal: LegalActions<'_>,
    action: &mut [f32],
) -> bool {
    if continuous {
        action.copy_from_slice(logits);
    } else {
        let Some(best) = legal.best(logits) else {
            return false;
        };
        action[0] = best as f32;
    }
    action.iter().all(|value| value.is_finite())
}

fn activate(value: f32, activation: Activation) -> f32 {
    match activation {
        Activation::Relu => value.max(0.0),
        Activation::Tanh => value.tanh(),
        Activation::None => value,
    }
}

fn env_seed(env: &str) -> u64 {
    env.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3)
    })
}

fn small_weight(rng: &mut SplitMix64) -> f32 {
    let value = rng.next();
    let signed = (value >> 40) as u32 as f32 / ((1_u32 << 24) as f32) * 2.0 - 1.0;
    signed * 0.25
}

fn json_f32s(json: &mut String, values: &[f32]) {
    use std::fmt::Write as _;

    for (index, value) in values.iter().enumerate() {
        if index != 0 {
            json.push(',');
        }
        let _ = write!(json, "{value}");
    }
}

#[cfg(test)]
mod tests {
    use std::array;

    use pretrained::DenseLayer;

    use super::*;
    use crate::Swarm;

    fn infer(policy: &EditablePolicy, obs: &[f32]) -> Vec<f32> {
        let mut scratch = vec![0.0; policy.scratch_len()];
        let mut action = vec![0.0; policy.action_dim()];
        assert!(policy.act(obs, &mut scratch, &mut action));
        action
    }

    fn taxi_policy_fixture() -> pretrained::PretrainedPolicy {
        let first_weights: &'static [f32] = Box::leak(vec![-1.0_f32; 500 * 6].into_boxed_slice());
        let mut second_weights = vec![0.0_f32; 6 * 6];
        for index in 0..6 {
            second_weights[index * 6 + index] = 1.0;
        }
        let second_weights: &'static [f32] = Box::leak(second_weights.into_boxed_slice());
        let zero6: &'static [f32] = Box::leak(vec![0.0_f32; 6].into_boxed_slice());
        let layers = Box::leak(
            vec![
                DenseLayer {
                    input: 500,
                    output: 6,
                    weights: first_weights,
                    bias: zero6,
                    activation: Activation::None,
                },
                DenseLayer {
                    input: 6,
                    output: 6,
                    weights: second_weights,
                    bias: zero6,
                    activation: Activation::None,
                },
            ]
            .into_boxed_slice(),
        );
        pretrained::PretrainedPolicy {
            short_name: "taxi",
            env_id: "rs/toy_text/taxi",
            family: "q_learning",
            preprocessing: Preprocessing::TaxiOneHotV1,
            layers,
            obs_norm: None,
            action_rule: ActionRule::Argmax,
            oniro_commit: None,
            gymnasium_commit: None,
            report_sha256: None,
            held_out_return: 0.0,
            eval_seeds: &[],
            solve_bar: 0.0,
            note: "test fixture",
            parameter_count: 3048,
            multiply_adds: 3036,
            bytes: 12_192,
            sha256: "fixture",
            info_json: "{}",
        }
    }

    fn editable_from_fixture(policy: &pretrained::PretrainedPolicy) -> EditablePolicy {
        let parts = clone_shipped(policy, false);
        let values = parts.parameters;
        EditablePolicy {
            env: "taxi".to_owned(),
            model: parts.model,
            source: parts.source,
            continuous: false,
            norm: parts.norm,
            preprocessing: parts.preprocessing,
            fallback_norm: parts.fallback_norm,
            layers: parts.layers,
            defaults: values.clone(),
            values,
            action_dim: 1,
            raw_input_dim: 4,
            info: String::new(),
        }
    }

    fn taxi_observation(state: usize) -> [f32; 4] {
        [
            (state / 100) as f32,
            ((state / 20) % 5) as f32,
            ((state / 4) % 5) as f32,
            (state % 4) as f32,
        ]
    }

    fn dense_taxi_scores(policy: &pretrained::PretrainedPolicy, state: usize) -> [f32; 6] {
        let first = &policy.layers[0];
        let second = &policy.layers[1];
        let one_hot: Vec<f32> = (0..500)
            .map(|input| if input == state { 1.0 } else { 0.0 })
            .collect();
        let hidden: [f32; 6] = array::from_fn(|out| {
            (0..500).fold(first.bias[out], |sum, input| {
                sum + one_hot[input] * first.weights[input * 6 + out]
            })
        });
        array::from_fn(|out| {
            second.bias[out]
                + (0..6)
                    .map(|input| hidden[input] * second.weights[input * 6 + out])
                    .sum::<f32>()
        })
    }

    #[test]
    fn trained_defaults_match_shipped_action_outputs() {
        for env in ["pendulum", "pointmass"] {
            let shipped = pretrained::for_env(env).expect("catalog actor is shipped");
            let editable = EditablePolicy::try_new(
                env,
                shipped.layers[0].input,
                shipped.action_dim(),
                ActionKind::Continuous,
            )
            .expect("editable copy of the shipped actor builds");
            assert_eq!(editable.source, "trained", "{env}");
            assert_eq!(
                editable.model,
                format!("{}:{}", shipped.family, shipped.sha256),
                "{env}"
            );
            assert!(
                editable
                    .values
                    .iter()
                    .all(|value| (-100.0..=100.0).contains(value))
            );
            for sample in 0..5 {
                let obs: Vec<f32> = (0..shipped.layers[0].input)
                    .map(|index| ((sample * 13 + index * 7) as f32 - 10.0) * 0.13)
                    .collect();
                let mut shipped_scratch = vec![0.0; shipped.scratch_len()];
                let mut expected = vec![0.0; shipped.action_dim()];
                assert!(shipped.act(&obs, &mut shipped_scratch, &mut expected));
                let actual = infer(&editable, &obs);
                for (got, want) in actual.iter().zip(expected) {
                    assert!((got - want).abs() <= 1e-6, "{env}: {got} != {want}");
                }
            }
        }
    }

    #[test]
    fn fallback_is_stable_and_declares_its_normalization() {
        let first = EditablePolicy::try_new("mountaincar", 2, 3, ActionKind::Discrete)
            .expect("MountainCar fallback policy builds");
        let second = EditablePolicy::try_new("mountaincar", 2, 3, ActionKind::Discrete)
            .expect("second MountainCar fallback policy builds");
        assert_eq!(first.values(), second.values());
        assert!(first.info_json().contains("\"source\":\"untrained\""));
        assert!(
            first
                .info_json()
                .contains("\"kind\":\"clip_scale\",\"clip\":10,\"scale\":0.1")
        );
    }

    #[test]
    fn taxi_sparse_inference_matches_dense_for_all_states_and_edits() {
        let shipped = taxi_policy_fixture();
        let mut editable = editable_from_fixture(&shipped);
        assert_eq!(editable.values().len(), 3048);
        assert_eq!(shipped.scratch_len(), 12);
        assert_eq!(editable.scratch_len(), 12);
        let first = editable.layers[0];
        let second = editable.layers[1];
        let mut changed = editable.values().to_vec();
        for input in 0..6 {
            changed[second.weight_offset + input * 6 + 2] = 0.05;
        }
        changed[first.weight_offset + 314 * 6 + 4] = -2.5;
        changed[first.bias_offset + 3] = -0.25;
        editable
            .replace(&changed)
            .expect("bounded parameter changes are accepted");
        let info: serde_json::Value =
            serde_json::from_str(editable.info_json()).expect("editable policy info is valid JSON");
        assert_eq!(info["raw_input_dim"], 4);
        assert_eq!(info["feature_input_dim"], 500);
        assert_eq!(info["preprocessing"], envs::TAXI_STATE_INDEX_V1_ID);

        let mut shipped_scratch = vec![0.0; shipped.scratch_len()];
        let mut shipped_action = [f32::NAN];
        let mut editable_scratch = vec![0.0; editable.scratch_len()];
        let mut editable_action = [f32::NAN];
        let reference = shipped;
        // The dense oracle expands each state to a one-hot row explicitly.
        let edited_weights = editable.values();
        for state in 0..500 {
            let observation = taxi_observation(state);
            let one_hot: Vec<f32> = (0..500)
                .map(|input| if input == state { 1.0 } else { 0.0 })
                .collect();
            let hidden: [f32; 6] = array::from_fn(|out| {
                (0..500).fold(edited_weights[first.bias_offset + out], |sum, input| {
                    sum + one_hot[input] * edited_weights[first.weight_offset + input * 6 + out]
                })
            });
            let scores: [f32; 6] = array::from_fn(|out| {
                edited_weights[second.bias_offset + out]
                    + (0..6)
                        .map(|input| {
                            hidden[input] * edited_weights[second.weight_offset + input * 6 + out]
                        })
                        .sum::<f32>()
            });
            assert!(scores.iter().all(|score| *score < 0.0));
            let expected = scores
                .iter()
                .enumerate()
                .skip(1)
                .fold(
                    0,
                    |best, (index, score)| {
                        if *score > scores[best] { index } else { best }
                    },
                ) as f32;
            assert_eq!(
                expected.to_bits(),
                2.0_f32.to_bits(),
                "edited second layer must affect argmax"
            );
            assert!(reference.act(&observation, &mut shipped_scratch, &mut shipped_action));
            assert!(editable.act(&observation, &mut editable_scratch, &mut editable_action));
            let shipped_scores = dense_taxi_scores(&shipped, state);
            assert!(shipped_scores.iter().all(|score| *score < 0.0));
            assert_eq!(&shipped_scratch[6..12], &shipped_scores);
            let shipped_expected =
                shipped_scores
                    .iter()
                    .enumerate()
                    .skip(1)
                    .fold(0, |best, (index, score)| {
                        if *score > shipped_scores[best] {
                            index
                        } else {
                            best
                        }
                    }) as f32;
            assert_eq!(shipped_action[0].to_bits(), shipped_expected.to_bits());
            assert_eq!(&editable_scratch[6..12], &scores);
            assert_eq!(editable_action[0].to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn installed_taxi_actor_matches_dense_oracle_for_all_states() {
        let shipped = pretrained::for_env("taxi").expect("qualified Taxi actor is installed");
        let editable = EditablePolicy::try_new("taxi", 4, 6, ActionKind::Discrete)
            .expect("Taxi editable policy builds from its shipped actor");
        assert_eq!(editable.source, "trained");
        assert_eq!(editable.preprocessing(), Preprocessing::TaxiOneHotV1);
        assert_eq!(editable.values().len(), shipped.parameter_count);

        let mut shipped_scratch = vec![0.0; shipped.scratch_len()];
        let mut shipped_action = [f32::NAN];
        let mut editable_scratch = vec![0.0; editable.scratch_len()];
        let mut editable_action = [f32::NAN];
        for state in 0..500 {
            let observation = taxi_observation(state);
            let scores = dense_taxi_scores(shipped, state);
            let expected = scores
                .iter()
                .enumerate()
                .skip(1)
                .fold(
                    0,
                    |best, (index, score)| {
                        if *score > scores[best] { index } else { best }
                    },
                ) as f32;

            assert!(shipped.act(&observation, &mut shipped_scratch, &mut shipped_action));
            assert!(editable.act(&observation, &mut editable_scratch, &mut editable_action));
            assert_eq!(&shipped_scratch[6..12], &scores, "state {state}");
            assert_eq!(&editable_scratch[6..12], &scores, "state {state}");
            assert_eq!(
                shipped_action[0].to_bits(),
                expected.to_bits(),
                "state {state}"
            );
            assert_eq!(
                editable_action[0].to_bits(),
                expected.to_bits(),
                "state {state}"
            );
        }
    }

    #[test]
    fn taxi_invalid_state_fails_before_touching_outputs_or_scratch() {
        let policy = taxi_policy_fixture();
        let editable = editable_from_fixture(&policy);
        let bad = [5.0, 0.0, 0.0, 0.0];
        let mut shipped_scratch = vec![7.0; policy.scratch_len()];
        let shipped_before = shipped_scratch.clone();
        let mut shipped_action = [9.0];
        assert!(!policy.act(&bad, &mut shipped_scratch, &mut shipped_action));
        assert_eq!(shipped_scratch, shipped_before);
        assert_eq!(shipped_action[0].to_bits(), 9.0_f32.to_bits());

        let mut scratch = vec![7.0; editable.scratch_len()];
        let before = scratch.clone();
        let mut action = [9.0];
        assert!(!editable.act(&bad, &mut scratch, &mut action));
        assert_eq!(scratch, before);
        assert_eq!(action[0].to_bits(), 9.0_f32.to_bits());
    }

    #[test]
    fn flappy_fallback_stays_raw_and_trained_clone_keeps_feature_contract() {
        let raw_fallback = EditablePolicy::try_new("flappy", 256, 2, ActionKind::Discrete)
            .expect("Flappy fallback policy builds");
        assert_eq!(raw_fallback.source, "untrained");
        assert_eq!(raw_fallback.layers[0].input, 256);
        assert_eq!(raw_fallback.raw_input_dim(), 256);
        assert_eq!(raw_fallback.preprocessing(), Preprocessing::Identity);
        let descriptor: serde_json::Value = serde_json::from_str(raw_fallback.info_json())
            .expect("fallback policy info is valid JSON");
        assert_eq!(descriptor["raw_input_dim"], 256);
        assert_eq!(descriptor["feature_input_dim"], 256);
        assert_eq!(descriptor["preprocessing"], "identity");

        let Some(shipped) = pretrained::for_env("flappy") else {
            return;
        };
        if shipped.preprocessing != Preprocessing::FlappyPixelsV1 {
            return;
        }
        let editable = EditablePolicy::try_new("flappy", 256, 2, ActionKind::Discrete)
            .expect("Flappy editable policy builds from its shipped actor");
        assert_eq!(editable.source, "trained");
        assert_eq!(editable.raw_input_dim(), 256);
        assert_eq!(editable.layers[0].input, 6);
        assert_eq!(editable.preprocessing(), Preprocessing::FlappyPixelsV1);
        assert_eq!(
            editable.model,
            format!(
                "{}:{}:{}",
                shipped.family,
                shipped.sha256,
                envs::FLAPPY_FEATURES_V1_ID
            )
        );
        assert_ne!(editable.model, raw_fallback.model);
        let descriptor: serde_json::Value =
            serde_json::from_str(editable.info_json()).expect("shipped policy info is valid JSON");
        assert_eq!(descriptor["raw_input_dim"], 256);
        assert_eq!(descriptor["feature_input_dim"], 6);
        assert_eq!(descriptor["preprocessing"], envs::FLAPPY_FEATURES_V1_ID);

        let features = [0.25, -0.125, 0.5, 0.125, 0.625, 1.0];
        let mut shipped_scratch = vec![0.0; shipped.scratch_len()];
        let mut expected = vec![0.0; shipped.action_dim()];
        assert!(shipped.act(&features, &mut shipped_scratch, &mut expected));
        assert_eq!(infer(&editable, &features), expected);
    }

    #[test]
    fn constructor_rejects_extreme_dimensions_before_allocating() {
        assert!(EditablePolicy::try_new("taxi", usize::MAX, 6, ActionKind::Discrete).is_err());
        assert!(EditablePolicy::try_new("taxi", 4, usize::MAX, ActionKind::Discrete).is_err());
        assert!(EditablePolicy::try_new("taxi", MAX_INPUTS + 1, 6, ActionKind::Discrete).is_err());
        assert!(EditablePolicy::try_new("taxi", 4, MAX_OUTPUTS + 1, ActionKind::Discrete).is_err());
    }

    #[test]
    fn replace_is_atomic_and_reset_restores_defaults() {
        let mut policy = EditablePolicy::try_new("taxi", 4, 6, ActionKind::Discrete)
            .expect("Taxi editable policy builds from its shipped actor");
        let defaults = policy.values().to_vec();
        let mut candidate = defaults.clone();
        candidate[0] = 1.0;
        policy
            .replace(&candidate)
            .expect("valid candidate parameters are accepted");
        assert!(policy.info_json().contains("\"edited\":true"));
        let edited = policy.values().to_vec();
        for bad in [
            vec![0.0],
            {
                let mut values = defaults.clone();
                values[0] = f32::NAN;
                values
            },
            {
                let mut values = defaults.clone();
                values[0] = 101.0;
                values
            },
        ] {
            assert!(policy.replace(&bad).is_err());
            assert_eq!(policy.values(), edited);
        }
        policy.reset();
        assert_eq!(policy.values(), defaults);
        assert!(policy.info_json().contains("\"edited\":false"));
    }

    #[test]
    fn matrix_forward_matches_independent_oracle_and_edits_change_action() {
        let mut policy = EditablePolicy::try_new("mountaincar", 2, 3, ActionKind::Discrete)
            .expect("MountainCar fallback policy builds");
        let obs = [2.0, -1.0];
        let original = infer(&policy, &obs);
        let layer0 = policy.layers[0];
        let layer1 = policy.layers[1];
        let normalized: Vec<f32> = obs
            .iter()
            .map(|value| value.clamp(-10.0, 10.0) * 0.1)
            .collect();
        let hidden: Vec<f32> = (0..layer0.output)
            .map(|out| {
                let mut sum = policy.values[layer0.bias_offset + out];
                for (input, sample) in normalized.iter().enumerate() {
                    sum +=
                        *sample * policy.values[layer0.weight_offset + input * layer0.output + out];
                }
                sum.tanh()
            })
            .collect();
        let logits: Vec<f32> = (0..layer1.output)
            .map(|out| {
                let mut sum = policy.values[layer1.bias_offset + out];
                for (input, hidden_value) in hidden.iter().enumerate() {
                    sum += *hidden_value
                        * policy.values[layer1.weight_offset + input * layer1.output + out];
                }
                sum
            })
            .collect();
        let expected = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("policy logits are nonempty")
            .0 as f32;
        assert_eq!(original, [expected]);
        let mut changed = policy.values().to_vec();
        changed[layer1.bias_offset + 1] = 100.0;
        policy
            .replace(&changed)
            .expect("bounded parameter changes are accepted");
        assert_ne!(infer(&policy, &obs), original);
    }

    #[test]
    fn every_native_environment_accepts_its_catalog_dimensions_and_actions() {
        for &crate::DemoEnvironment { short: env, .. } in crate::ENVIRONMENTS {
            let swarm = Swarm::try_new(env, 1, 41)
                .expect("catalog environment accepts a single-lane swarm");
            let observation = swarm
                .observation(0)
                .expect("single-lane swarm has an initial observation");
            let bounds = swarm.action_bounds();
            let continuous = !bounds.is_empty();
            let outputs = if continuous {
                bounds.len() / 2
            } else {
                swarm.discrete_actions()
            };
            let action_kind = if continuous {
                ActionKind::Continuous
            } else {
                ActionKind::Discrete
            };
            let policy = EditablePolicy::try_new(env, observation.len(), outputs, action_kind)
                .expect("editable policy accepts catalog observation and action dimensions");
            let action = infer(&policy, observation);
            if continuous {
                assert_eq!(action.len(), bounds.len() / 2, "{env}");
                assert!(
                    action.iter().all(|value| (-1.0..=1.0).contains(value)),
                    "{env}"
                );
            } else {
                assert!(
                    action[0].fract() == 0.0 && (0.0..outputs as f32).contains(&action[0]),
                    "{env}: {action:?}"
                );
            }
        }
    }
}
