//! Scalar/vector wrapper-pair seam contract. The observation normalizers, reward normalizers,
//! episode-statistics recorders and domain randomizations share their state validation,
//! update-mode control, per-row transforms and reset-candidate staging. This transcript pins what
//! each member of a pair reports through that seam: exact error text, which error wins when
//! several apply, the bits of every normalized value, snapshot and drawn level, and when an owned
//! (borrow-less) observation is re-imported. It was captured before the seam was widened; a
//! difference means the refactor changed a public contract.
//!
//! NaN values are recorded by class (`nan`), never by bits: arithmetic NaN has an unspecified
//! sign and payload.

use std::borrow::Cow;
use std::collections::BTreeMap;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::{BoxSpace, DiscreteSpace};
use gymnasium_core::wrappers::domain_randomization::DomainRandomization;
use gymnasium_core::wrappers::normalize::{NormalizeObservation, NormalizeObservationState};
use gymnasium_core::wrappers::normalize_reward::{NormalizeReward, NormalizeRewardState};
use gymnasium_core::wrappers::param_sampler::{ParamDistribution, ParamSampler};
use gymnasium_core::wrappers::record_episode_statistics::{
    RecordEpisodeStatistics, RecordEpisodeStatisticsState,
};
use gymnasium_core::wrappers::vector::{VectorWrapper, WrappedVectorEnv};
use gymnasium_core::wrappers::vector_domain_randomization::VectorDomainRandomization;
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;
use gymnasium_core::wrappers::vector_normalize_reward::{
    VectorNormalizeReward, VectorNormalizeRewardState,
};
use gymnasium_core::wrappers::vector_record_episode_statistics::{
    VectorRecordEpisodeStatistics, VectorRecordEpisodeStatisticsState,
};
use gymnasium_core::{
    Env, EnvConfig, EnvParams, GymnasiumError, GymnasiumResult, Info, InfoValue, ParamField,
    ParamKind, ParamSchema, ParameterizedEnv, ResetOptions, ResetReturn, StepReturn, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorStepReturn, Wrapper,
};
use ndarray::{Array, IxDyn};

use crate::{Act, CounterEnv, CounterVectorEnv, Obs};

/// One line per probe: `label: ok` or `label: <error Debug>`, plus value lines.
#[derive(Default)]
struct Transcript(Vec<String>);

impl Transcript {
    fn record<T>(&mut self, label: &str, result: GymnasiumResult<T>) {
        let outcome = match result {
            Ok(_) => "ok".to_string(),
            Err(error) => format!("{error:?}"),
        };
        self.0.push(format!("{label}: {outcome}"));
    }

    fn line(&mut self, label: &str, detail: &str) {
        self.0.push(format!("{label}: {detail}"));
    }
}

fn f32s(values: &[f32]) -> String {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                "nan".to_string()
            } else {
                format!("{:08x}", value.to_bits())
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn f64s(values: &[f64]) -> String {
    values
        .iter()
        .map(|value| {
            if value.is_nan() {
                "nan".to_string()
            } else {
                format!("{:016x}", value.to_bits())
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn row(values: &[f32]) -> Obs {
    Array::from_shape_vec(IxDyn(&[values.len()]), values.to_vec()).unwrap()
}

fn flat(tensor: &Obs) -> Vec<f32> {
    tensor.iter().copied().collect()
}

fn observation_state(state: &NormalizeObservationState) -> String {
    format!(
        "mean [{}] m2 [{}] count {}",
        f64s(&state.mean),
        f64s(&state.m2),
        state.count
    )
}

fn observation_state_of(mean: &[f64], m2: &[f64], count: u64) -> NormalizeObservationState {
    NormalizeObservationState {
        mean: mean.to_vec(),
        m2: m2.to_vec(),
        count,
    }
}

/// No borrowed host view, and every replacement fails: whether a wrapper re-imports an owned
/// observation becomes an observable error.
struct OwnedOnly {
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl TensorLike<f32> for OwnedOnly {
    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(_shape: &[usize], _values: Vec<f32>) -> GymnasiumResult<Self> {
        Err(GymnasiumError::ValueError(
            "re-import attempted".to_string(),
        ))
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        Ok(self.values.clone())
    }
}

fn owned(values: &[f32]) -> OwnedOnly {
    OwnedOnly {
        shape: vec![values.len()],
        values: values.to_vec(),
    }
}

#[derive(Clone, Copy)]
struct OwnedConfig;

impl EnvConfig for OwnedConfig {}

/// Hook-only environment over [`OwnedOnly`] observations; it is never stepped or reset.
struct OwnedEnv {
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
}

impl Env for OwnedEnv {
    type DType = f32;
    type TensorLike = OwnedOnly;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = OwnedConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        unimplemented!("hooks only")
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        unimplemented!("hooks only")
    }
}

fn scalar_observation_probes(t: &mut Transcript) {
    let env = CounterEnv::with(0, 100).unwrap();
    let mut wrapper = NormalizeObservation::<CounterEnv>::new();
    for sample in [[1.0, -2.0], [3.5, 0.25], [-7.0, 9.0], [0.125, 1.0e6]] {
        let mut observation = row(&sample);
        t.record(
            "obs.scalar.update",
            wrapper.wrap_observation(&env, &mut observation),
        );
        t.line("obs.scalar.update.values", &f32s(&flat(&observation)));
    }
    t.line("obs.scalar.state", &observation_state(&wrapper.state()));
    for (label, sample) in [
        ("obs.scalar.update.wider", vec![1.0, 2.0, 3.0]),
        ("obs.scalar.update.empty", vec![]),
        ("obs.scalar.update.nan_and_wider", vec![1.0, f32::NAN, 3.0]),
        ("obs.scalar.update.inf", vec![f32::INFINITY, 0.0]),
    ] {
        let mut observation = row(&sample);
        t.record(label, wrapper.wrap_observation(&env, &mut observation));
        t.line(label, &f32s(&flat(&observation)));
    }
    t.line("obs.scalar.state", &observation_state(&wrapper.state()));

    wrapper.set_update_running_mean(false);
    t.line(
        "obs.scalar.frozen.mode",
        &wrapper.update_running_mean().to_string(),
    );
    for (label, sample) in [
        ("obs.scalar.frozen", vec![2.0, f32::NAN]),
        ("obs.scalar.frozen.inf", vec![f32::INFINITY, -1.0]),
        ("obs.scalar.frozen.wider", vec![1.0, 2.0, 3.0]),
        ("obs.scalar.frozen.empty", vec![]),
    ] {
        let mut observation = row(&sample);
        t.record(label, wrapper.wrap_observation(&env, &mut observation));
        t.line(label, &f32s(&flat(&observation)));
    }
    t.line("obs.scalar.state", &observation_state(&wrapper.state()));

    for (label, state) in [
        (
            "obs.scalar.set_state.width",
            observation_state_of(&[0.0; 3], &[0.0; 3], 0),
        ),
        (
            "obs.scalar.set_state.parts",
            observation_state_of(&[0.0, 0.0], &[0.0], 1),
        ),
        (
            "obs.scalar.set_state.nan_mean",
            observation_state_of(&[f64::NAN, 0.0], &[0.0, 0.0], 1),
        ),
        (
            "obs.scalar.set_state.negative_m2",
            observation_state_of(&[0.0, 0.0], &[0.0, -1.0], 1),
        ),
        (
            "obs.scalar.set_state.zero_count",
            observation_state_of(&[1.0, 0.0], &[0.0, 0.0], 0),
        ),
        (
            "obs.scalar.set_state.no_dims",
            observation_state_of(&[], &[], 3),
        ),
    ] {
        t.record(label, wrapper.set_state(state));
    }
    t.record(
        "obs.scalar.set_state_checked.zero",
        wrapper.set_state_checked(observation_state_of(&[0.0], &[0.0], 1), 0),
    );
    t.record(
        "obs.scalar.set_state_checked.width",
        wrapper.set_state_checked(observation_state_of(&[0.0, 0.0], &[0.0, 0.0], 1), 3),
    );
    t.record(
        "obs.scalar.set_state_checked.ok",
        wrapper.set_state_checked(observation_state_of(&[0.5, -0.5], &[2.0, 8.0], 4), 2),
    );
    let mut observation = row(&[1.5, -1.5]);
    t.record(
        "obs.scalar.frozen.restored",
        wrapper.wrap_observation(&env, &mut observation),
    );
    t.line("obs.scalar.frozen.restored", &f32s(&flat(&observation)));

    let mut invalid = NormalizeObservation::<CounterEnv>::new().with_epsilon(0.0);
    t.record(
        "obs.scalar.epsilon.wrap",
        invalid.wrap_observation(&env, &mut row(&[1.0])),
    );
    t.record("obs.scalar.epsilon.pre_step", invalid.pre_step(&env));
    t.record("obs.scalar.epsilon.pre_reset", invalid.pre_reset(&env));
    t.record(
        "obs.scalar.epsilon.try",
        NormalizeObservation::<CounterEnv>::new().try_with_epsilon(f64::NAN),
    );

    // A degenerate frozen denominator: checked per element, so a NaN element skips it.
    let mut degenerate = NormalizeObservation::<CounterEnv>::new().with_epsilon(f64::MAX);
    t.record(
        "obs.scalar.degenerate.set_state",
        degenerate.set_state(observation_state_of(&[0.0, 0.0], &[f64::MAX, 1.0], 1)),
    );
    degenerate.set_update_running_mean(false);
    for (label, sample) in [
        ("obs.scalar.degenerate.nan", [f32::NAN, 1.0]),
        ("obs.scalar.degenerate.finite", [1.0, 1.0]),
    ] {
        let mut observation = row(&sample);
        t.record(label, degenerate.wrap_observation(&env, &mut observation));
        t.line(label, &f32s(&flat(&observation)));
    }

    // Owned (borrow-less) observations: which paths re-import.
    let owned_env = OwnedEnv::new(OwnedConfig).unwrap();
    let mut wrapper = NormalizeObservation::<OwnedEnv>::new();
    t.record(
        "obs.scalar.owned.update",
        wrapper.wrap_observation(&owned_env, &mut owned(&[1.0])),
    );
    t.record(
        "obs.scalar.owned.update.empty",
        wrapper.wrap_observation(&owned_env, &mut owned(&[])),
    );
    wrapper.set_update_running_mean(false);
    t.record(
        "obs.scalar.owned.frozen.zero_count",
        wrapper.wrap_observation(&owned_env, &mut owned(&[1.0])),
    );
    t.record(
        "obs.scalar.owned.frozen.empty",
        wrapper.wrap_observation(&owned_env, &mut owned(&[])),
    );
    t.line(
        "obs.scalar.owned.state",
        &observation_state(&wrapper.state()),
    );
}

fn vector_observation_probes(t: &mut Transcript) {
    let env = crate::sync_env_n(2, 100, VectorAutoResetMode::Disabled);
    let mut wrapper = VectorNormalizeObservation::<CounterVectorEnv>::new();
    for batch in [[1.0, -2.0, 3.5, 0.25], [-7.0, 9.0, 0.125, 1.0e6]] {
        let mut observations = row(&batch);
        t.record(
            "obs.vector.update",
            wrapper.wrap_batched_observation(&env, &mut observations),
        );
        t.line("obs.vector.update.values", &f32s(&flat(&observations)));
    }
    let mut finals = row(&[2.0, 3.0, -4.0, 5.0]);
    t.record(
        "obs.vector.final",
        wrapper.wrap_final_observations(&env, &mut finals, &[false, true]),
    );
    t.line("obs.vector.final.values", &f32s(&flat(&finals)));
    t.line("obs.vector.state", &observation_state(&wrapper.state()));

    t.record(
        "obs.vector.final.mask",
        wrapper.wrap_final_observations(&env, &mut row(&[0.0; 4]), &[true, true, true]),
    );
    for (label, batch) in [
        ("obs.vector.update.indivisible", vec![1.0, 2.0, 3.0]),
        (
            "obs.vector.update.wider",
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        ),
        ("obs.vector.update.nan", vec![1.0, 2.0, f32::NAN, 4.0]),
        (
            "obs.vector.update.nan_and_indivisible",
            vec![1.0, f32::NAN, 3.0],
        ),
        ("obs.vector.update.empty", vec![]),
    ] {
        let mut observations = row(&batch);
        t.record(
            label,
            wrapper.wrap_batched_observation(&env, &mut observations),
        );
        t.line(label, &f32s(&flat(&observations)));
    }
    t.line("obs.vector.state", &observation_state(&wrapper.state()));

    wrapper.set_update_running_mean(false);
    let mut observations = row(&[2.0, f32::NAN, f32::INFINITY, -1.0]);
    t.record(
        "obs.vector.frozen",
        wrapper.wrap_batched_observation(&env, &mut observations),
    );
    t.line("obs.vector.frozen", &f32s(&flat(&observations)));
    let mut finals = row(&[2.0, 3.0, -4.0, 5.0]);
    t.record(
        "obs.vector.frozen.final",
        wrapper.wrap_final_observations(&env, &mut finals, &[true, false]),
    );
    t.line("obs.vector.frozen.final", &f32s(&flat(&finals)));
    t.record(
        "obs.vector.frozen.wider",
        wrapper.wrap_batched_observation(&env, &mut row(&[1.0; 6])),
    );
    t.record(
        "obs.vector.frozen.mask",
        wrapper.wrap_final_observations(&env, &mut row(&[0.0; 4]), &[true]),
    );
    t.line("obs.vector.state", &observation_state(&wrapper.state()));

    t.record(
        "obs.vector.set_state.width",
        wrapper.set_state(observation_state_of(&[0.0; 3], &[0.0; 3], 0)),
    );
    t.record(
        "obs.vector.set_state_checked.zero",
        wrapper.set_state_checked(observation_state_of(&[0.0], &[0.0], 1), 0),
    );
    t.record(
        "obs.vector.set_state_checked.width",
        wrapper.set_state_checked(observation_state_of(&[0.0, 0.0], &[0.0, 0.0], 1), 3),
    );

    let mut invalid = VectorNormalizeObservation::<CounterVectorEnv>::new().with_epsilon(-1.0);
    t.record(
        "obs.vector.epsilon_before_mask",
        invalid.wrap_final_observations(&env, &mut row(&[0.0; 4]), &[true]),
    );
    t.record("obs.vector.epsilon.pre_step", invalid.pre_step(&env));
    t.record("obs.vector.epsilon.pre_reset", invalid.pre_reset(&env));

    // A degenerate frozen denominator is proven upfront for every dimension.
    let mut degenerate =
        VectorNormalizeObservation::<CounterVectorEnv>::new().with_epsilon(f64::MAX);
    t.record(
        "obs.vector.degenerate.set_state",
        degenerate.set_state(observation_state_of(&[0.0, 0.0], &[f64::MAX, 1.0], 1)),
    );
    degenerate.set_update_running_mean(false);
    t.record(
        "obs.vector.degenerate.nan",
        degenerate.wrap_batched_observation(&env, &mut row(&[f32::NAN, 1.0, f32::NAN, 1.0])),
    );
    t.record(
        "obs.vector.degenerate.unselected",
        degenerate.wrap_final_observations(&env, &mut row(&[1.0; 4]), &[false, false]),
    );

    let owned_env = SyncVectorEnv::from_envs(
        vec![
            OwnedEnv::new(OwnedConfig).unwrap(),
            OwnedEnv::new(OwnedConfig).unwrap(),
        ],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapper = VectorNormalizeObservation::<SyncVectorEnv<OwnedEnv>>::new();
    t.record(
        "obs.vector.owned.update",
        wrapper.wrap_batched_observation(&owned_env, &mut owned(&[1.0, 2.0])),
    );
    t.record(
        "obs.vector.owned.final.unselected",
        wrapper.wrap_final_observations(&owned_env, &mut owned(&[1.0, 2.0]), &[false, false]),
    );
    wrapper.set_update_running_mean(false);
    t.record(
        "obs.vector.owned.frozen.zero_count",
        wrapper.wrap_batched_observation(&owned_env, &mut owned(&[1.0, 2.0])),
    );
    t.line(
        "obs.vector.owned.state",
        &observation_state(&wrapper.state()),
    );
}

fn reward_state(state: &NormalizeRewardState) -> String {
    format!(
        "return {} mean {} m2 {} count {}",
        f64s(&[state.discounted_return]),
        f64s(&[state.mean]),
        f64s(&[state.m2]),
        state.count
    )
}

fn vector_reward_state(state: &VectorNormalizeRewardState) -> String {
    format!(
        "returns [{}] mean {} m2 {} count {}",
        f64s(&state.discounted_returns),
        f64s(&[state.mean]),
        f64s(&[state.m2]),
        state.count
    )
}

fn scalar_reward_probes(t: &mut Transcript) {
    let env = CounterEnv::with(0, 100).unwrap();
    let mut wrapper = NormalizeReward::<CounterEnv>::new().with_gamma(0.9);
    let mut rewards = Vec::new();
    for raw in [1.0_f32, -2.5, 4.0, 0.125] {
        let mut reward = raw;
        t.record(
            "reward.scalar.update",
            wrapper.wrap_reward(&env, &mut reward),
        );
        rewards.push(reward);
    }
    t.line("reward.scalar.update.values", &f32s(&rewards));
    t.line("reward.scalar.state", &reward_state(&wrapper.state()));
    t.record("reward.scalar.post_reset", wrapper.post_reset(&env));
    t.line("reward.scalar.state", &reward_state(&wrapper.state()));
    let mut reward = 3.0_f32;
    t.record(
        "reward.scalar.update",
        wrapper.wrap_reward(&env, &mut reward),
    );
    t.line("reward.scalar.update.values", &f32s(&[reward]));

    wrapper.set_update_running_mean(false);
    t.line("reward.scalar.frozen", &reward_state(&wrapper.state()));
    let mut rewards = Vec::new();
    for raw in [2.0_f32, -4.0] {
        let mut reward = raw;
        t.record(
            "reward.scalar.frozen",
            wrapper.wrap_reward(&env, &mut reward),
        );
        rewards.push(reward);
    }
    t.line("reward.scalar.frozen.values", &f32s(&rewards));
    t.record(
        "reward.scalar.frozen.set_state",
        wrapper.set_state(NormalizeRewardState {
            discounted_return: 1.5,
            mean: 0.25,
            m2: 6.0,
            count: 3,
        }),
    );
    wrapper.set_update_running_mean(false);
    t.line(
        "reward.scalar.frozen.same_mode",
        &reward_state(&wrapper.state()),
    );
    wrapper.set_update_running_mean(true);
    t.line("reward.scalar.resumed", &reward_state(&wrapper.state()));

    for (label, raw) in [
        ("reward.scalar.nan", f32::NAN),
        ("reward.scalar.inf", f32::NEG_INFINITY),
    ] {
        let mut reward = raw;
        t.record(label, wrapper.wrap_reward(&env, &mut reward));
    }
    for (label, mut invalid) in [
        (
            "reward.scalar.gamma",
            NormalizeReward::<CounterEnv>::new().with_gamma(1.0),
        ),
        (
            "reward.scalar.epsilon",
            NormalizeReward::<CounterEnv>::new().with_epsilon(-1.0),
        ),
        (
            "reward.scalar.gamma_before_epsilon",
            NormalizeReward::<CounterEnv>::new()
                .with_gamma(f64::NAN)
                .with_epsilon(0.0),
        ),
    ] {
        let mut reward = f32::NAN;
        t.record(label, invalid.wrap_reward(&env, &mut reward));
        t.record(label, invalid.pre_step(&env));
        t.record(label, invalid.pre_reset(&env));
        t.record(label, invalid.post_reset(&env));
    }
    t.record(
        "reward.scalar.try_gamma",
        NormalizeReward::<CounterEnv>::new().try_with_gamma(-0.5),
    );
    t.record(
        "reward.scalar.try_epsilon",
        NormalizeReward::<CounterEnv>::new().try_with_epsilon(f64::INFINITY),
    );

    let mut overflow = NormalizeReward::<CounterEnv>::new().with_epsilon(1.0e-300);
    let mut reward = 1.0_f32;
    t.record(
        "reward.scalar.overflow",
        overflow.wrap_reward(&env, &mut reward),
    );
    t.line("reward.scalar.overflow", &reward_state(&overflow.state()));

    for (label, state) in [
        (
            "reward.scalar.set_state.nan_return",
            NormalizeRewardState {
                discounted_return: f64::NAN,
                mean: 0.0,
                m2: 0.0,
                count: 1,
            },
        ),
        (
            "reward.scalar.set_state.zero_count_return",
            NormalizeRewardState {
                discounted_return: 1.0,
                mean: 0.0,
                m2: 0.0,
                count: 0,
            },
        ),
        (
            "reward.scalar.set_state.zero_count_mean",
            NormalizeRewardState {
                discounted_return: 0.0,
                mean: 1.0,
                m2: 0.0,
                count: 0,
            },
        ),
        (
            "reward.scalar.set_state.negative_m2",
            NormalizeRewardState {
                discounted_return: 0.0,
                mean: 0.0,
                m2: -1.0,
                count: 2,
            },
        ),
    ] {
        t.record(label, wrapper.set_state(state));
    }
    t.line("reward.scalar.state", &reward_state(&wrapper.state()));
}

fn vector_reward_probes(t: &mut Transcript) {
    for mode in [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep] {
        let wrapper = VectorNormalizeReward::new().with_gamma(0.9);
        let mut vector = WrappedVectorEnv::new(crate::split_env(2, 3, mode), wrapper);
        vector.reset(VectorResetOptions::new()).unwrap();
        for step in 0..6 {
            if step == 4 {
                // The public field, not `with_wrapper_mut`, which would invalidate the provider.
                vector.wrapper.set_update_running_mean(false);
            }
            let result = vector.step(crate::actions(&[0, 0]));
            let rewards = result
                .as_ref()
                .map(|step| f32s(&step.rewards))
                .unwrap_or_default();
            t.record("reward.vector.step", result);
            t.line("reward.vector.step.values", &rewards);
            let state = vector.wrapper.state();
            t.line("reward.vector.state", &vector_reward_state(&state));
        }
    }

    let env = crate::sync_env_n(2, 100, VectorAutoResetMode::Disabled);
    let mut wrapper = VectorNormalizeReward::<CounterVectorEnv>::new();
    t.record(
        "reward.vector.set_state_checked.zero",
        wrapper.set_state_checked(
            VectorNormalizeRewardState {
                discounted_returns: vec![],
                mean: 0.0,
                m2: 0.0,
                count: 0,
            },
            0,
        ),
    );
    t.record(
        "reward.vector.set_state_checked.width",
        wrapper.set_state_checked(
            VectorNormalizeRewardState {
                discounted_returns: vec![0.0; 3],
                mean: 0.0,
                m2: 0.0,
                count: 0,
            },
            2,
        ),
    );
    for (label, returns, count) in [
        ("reward.vector.set_state.nan", vec![0.0, f64::NAN, 0.0], 1),
        ("reward.vector.set_state.zero_count", vec![0.0, 0.0, 1.0], 0),
        ("reward.vector.set_state.ok", vec![1.0, 2.0, 3.0], 2),
        ("reward.vector.set_state.width", vec![1.0, 2.0], 2),
    ] {
        t.record(
            label,
            wrapper.set_state(VectorNormalizeRewardState {
                discounted_returns: returns,
                mean: 0.5,
                m2: 1.0,
                count,
            }),
        );
    }
    t.record("reward.vector.workers.pre_step", wrapper.pre_step(&env));
    t.record("reward.vector.workers.pre_reset", wrapper.pre_reset(&env));
    t.line(
        "reward.vector.state",
        &vector_reward_state(&wrapper.state()),
    );

    let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let step = env.step(crate::actions(&[0, 0])).unwrap();
    for (label, rewards, epsilon) in [
        ("reward.vector.nan_lane", [1.0, f32::NAN], 1.0e-8),
        ("reward.vector.overflow_lane", [1.0, 1.0], 1.0e-300),
        ("reward.vector.lanes", [1.0, -2.0], 1.0e-8),
    ] {
        let mut wrapper = VectorNormalizeReward::new().with_epsilon(epsilon);
        let mut step = clone_step(&step);
        step.rewards = rewards.to_vec();
        t.record(label, wrapper.wrap_step_return(&env, &mut step));
        t.line(label, &f32s(&step.rewards));
        t.line(label, &vector_reward_state(&wrapper.state()));
    }
    let mut invalid = VectorNormalizeReward::<CounterVectorEnv>::new()
        .with_gamma(2.0)
        .with_epsilon(0.0);
    t.record("reward.vector.config.pre_step", invalid.pre_step(&env));
    let mut step = clone_step(&step);
    t.record(
        "reward.vector.config.step",
        invalid.wrap_step_return(&env, &mut step),
    );
    t.record(
        "reward.vector.try_gamma",
        VectorNormalizeReward::<CounterVectorEnv>::new().try_with_gamma(1.0),
    );
    t.record(
        "reward.vector.try_epsilon",
        VectorNormalizeReward::<CounterVectorEnv>::new().try_with_epsilon(0.0),
    );
}

fn episode_entry(entry: Option<&InfoValue>) -> String {
    match entry {
        Some(InfoValue::Map(episode)) => format!(
            "r {} l {:?}",
            match episode.get("r") {
                Some(InfoValue::F64(value)) => f64s(&[*value]),
                other => format!("{other:?}"),
            },
            episode.get("l")
        ),
        other => format!("{other:?}"),
    }
}

fn clone_step(step: &VectorStepReturn<CounterVectorEnv>) -> VectorStepReturn<CounterVectorEnv> {
    VectorStepReturn {
        observations: step.observations.clone(),
        rewards: step.rewards.clone(),
        terminations: step.terminations.clone(),
        truncations: step.truncations.clone(),
        infos: step.infos.clone(),
        auto_reset_mask: step.auto_reset_mask.clone(),
        final_observation_mask: step.final_observation_mask.clone(),
        final_observations: step.final_observations.clone(),
        final_infos: step.final_infos.clone(),
    }
}

fn scalar_episode_probes(t: &mut Transcript) {
    let env = CounterEnv::with(0, 100).unwrap();
    let mut wrapper = RecordEpisodeStatistics::<CounterEnv>::new();
    for (label, episode_return, episode_length) in [
        ("episode.scalar.set_state.zero_length", 1.0, 0),
        ("episode.scalar.set_state.nan", f64::NAN, 0),
        ("episode.scalar.set_state.inf", f64::INFINITY, 2),
        ("episode.scalar.set_state.exhausted", 2.0, u64::MAX),
    ] {
        t.record(
            label,
            wrapper.set_state(RecordEpisodeStatisticsState {
                episode_return,
                episode_length,
            }),
        );
    }
    t.record("episode.scalar.exhausted.pre_step", wrapper.pre_step(&env));
    t.record(
        "episode.scalar.exhausted.post_step",
        wrapper.post_step(&env),
    );
    t.record("episode.scalar.post_reset", wrapper.post_reset(&env));

    let terminal = |reward: f32, info: Info| StepReturn::<CounterEnv> {
        observation: row(&[0.0]),
        reward,
        terminated: true,
        truncated: false,
        info,
    };
    let mut provider_info = Info::new();
    provider_info.insert("episode", "provider");
    t.record(
        "episode.scalar.present",
        wrapper.wrap_step_return(&env, &mut terminal(1.0, provider_info)),
    );
    for reward in [0.5_f32, 2.25] {
        t.record("episode.scalar.post_step", wrapper.post_step(&env));
        let mut reward = reward;
        t.record(
            "episode.scalar.reward",
            wrapper.wrap_reward(&env, &mut reward),
        );
    }
    t.record("episode.scalar.post_step", wrapper.post_step(&env));
    let mut step = terminal(f32::NAN, Info::new());
    t.record(
        "episode.scalar.report",
        wrapper.wrap_step_return(&env, &mut step),
    );
    t.line(
        "episode.scalar.report",
        &episode_entry(step.info.get("episode")),
    );
}

fn vector_episode_probes(t: &mut Transcript) {
    let env = crate::sync_env_n(2, 100, VectorAutoResetMode::Disabled);
    let mut wrapper = VectorRecordEpisodeStatistics::<CounterVectorEnv>::new();
    for (label, returns, lengths) in [
        (
            "episode.vector.set_state.inconsistent",
            vec![0.0, 0.0],
            vec![0, 0, 0],
        ),
        (
            "episode.vector.set_state.zero_length",
            vec![0.0, 1.0, f64::NAN],
            vec![0, 0, 0],
        ),
        (
            "episode.vector.set_state.ok",
            vec![0.0, f64::NEG_INFINITY, 2.0],
            vec![0, 3, 4],
        ),
        ("episode.vector.set_state.width", vec![0.0, 0.0], vec![0, 0]),
    ] {
        t.record(
            label,
            wrapper.set_state(VectorRecordEpisodeStatisticsState {
                episode_returns: returns,
                episode_lengths: lengths,
            }),
        );
    }
    t.record("episode.vector.workers.pre_step", wrapper.pre_step(&env));
    t.record("episode.vector.workers.pre_reset", wrapper.pre_reset(&env));

    let mut env = crate::split_env(1, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let step = env.step(crate::actions(&[0, 0])).unwrap();
    let mut wrapper = VectorRecordEpisodeStatistics::<CounterVectorEnv>::new();
    wrapper
        .set_state(VectorRecordEpisodeStatisticsState {
            episode_returns: vec![1.0, 2.0],
            episode_lengths: vec![1, u64::MAX],
        })
        .unwrap();
    t.record(
        "episode.vector.exhausted",
        wrapper.wrap_step_return(&env, &mut clone_step(&step)),
    );
    let mut wrapper = VectorRecordEpisodeStatistics::<CounterVectorEnv>::new();
    let mut present = clone_step(&step);
    let mut provider_info = Info::new();
    provider_info.insert("episode", "provider");
    present.infos.insert_worker_info(1, provider_info).unwrap();
    t.record(
        "episode.vector.present",
        wrapper.wrap_step_return(&env, &mut present),
    );
    let mut reported = step;
    reported.rewards = vec![0.75, f32::NAN];
    t.record(
        "episode.vector.report",
        wrapper.wrap_step_return(&env, &mut reported),
    );
    let column = reported.infos.get("episode");
    for lane in 0..2 {
        let entry = column.and_then(|column| column[lane].as_ref());
        t.line("episode.vector.report", &episode_entry(entry));
    }
    let state = wrapper.state();
    t.line(
        "episode.vector.state",
        &format!(
            "returns [{}] lengths {:?}",
            f64s(&state.episode_returns),
            state.episode_lengths
        ),
    );
}

/// One randomized field, so every drawn level is a single visible number.
#[derive(Clone, Debug, PartialEq)]
struct LevelParams {
    gain: f64,
}

const LEVEL_FIELDS: &[ParamField] = &[ParamField::new("gain", ParamKind::F64, 1.0, (0.1, 10.0))];

impl EnvParams for LevelParams {
    fn schema() -> ParamSchema {
        ParamSchema::new(LEVEL_FIELDS)
    }

    fn defaults() -> Self {
        Self { gain: 1.0 }
    }

    fn to_values(&self) -> Vec<f64> {
        vec![self.gain]
    }

    fn from_values(values: &[f64]) -> GymnasiumResult<Self> {
        Ok(Self { gain: values[0] })
    }
}

#[derive(Clone, Copy)]
struct LevelConfig;

impl EnvConfig for LevelConfig {}

/// Two-step episodes over one [`LevelParams`]. Its reset applies a request's parameter map
/// itself and refuses unknown option keys, and its candidate validation panics on a
/// three-element initial state.
struct LevelEnv {
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    params: LevelParams,
    steps: usize,
}

impl LevelEnv {
    fn observation(&self) -> Obs {
        row(&[self.params.gain as f32])
    }
}

impl Env for LevelEnv {
    type DType = f32;
    type TensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = LevelConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            params: LevelParams::defaults(),
            steps: 0,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        self.steps += 1;
        Ok(StepReturn {
            observation: self.observation(),
            reward: 1.0,
            terminated: self.steps >= 2,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_with(ResetOptions::new())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        use gymnasium_core::ParamWritePolicy;

        let request = options.native_scalar_reset()?;
        if let Some(map) = request.params {
            let mut params = self.params.clone();
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
            self.set_params(params)?;
        }
        self.steps = 0;
        Ok(ResetReturn {
            observation: self.observation(),
            info: Info::new(),
        })
    }
}

impl ParameterizedEnv for LevelEnv {
    type Params = LevelParams;

    fn params(&self) -> &Self::Params {
        &self.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        assert!(
            initial_state.is_none_or(|state| state.len() != 3),
            "level candidate validation panicked"
        );
        self.validate_params(params)
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.params = params;
        Ok(())
    }
}

fn level_env() -> LevelEnv {
    LevelEnv::new(LevelConfig).expect("level env")
}

fn gain_sampler() -> ParamSampler<LevelParams> {
    ParamSampler::new()
        .with(
            "gain",
            ParamDistribution::Uniform {
                low: 0.5,
                high: 2.0,
            },
        )
        .expect("gain sampler")
}

fn gain_map(gain: f64) -> BTreeMap<String, InfoValue> {
    BTreeMap::from([("gain".to_string(), InfoValue::F64(gain))])
}

fn malformed_params() -> ResetOptions {
    ResetOptions::new().with_info(BTreeMap::from([(
        "params".to_string(),
        InfoValue::F64(1.0),
    )]))
}

fn custom_key() -> ResetOptions {
    ResetOptions::new().with_info(BTreeMap::from([(
        "custom".to_string(),
        InfoValue::F64(1.0),
    )]))
}

fn scalar_randomization_probes(t: &mut Transcript) {
    for (sampler, prefix) in [
        (gain_sampler(), "dr.scalar"),
        (ParamSampler::new(), "dr.scalar.empty"),
    ] {
        let mut env = DomainRandomization::new(level_env(), sampler);
        for (label, options) in [
            ("seeded", ResetOptions::new().with_seed(7)),
            ("unseeded", ResetOptions::new()),
            ("overlay", ResetOptions::new().with_params(gain_map(3.0))),
            (
                "out_of_range",
                ResetOptions::new().with_params(gain_map(50.0)),
            ),
            (
                "validation_panic",
                ResetOptions::new().with_initial_state([1.0, 2.0, 3.0]),
            ),
            ("malformed", malformed_params()),
            ("custom_key", custom_key()),
            ("recovered", ResetOptions::new()),
            ("reseeded", ResetOptions::new().with_seed(7)),
        ] {
            let result = env.reset_with(options);
            t.record(&format!("{prefix}.{label}"), result);
            t.line(
                &format!("{prefix}.{label}.level"),
                &format!("{} {:?}", f64s(&[env.params().gain]), env.disposition()),
            );
        }
    }
}

fn vector_gains(vector: &VectorDomainRandomization<LevelEnv>) -> String {
    let gains = (0..vector.num_envs())
        .map(|lane| vector.worker_params(lane).expect("lane params").gain)
        .collect::<Vec<_>>();
    f64s(&gains)
}

fn vector_randomization_probes(t: &mut Transcript) {
    for (mode, prefix) in [
        (VectorAutoResetMode::NextStep, "dr.vector.next_step"),
        (VectorAutoResetMode::SameStep, "dr.vector.same_step"),
    ] {
        let envs =
            SyncVectorEnv::from_envs(vec![level_env(), level_env()], mode).expect("level vector");
        let mut vector = VectorDomainRandomization::new(envs, gain_sampler()).expect("randomizer");
        let resets = [
            ("seeded", VectorResetOptions::new().with_base_seed(7)),
            ("unseeded", VectorResetOptions::new()),
            (
                "masked_seed",
                VectorResetOptions::new()
                    .with_reset_mask([false, true])
                    .with_worker_options(vec![
                        ResetOptions::new(),
                        ResetOptions::new().with_seed(11),
                    ]),
            ),
            (
                "overlay",
                VectorResetOptions::new().with_worker_options(vec![
                    ResetOptions::new().with_params(gain_map(3.0)),
                    ResetOptions::new(),
                ]),
            ),
            (
                "validation_panic",
                VectorResetOptions::new().with_worker_options(vec![
                    ResetOptions::new(),
                    ResetOptions::new().with_initial_state([1.0, 2.0, 3.0]),
                ]),
            ),
            (
                "malformed",
                VectorResetOptions::new()
                    .with_worker_options(vec![ResetOptions::new(), malformed_params()]),
            ),
            (
                "out_of_range",
                VectorResetOptions::new().with_worker_options(vec![
                    ResetOptions::new().with_params(gain_map(50.0)),
                    ResetOptions::new(),
                ]),
            ),
            ("recovered", VectorResetOptions::new()),
        ];
        for (label, options) in resets {
            let result = vector.reset(options);
            t.record(&format!("{prefix}.{label}"), result);
            t.line(&format!("{prefix}.{label}.levels"), &vector_gains(&vector));
        }
        // Episodes end every second step, so automatic resets draw from the same stream.
        for step in 0..5 {
            let result = vector.step(crate::actions(&[0, 0]));
            t.record(&format!("{prefix}.step{step}"), result);
            t.line(
                &format!("{prefix}.step{step}.levels"),
                &vector_gains(&vector),
            );
        }
    }
}

fn transcript() -> Vec<String> {
    let mut t = Transcript::default();
    scalar_observation_probes(&mut t);
    vector_observation_probes(&mut t);
    scalar_reward_probes(&mut t);
    vector_reward_probes(&mut t);
    scalar_episode_probes(&mut t);
    vector_episode_probes(&mut t);
    scalar_randomization_probes(&mut t);
    vector_randomization_probes(&mut t);
    t.0
}

const EXPECTED: &[&str] = &[
    "obs.scalar.update: ok",
    "obs.scalar.update.values: 00000000 00000000",
    "obs.scalar.update: ok",
    "obs.scalar.update.values: 3f800000 3f800000",
    "obs.scalar.update: ok",
    "obs.scalar.update.values: bfb04174 3fb1984d",
    "obs.scalar.update: ok",
    "obs.scalar.update.values: 3e3cb1a8 3fddb3d7",
    "obs.scalar.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.scalar.update.wider: ValueError(\"RunningMeanStd dimensionality mismatch: expected 2 element(s), got 3\")",
    "obs.scalar.update.wider: 3f800000 40000000 40400000",
    "obs.scalar.update.empty: ValueError(\"NormalizeObservation dimensionality mismatch: wrapper expects 2 element(s), got 0\")",
    "obs.scalar.update.empty: ",
    "obs.scalar.update.nan_and_wider: ValueError(\"NormalizeObservation sample value at index 1 must be finite\")",
    "obs.scalar.update.nan_and_wider: 3f800000 nan 40400000",
    "obs.scalar.update.inf: ValueError(\"NormalizeObservation sample value at index 0 must be finite\")",
    "obs.scalar.update.inf: 7f800000 00000000",
    "obs.scalar.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.scalar.frozen.mode: false",
    "obs.scalar.frozen: ok",
    "obs.scalar.frozen: 3f2a3c1a nan",
    "obs.scalar.frozen.inf: ok",
    "obs.scalar.frozen.inf: 7f800000 bf13cdbf",
    "obs.scalar.frozen.wider: ValueError(\"NormalizeObservation dimensionality mismatch: wrapper expects 2 element(s), got 3\")",
    "obs.scalar.frozen.wider: 3f800000 40000000 40400000",
    "obs.scalar.frozen.empty: ValueError(\"NormalizeObservation dimensionality mismatch: wrapper expects 2 element(s), got 0\")",
    "obs.scalar.frozen.empty: ",
    "obs.scalar.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.scalar.set_state.width: ValueError(\"NormalizeObservationState dimensionality mismatch: wrapper expects 2 element(s), state has 3\")",
    "obs.scalar.set_state.parts: ValueError(\"RunningMeanStd is internally inconsistent: mean has 2 element(s) but m2 has 1\")",
    "obs.scalar.set_state.nan_mean: ValueError(\"RunningMeanStd mean at index 0 must be finite\")",
    "obs.scalar.set_state.negative_m2: ValueError(\"RunningMeanStd m2 at index 1 must be finite and non-negative\")",
    "obs.scalar.set_state.zero_count: ValueError(\"RunningMeanStd count is zero but mean/m2 are non-zero\")",
    "obs.scalar.set_state.no_dims: ValueError(\"RunningMeanStd count is non-zero but no dimensions are established\")",
    "obs.scalar.set_state_checked.zero: ValueError(\"NormalizeObservation set_state_checked expects a non-zero observation width\")",
    "obs.scalar.set_state_checked.width: ValueError(\"NormalizeObservationState dimensionality mismatch: caller declared 3 element(s), state has 2\")",
    "obs.scalar.set_state_checked.ok: ok",
    "obs.scalar.frozen.restored: ok",
    "obs.scalar.frozen.restored: 3fb504f3 bf3504f3",
    "obs.scalar.epsilon.wrap: ValueError(\"normalizer epsilon must be finite and greater than zero, got 0\")",
    "obs.scalar.epsilon.pre_step: ValueError(\"normalizer epsilon must be finite and greater than zero, got 0\")",
    "obs.scalar.epsilon.pre_reset: ValueError(\"normalizer epsilon must be finite and greater than zero, got 0\")",
    "obs.scalar.epsilon.try: ValueError(\"normalizer epsilon must be finite and greater than zero, got NaN\")",
    "obs.scalar.degenerate.set_state: ok",
    "obs.scalar.degenerate.nan: ok",
    "obs.scalar.degenerate.nan: nan 00000000",
    "obs.scalar.degenerate.finite: ValueError(\"NormalizeObservation frozen statistics produced a non-finite or non-positive denominator\")",
    "obs.scalar.degenerate.finite: 3f800000 3f800000",
    "obs.scalar.owned.update: ValueError(\"re-import attempted\")",
    "obs.scalar.owned.update.empty: ok",
    "obs.scalar.owned.frozen.zero_count: ValueError(\"re-import attempted\")",
    "obs.scalar.owned.frozen.empty: ok",
    "obs.scalar.owned.state: mean [] m2 [] count 0",
    "obs.vector.update: ok",
    "obs.vector.update.values: bf800000 bf800000 3f800000 3f800000",
    "obs.vector.update: ok",
    "obs.vector.update.values: bfd23acd bf13cc3b 3e3cb1a8 3fddb3d7",
    "obs.vector.final: ok",
    "obs.vector.final.values: 40000000 40400000 bf5f8fb3 bf13ccd6",
    "obs.vector.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.vector.final.mask: ValueError(\"VectorNormalizeObservation final-observation mask has 3 element(s), expected 2\")",
    "obs.vector.update.indivisible: ValueError(\"VectorNormalizeObservation expects a batched observation whose element count is divisible by num_envs (2), got 3 element(s)\")",
    "obs.vector.update.indivisible: 3f800000 40000000 40400000",
    "obs.vector.update.wider: ValueError(\"VectorNormalizeObservation dimensionality mismatch: expected 2 element(s) per worker row, got 3\")",
    "obs.vector.update.wider: 3f800000 40000000 40400000 40800000 40a00000 40c00000",
    "obs.vector.update.nan: ValueError(\"VectorNormalizeObservation sample value at index 2 must be finite\")",
    "obs.vector.update.nan: 3f800000 40000000 nan 40800000",
    "obs.vector.update.nan_and_indivisible: ValueError(\"VectorNormalizeObservation sample value at index 1 must be finite\")",
    "obs.vector.update.nan_and_indivisible: 3f800000 nan 40400000",
    "obs.vector.update.empty: ValueError(\"VectorNormalizeObservation dimensionality mismatch: expected 2 element(s) per worker row, got 0\")",
    "obs.vector.update.empty: ",
    "obs.vector.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.vector.frozen: ok",
    "obs.vector.frozen: 3f2a3c1a nan 7f800000 bf13cdbf",
    "obs.vector.frozen.final: ok",
    "obs.vector.frozen.final: 3f2a3c1a bf13cd24 c0800000 40a00000",
    "obs.vector.frozen.wider: ValueError(\"VectorNormalizeObservation dimensionality mismatch: expected 2 element(s) per worker row, got 3\")",
    "obs.vector.frozen.mask: ValueError(\"VectorNormalizeObservation final-observation mask has 1 element(s), expected 2\")",
    "obs.vector.state: mean [bfe3000000000001 410e848e80000000] m2 [404e6d8000000000 4265d3e88f83fd80] count 4",
    "obs.vector.set_state.width: ValueError(\"NormalizeObservationState dimensionality mismatch: wrapper expects 2 element(s), state has 3\")",
    "obs.vector.set_state_checked.zero: ValueError(\"VectorNormalizeObservation set_state_checked expects a non-zero observation width\")",
    "obs.vector.set_state_checked.width: ValueError(\"NormalizeObservationState dimensionality mismatch: caller declared 3 element(s) per worker row, state has 2\")",
    "obs.vector.epsilon_before_mask: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "obs.vector.epsilon.pre_step: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "obs.vector.epsilon.pre_reset: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "obs.vector.degenerate.set_state: ok",
    "obs.vector.degenerate.nan: ValueError(\"VectorNormalizeObservation frozen statistics produced a non-finite or non-positive denominator\")",
    "obs.vector.degenerate.unselected: ValueError(\"VectorNormalizeObservation frozen statistics produced a non-finite or non-positive denominator\")",
    "obs.vector.owned.update: ValueError(\"re-import attempted\")",
    "obs.vector.owned.final.unselected: ok",
    "obs.vector.owned.frozen.zero_count: ok",
    "obs.vector.owned.state: mean [] m2 [] count 0",
    "reward.scalar.update: ok",
    "reward.scalar.update: ok",
    "reward.scalar.update: ok",
    "reward.scalar.update: ok",
    "reward.scalar.update.values: 461c4000 bff62762 40153117 3d990114",
    "reward.scalar.state: return 40036e978d4fdf3b mean 3ff18e5604189374 m2 40266547735c182e count 4",
    "reward.scalar.post_reset: ok",
    "reward.scalar.state: return 0000000000000000 mean 3ff18e5604189374 m2 40266547735c182e count 4",
    "reward.scalar.update: ok",
    "reward.scalar.update.values: 3fe4b746",
    "reward.scalar.frozen: return 0000000000000000 mean 3ff7a5119ce075f6 m2 402c3037f1081578 count 5",
    "reward.scalar.frozen: ok",
    "reward.scalar.frozen: ok",
    "reward.scalar.frozen.values: 3f987a2e c0187a2e",
    "reward.scalar.frozen.set_state: ok",
    "reward.scalar.frozen.same_mode: return 3ff8000000000000 mean 3fd0000000000000 m2 4018000000000000 count 3",
    "reward.scalar.resumed: return 0000000000000000 mean 3fd0000000000000 m2 4018000000000000 count 3",
    "reward.scalar.nan: ValueError(\"NormalizeReward reward must be finite\")",
    "reward.scalar.inf: ValueError(\"NormalizeReward reward must be finite\")",
    "reward.scalar.gamma: ValueError(\"normalizer gamma must be within [0, 1), got 1\")",
    "reward.scalar.gamma: ValueError(\"normalizer gamma must be within [0, 1), got 1\")",
    "reward.scalar.gamma: ValueError(\"normalizer gamma must be within [0, 1), got 1\")",
    "reward.scalar.gamma: ValueError(\"normalizer gamma must be within [0, 1), got 1\")",
    "reward.scalar.epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "reward.scalar.epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "reward.scalar.epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "reward.scalar.epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got -1\")",
    "reward.scalar.gamma_before_epsilon: ValueError(\"normalizer gamma must be within [0, 1), got NaN\")",
    "reward.scalar.gamma_before_epsilon: ValueError(\"normalizer gamma must be within [0, 1), got NaN\")",
    "reward.scalar.gamma_before_epsilon: ValueError(\"normalizer gamma must be within [0, 1), got NaN\")",
    "reward.scalar.gamma_before_epsilon: ValueError(\"normalizer gamma must be within [0, 1), got NaN\")",
    "reward.scalar.try_gamma: ValueError(\"normalizer gamma must be within [0, 1), got -0.5\")",
    "reward.scalar.try_epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got inf\")",
    "reward.scalar.overflow: ValueError(\"NormalizeReward normalized reward became non-finite\")",
    "reward.scalar.overflow: return 0000000000000000 mean 0000000000000000 m2 0000000000000000 count 0",
    "reward.scalar.set_state.nan_return: ValueError(\"NormalizeReward discounted return must be finite\")",
    "reward.scalar.set_state.zero_count_return: ValueError(\"NormalizeReward count is zero but discounted return is non-zero\")",
    "reward.scalar.set_state.zero_count_mean: ValueError(\"RunningMeanStd count is zero but mean/m2 are non-zero\")",
    "reward.scalar.set_state.negative_m2: ValueError(\"RunningMeanStd m2 at index 0 must be finite and non-negative\")",
    "reward.scalar.state: return 0000000000000000 mean 3fd0000000000000 m2 4018000000000000 count 3",
    "reward.vector.step: ok",
    "reward.vector.step.values: 461c4000 461c4000",
    "reward.vector.state: returns [3ff0000000000000 3ff0000000000000] mean 3ff0000000000000 m2 0000000000000000 count 2",
    "reward.vector.step: ok",
    "reward.vector.step.values: 400ee8f6 4006bca2",
    "reward.vector.state: returns [0000000000000000 4007333333333333] mean 3fff333333333333 m2 400ce147ae147ae0 count 4",
    "reward.vector.step: ok",
    "reward.vector.step.values: 00000000 3fe2daa1",
    "reward.vector.state: returns [0000000000000000 0000000000000000] mean 400574bc6a7ef9db m2 402ca72862f5989b count 5",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3f198512 00000000",
    "reward.vector.state: returns [3ff0000000000000 0000000000000000] mean 4003369d0369d036 m2 4030af2015d867c2 count 6",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3f998512 3f198512",
    "reward.vector.state: returns [0000000000000000 0000000000000000] mean 4003369d0369d036 m2 4030af2015d867c2 count 6",
    "reward.vector.step: ok",
    "reward.vector.step.values: 00000000 3f998512",
    "reward.vector.state: returns [0000000000000000 0000000000000000] mean 4003369d0369d036 m2 4030af2015d867c2 count 6",
    "reward.vector.step: ok",
    "reward.vector.step.values: 461c4000 461c4000",
    "reward.vector.state: returns [3ff0000000000000 3ff0000000000000] mean 3ff0000000000000 m2 0000000000000000 count 2",
    "reward.vector.step: ok",
    "reward.vector.step.values: 400ee8f6 4006bca2",
    "reward.vector.state: returns [0000000000000000 4007333333333333] mean 3fff333333333333 m2 400ce147ae147ae0 count 4",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3f8983e5 3fe6479b",
    "reward.vector.state: returns [3ff0000000000000 0000000000000000] mean 4003369d0369d036 m2 4030af2015d867c3 count 6",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3fa4c5c7 3f27048f",
    "reward.vector.state: returns [0000000000000000 3ff0000000000000] mean 40024f5c28f5c28e m2 4032cb8adab9f558 count 8",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3f27048f 3fa7048f",
    "reward.vector.state: returns [0000000000000000 0000000000000000] mean 40024f5c28f5c28e m2 4032cb8adab9f558 count 8",
    "reward.vector.step: ok",
    "reward.vector.step.values: 3fa7048f 3ffa86d7",
    "reward.vector.state: returns [0000000000000000 0000000000000000] mean 40024f5c28f5c28e m2 4032cb8adab9f558 count 8",
    "reward.vector.set_state_checked.zero: ValueError(\"VectorNormalizeReward set_state_checked expects a non-zero worker count\")",
    "reward.vector.set_state_checked.width: ValueError(\"VectorNormalizeRewardState width mismatch: caller declared 2 vector worker(s), state has 3 discounted return(s)\")",
    "reward.vector.set_state.nan: ValueError(\"VectorNormalizeReward discounted return at index 1 must be finite\")",
    "reward.vector.set_state.zero_count: ValueError(\"VectorNormalizeReward count is zero but a discounted return is non-zero\")",
    "reward.vector.set_state.ok: ok",
    "reward.vector.set_state.width: ValueError(\"VectorNormalizeReward state has 2 discounted return(s) but this wrapper is established for 3 vector worker(s)\")",
    "reward.vector.workers.pre_step: ValueError(\"VectorNormalizeReward is established for 3 vector worker(s), got 2\")",
    "reward.vector.workers.pre_reset: ValueError(\"VectorNormalizeReward is established for 3 vector worker(s), got 2\")",
    "reward.vector.state: returns [3ff0000000000000 4000000000000000 4008000000000000] mean 3fe0000000000000 m2 3ff0000000000000 count 2",
    "reward.vector.nan_lane: ValueError(\"VectorNormalizeReward reward at index 1 must be finite\")",
    "reward.vector.nan_lane: 3f800000 nan",
    "reward.vector.nan_lane: returns [] mean 0000000000000000 m2 0000000000000000 count 0",
    "reward.vector.overflow_lane: ValueError(\"VectorNormalizeReward normalized reward at index 0 became non-finite\")",
    "reward.vector.overflow_lane: 3f800000 3f800000",
    "reward.vector.overflow_lane: returns [] mean 0000000000000000 m2 0000000000000000 count 0",
    "reward.vector.lanes: ok",
    "reward.vector.lanes: 461c4000 bfaaaaab",
    "reward.vector.lanes: returns [3ff0000000000000 c000000000000000] mean bfe0000000000000 m2 4012000000000000 count 2",
    "reward.vector.config.pre_step: ValueError(\"normalizer gamma must be within [0, 1), got 2\")",
    "reward.vector.config.step: ValueError(\"normalizer gamma must be within [0, 1), got 2\")",
    "reward.vector.try_gamma: ValueError(\"normalizer gamma must be within [0, 1), got 1\")",
    "reward.vector.try_epsilon: ValueError(\"normalizer epsilon must be finite and greater than zero, got 0\")",
    "episode.scalar.set_state.zero_length: ValueError(\"RecordEpisodeStatistics episode length is zero but the episode return is non-zero\")",
    "episode.scalar.set_state.nan: ValueError(\"RecordEpisodeStatistics episode length is zero but the episode return is non-zero\")",
    "episode.scalar.set_state.inf: ok",
    "episode.scalar.set_state.exhausted: ok",
    "episode.scalar.exhausted.pre_step: ValueError(\"RecordEpisodeStatistics episode length exhausted\")",
    "episode.scalar.exhausted.post_step: ValueError(\"RecordEpisodeStatistics episode length exhausted\")",
    "episode.scalar.post_reset: ok",
    "episode.scalar.present: ValueError(\"RecordEpisodeStatistics cannot add `episode`: the step info already has it\")",
    "episode.scalar.post_step: ok",
    "episode.scalar.reward: ok",
    "episode.scalar.post_step: ok",
    "episode.scalar.reward: ok",
    "episode.scalar.post_step: ok",
    "episode.scalar.report: ok",
    "episode.scalar.report: r nan l Some(U64(3))",
    "episode.vector.set_state.inconsistent: ValueError(\"VectorRecordEpisodeStatistics state is internally inconsistent: 2 episode return(s) but 3 episode length(s)\")",
    "episode.vector.set_state.zero_length: ValueError(\"VectorRecordEpisodeStatistics lane 1 episode length is zero but its episode return is non-zero\")",
    "episode.vector.set_state.ok: ok",
    "episode.vector.set_state.width: ValueError(\"VectorRecordEpisodeStatistics state has 2 lane(s) but this wrapper is established for 3 vector worker(s)\")",
    "episode.vector.workers.pre_step: ValueError(\"VectorRecordEpisodeStatistics is established for 3 vector worker(s), got 2\")",
    "episode.vector.workers.pre_reset: ValueError(\"VectorRecordEpisodeStatistics is established for 3 vector worker(s), got 2\")",
    "episode.vector.exhausted: ValueError(\"VectorRecordEpisodeStatistics episode length exhausted at lane 1\")",
    "episode.vector.present: ValueError(\"VectorRecordEpisodeStatistics cannot add `episode`: the step infos already have it\")",
    "episode.vector.report: ok",
    "episode.vector.report: r 3fe8000000000000 l Some(U64(1))",
    "episode.vector.report: None",
    "episode.vector.state: returns [3fe8000000000000 nan] lengths [1, 1]",
    "dr.scalar.seeded: ok",
    "dr.scalar.seeded.level: 3fe8a726372802dd Unchanged",
    "dr.scalar.unseeded: ok",
    "dr.scalar.unseeded.level: 3fe3f0a30c2920d6 Unchanged",
    "dr.scalar.overlay: ok",
    "dr.scalar.overlay.level: 4008000000000000 Unchanged",
    "dr.scalar.out_of_range: ValueError(\"parameter `gain` is outside its domain [0.1, 10]: 50\")",
    "dr.scalar.out_of_range.level: 4008000000000000 Unchanged",
    "dr.scalar.validation_panic: ValueError(\"reset provider panicked: level candidate validation panicked\")",
    "dr.scalar.validation_panic.level: 4008000000000000 Unchanged",
    "dr.scalar.malformed: ValueError(\"reset option `params` must be a map of parameter names to values, got F64(1.0)\")",
    "dr.scalar.malformed.level: 4008000000000000 Unchanged",
    "dr.scalar.custom_key: EnvironmentOperationError { operation: Reset, disposition: ProviderUnknown, source: UnsupportedResetOptions { seed_requested: false, info_keys: [\"custom\"] } }",
    "dr.scalar.custom_key.level: 3ff8367d57446c20 ProviderUnknown",
    "dr.scalar.recovered: ok",
    "dr.scalar.recovered.level: 3ffc98260c72e307 Unchanged",
    "dr.scalar.reseeded: ok",
    "dr.scalar.reseeded.level: 3fe8a726372802dd Unchanged",
    "dr.scalar.empty.seeded: ok",
    "dr.scalar.empty.seeded.level: 3ff0000000000000 Unchanged",
    "dr.scalar.empty.unseeded: ok",
    "dr.scalar.empty.unseeded.level: 3ff0000000000000 Unchanged",
    "dr.scalar.empty.overlay: ok",
    "dr.scalar.empty.overlay.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.out_of_range: ValueError(\"parameter `gain` is outside its domain [0.1, 10]: 50\")",
    "dr.scalar.empty.out_of_range.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.validation_panic: ValueError(\"reset provider panicked: level candidate validation panicked\")",
    "dr.scalar.empty.validation_panic.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.malformed: ValueError(\"reset option `params` must be a map of parameter names to values, got F64(1.0)\")",
    "dr.scalar.empty.malformed.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.custom_key: UnsupportedResetOptions { seed_requested: false, info_keys: [\"custom\"] }",
    "dr.scalar.empty.custom_key.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.recovered: ok",
    "dr.scalar.empty.recovered.level: 4008000000000000 Unchanged",
    "dr.scalar.empty.reseeded: ok",
    "dr.scalar.empty.reseeded.level: 4008000000000000 Unchanged",
    "dr.vector.next_step.seeded: ok",
    "dr.vector.next_step.seeded.levels: 3fe8a726372802dd 3fe3f0a30c2920d6",
    "dr.vector.next_step.unseeded: ok",
    "dr.vector.next_step.unseeded.levels: 3ff4c900a431c47c 3ff8367d57446c20",
    "dr.vector.next_step.masked_seed: ok",
    "dr.vector.next_step.masked_seed.levels: 3ff4c900a431c47c 3ff9be86aaec8f43",
    "dr.vector.next_step.overlay: ok",
    "dr.vector.next_step.overlay.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.next_step.validation_panic: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"set_params provider panicked: level candidate validation panicked\") }",
    "dr.vector.next_step.validation_panic.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.next_step.malformed: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"reset option `params` must be a map of parameter names to values, got F64(1.0)\") }",
    "dr.vector.next_step.malformed.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.next_step.out_of_range: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"parameter `gain` is outside its domain [0.1, 10]: 50\") }",
    "dr.vector.next_step.out_of_range.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.next_step.recovered: ok",
    "dr.vector.next_step.recovered.levels: 3ff59e754dd73119 3ff46bd4249e8774",
    "dr.vector.next_step.step0: ok",
    "dr.vector.next_step.step0.levels: 3ff59e754dd73119 3ff46bd4249e8774",
    "dr.vector.next_step.step1: ok",
    "dr.vector.next_step.step1.levels: 3ff59e754dd73119 3ff46bd4249e8774",
    "dr.vector.next_step.step2: ok",
    "dr.vector.next_step.step2.levels: 3ffdcff415997924 3fed397445487f8f",
    "dr.vector.next_step.step3: ok",
    "dr.vector.next_step.step3.levels: 3ffdcff415997924 3fed397445487f8f",
    "dr.vector.next_step.step4: ok",
    "dr.vector.next_step.step4.levels: 3ffdcff415997924 3fed397445487f8f",
    "dr.vector.same_step.seeded: ok",
    "dr.vector.same_step.seeded.levels: 3fe8a726372802dd 3fe3f0a30c2920d6",
    "dr.vector.same_step.unseeded: ok",
    "dr.vector.same_step.unseeded.levels: 3ff4c900a431c47c 3ff8367d57446c20",
    "dr.vector.same_step.masked_seed: ok",
    "dr.vector.same_step.masked_seed.levels: 3ff4c900a431c47c 3ff9be86aaec8f43",
    "dr.vector.same_step.overlay: ok",
    "dr.vector.same_step.overlay.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.same_step.validation_panic: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"set_params provider panicked: level candidate validation panicked\") }",
    "dr.vector.same_step.validation_panic.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.same_step.malformed: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"reset option `params` must be a map of parameter names to values, got F64(1.0)\") }",
    "dr.vector.same_step.malformed.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.same_step.out_of_range: VectorOperationError { operation: Reset, failed_worker: None, committed_workers: [], disposition: Unchanged, source: ValueError(\"parameter `gain` is outside its domain [0.1, 10]: 50\") }",
    "dr.vector.same_step.out_of_range.levels: 4008000000000000 3ff651aff1dc504a",
    "dr.vector.same_step.recovered: ok",
    "dr.vector.same_step.recovered.levels: 3ff59e754dd73119 3ff46bd4249e8774",
    "dr.vector.same_step.step0: ok",
    "dr.vector.same_step.step0.levels: 3ff59e754dd73119 3ff46bd4249e8774",
    "dr.vector.same_step.step1: ok",
    "dr.vector.same_step.step1.levels: 3ffdcff415997924 3fed397445487f8f",
    "dr.vector.same_step.step2: ok",
    "dr.vector.same_step.step2.levels: 3ffdcff415997924 3fed397445487f8f",
    "dr.vector.same_step.step3: ok",
    "dr.vector.same_step.step3.levels: 3ff24e1ab52a50ce 3fe933e0d35789e5",
    "dr.vector.same_step.step4: ok",
    "dr.vector.same_step.step4.levels: 3ff24e1ab52a50ce 3fe933e0d35789e5",
];

#[test]
fn wrapper_pairs_keep_their_error_text_order_and_arithmetic_bits() {
    let actual = transcript();
    let expected = EXPECTED
        .iter()
        .map(|line| (*line).to_string())
        .collect::<Vec<_>>();
    if actual != expected {
        let listing = actual
            .iter()
            .map(|line| format!("    {line:?},"))
            .collect::<Vec<_>>()
            .join("\n");
        panic!(
            "the wrapper-pair transcript changed; if the change is an intended contract change, \
             replace EXPECTED with:\n{listing}"
        );
    }
}
