//! `VectorNormalizeObservation`: one shared Welford estimator across all lanes — scalar-wrapper bitwise equivalence, post-batch statistics, transform-only final observations, config rejection before mutation, and serde state round-trip.

use gymnasium_core::space::{BoxSpace, DiscreteSpace};
#[cfg(feature = "serde")]
use gymnasium_core::wrappers::normalize::NormalizeObservationState;
use gymnasium_core::wrappers::vector::{VectorWrapper, WrappedVectorEnv};
use gymnasium_core::{
    Env, EnvConfig, GymnasiumError, GymnasiumResult, Info, ResetReturn, StepReturn, SyncVectorEnv,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, WrappedEnv, Wrapper,
};
use ndarray::{Array, IxDyn};

use crate::{Act, CounterEnv, CounterVectorEnv, NativeCounterVectorEnv, Obs};

// ---------------------------------------------------------------------------
// `VectorNormalizeObservation` — one running mean/variance estimator
// shared across every worker lane.
//
// The scalar `NormalizeObservation` is aliased only to keep the two arms of the
// equivalence test visually distinct; the `VectorWrapper`/`Wrapper` traits and the
// `WrappedVectorEnv`/`WrappedEnv` adapters are imported once, at the top of this
// file, under their real names.
// ---------------------------------------------------------------------------

use gymnasium_core::wrappers::normalize::NormalizeObservation as ScalarNormalizeObservation;
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;

#[test]
fn vector_normalize_observation_reset_rejects_invalid_config_before_worker_mutation() {
    let env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
    let wrapper = VectorNormalizeObservation::new().with_epsilon(0.0);
    let mut vector = WrappedVectorEnv::new(env, wrapper);

    let error = vector
        .reset(VectorResetOptions::new())
        .expect_err("invalid configuration must reject reset");

    assert!(error.to_string().contains("epsilon"), "{error}");
    assert_eq!(
        vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>(),
        provider_before,
        "invalid wrapper configuration must fail before resetting workers"
    );
}

#[test]
fn vector_normalize_observation_step_rejects_invalid_config_before_worker_mutation() {
    let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
    let wrapper = VectorNormalizeObservation::new().with_epsilon(0.0);
    let mut vector = WrappedVectorEnv::new(env, wrapper);

    let error = vector
        .step(crate::actions(&[0, 0]))
        .expect_err("invalid configuration must reject step");

    assert!(error.to_string().contains("epsilon"), "{error}");
    assert_eq!(
        vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>(),
        provider_before,
        "invalid wrapper configuration must fail before stepping workers"
    );
}

/// Single-worker action for the scalar arm of the equivalence test (the batched
/// [`actions`] helper produces the `[num_envs, 1]` shape instead).
fn vector_normalize_observation_scalar_action(value: usize) -> Act {
    Array::from_shape_vec(IxDyn(&[1]), vec![value]).unwrap()
}

/// Welford oracle over an explicit stream of rows, mirroring the estimator the
/// wrapper maintains (`m2 / count` population variance, NaN-free inputs).
fn vector_normalize_observation_oracle(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, u64) {
    let dims = rows.first().map_or(0, Vec::len);
    let mut mean = vec![0.0_f64; dims];
    let mut m2 = vec![0.0_f64; dims];
    let mut count = 0_u64;
    for row in rows {
        count += 1;
        let n = count as f64;
        let dimension_stats = mean.iter_mut().zip(m2.iter_mut()).zip(row.iter());
        for ((mean, m2), &x) in dimension_stats {
            let delta = x - *mean;
            *mean += delta / n;
            let delta2 = x - *mean;
            *m2 += delta * delta2;
        }
    }
    (mean, m2, count)
}

#[derive(Clone, Copy, Debug)]
struct OffsetConfig {
    offset: f32,
}

impl EnvConfig for OffsetConfig {}

/// Two-dimensional, never-terminating counter whose observations are shifted by
/// a per-worker `offset`, so that the N lanes of a vectorized run contribute
/// *distinct* rows to the shared estimator.
struct OffsetEnv {
    offset: f32,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    state: Option<usize>,
}

impl Env for OffsetEnv {
    type DType = f32;
    type TensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = OffsetConfig;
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

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            offset: cfg.offset,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![2], -1_000.0, 1_000.0)?,
            state: None,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let state = self.state.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("offset step called before reset".to_string())
        })?;
        *state += 1;
        Ok(StepReturn {
            observation: offset_obs(self.offset, *state),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.state = Some(0);
        Ok(ResetReturn {
            observation: offset_obs(self.offset, 0),
            info: Info::new(),
        })
    }
}

fn offset_obs(offset: f32, state: usize) -> Obs {
    Array::from_shape_vec(
        IxDyn(&[2]),
        vec![offset + state as f32, offset * 2.0 - state as f32],
    )
    .unwrap()
}

/// THE core property: with a single worker, the vector normalizer must
/// be bit-for-bit indistinguishable from the scalar `NormalizeObservation`.
#[test]
fn vector_normalize_observation_matches_scalar_wrapper_bitwise_for_one_worker() {
    let action_sequence = [0_usize, 1, 0, 1, 1, 0, 1, 0];

    // Arm A: the real scalar wrapper pipeline (`WrappedEnv` + `NormalizeObservation`).
    let mut wrapped_scalar = WrappedEnv::new(CounterEnv::with(0, 100).unwrap())
        .with_wrapper(ScalarNormalizeObservation::<CounterEnv>::new());
    let mut wrapped_scalar_observations =
        vec![crate::values(&wrapped_scalar.reset().unwrap().observation)];
    for action in action_sequence {
        let step = wrapped_scalar
            .step(vector_normalize_observation_scalar_action(action))
            .unwrap();
        wrapped_scalar_observations.push(crate::values(&step.observation));
    }

    // Arm B: the same scalar wrapper driven directly, so its `state()` stays observable
    // (`WrappedEnv` owns its wrappers behind `dyn Wrapper`).
    let mut scalar_env = CounterEnv::with(0, 100).unwrap();
    let mut scalar_wrapper = ScalarNormalizeObservation::<CounterEnv>::new();
    let mut scalar_observations = Vec::new();
    let mut reset = scalar_env.reset().unwrap();
    Wrapper::wrap_observation(&mut scalar_wrapper, &scalar_env, &mut reset.observation).unwrap();
    scalar_observations.push(crate::values(&reset.observation));
    for action in action_sequence {
        let mut step = scalar_env
            .step(vector_normalize_observation_scalar_action(action))
            .unwrap();
        Wrapper::wrap_observation(&mut scalar_wrapper, &scalar_env, &mut step.observation).unwrap();
        scalar_observations.push(crate::values(&step.observation));
    }

    // Arm C: the vector normalizer over a single-worker `SyncVectorEnv`.
    let vector_env = SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 100).unwrap()],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapped_vector = WrappedVectorEnv::new(vector_env, VectorNormalizeObservation::new());
    let mut vector_observations = vec![crate::values(
        &wrapped_vector
            .reset(VectorResetOptions::new())
            .unwrap()
            .observations,
    )];
    for action in action_sequence {
        let step = wrapped_vector.step(crate::actions(&[action])).unwrap();
        vector_observations.push(crate::values(&step.observations));
    }

    assert_eq!(
        wrapped_scalar_observations, scalar_observations,
        "driving the scalar wrapper directly must reproduce the `WrappedEnv` pipeline"
    );
    assert_eq!(scalar_observations.len(), vector_observations.len());
    for (index, (scalar, vector)) in scalar_observations
        .iter()
        .zip(vector_observations.iter())
        .enumerate()
    {
        assert_eq!(
            scalar.len(),
            vector.len(),
            "observation {index} differs in element count"
        );
        for (dim, (scalar, vector)) in scalar.iter().zip(vector.iter()).enumerate() {
            assert_eq!(
                scalar.to_bits(),
                vector.to_bits(),
                "observation {index} dim {dim} is not bitwise equal: \
                 scalar {scalar} vs vector {vector}"
            );
        }
    }

    assert_eq!(
        wrapped_vector.wrapper.state(),
        scalar_wrapper.state(),
        "single-worker vector statistics must equal the scalar wrapper's statistics"
    );

    // Bite check: the comparison above is only meaningful if normalization actually moved the
    // observations away from a constant, and if every observation was folded into the statistics.
    let state = wrapped_vector.wrapper.state();
    assert_eq!(
        state.count,
        action_sequence.len() as u64 + 1,
        "one update per observation (reset + steps) with a single worker"
    );
    assert!(
        state.m2[0] > 0.0,
        "the observation stream must carry variance, else the comparison is vacuous"
    );
    assert!(
        vector_observations
            .iter()
            .flatten()
            .any(|value| value.abs() > 1e-3),
        "normalized observations must not be uniformly ~zero"
    );
}

/// With N > 1 the estimator is shared: every worker row of every batch folds
/// into ONE running mean/variance, in worker order.
#[test]
fn vector_normalize_observation_shares_statistics_across_all_workers() {
    let offsets = [0.0_f32, 10.0, -5.0, 100.0];
    let vector_env = SyncVectorEnv::from_envs(
        offsets
            .iter()
            .map(|offset| OffsetEnv::new(OffsetConfig { offset: *offset }).unwrap())
            .collect(),
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapped = WrappedVectorEnv::new(vector_env, VectorNormalizeObservation::new());

    let steps = 5_usize;
    wrapped.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..steps {
        wrapped.step(crate::actions(&[0, 1, 0, 1])).unwrap();
    }

    // Oracle: the interleaved row stream in worker order, reset batch first.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for state in 0..=steps {
        for offset in offsets {
            let row = offset_obs(offset, state);
            rows.push(crate::values(&row).iter().map(|v| f64::from(*v)).collect());
        }
    }
    let (expected_mean, expected_m2, expected_count) = vector_normalize_observation_oracle(&rows);

    let state = wrapped.wrapper.state();
    assert_eq!(
        state.count, expected_count,
        "every worker row of every batch (including the reset batch) must be counted"
    );
    assert_eq!(
        state.count,
        offsets.len() as u64 * (steps as u64 + 1),
        "count must be num_envs * (reset + steps)"
    );
    assert_eq!(state.mean.len(), 2, "row dimensionality");
    for dim in 0..2 {
        assert!(
            (state.mean[dim] - expected_mean[dim]).abs() < 1e-9,
            "dim {dim} mean mismatch: got {} expected {}",
            state.mean[dim],
            expected_mean[dim]
        );
        assert!(
            (state.m2[dim] - expected_m2[dim]).abs() < 1e-6,
            "dim {dim} m2 mismatch: got {} expected {}",
            state.m2[dim],
            expected_m2[dim]
        );
    }
}

/// Final observations are transform-only: they are normalized with the statistics
/// as of AFTER the primary batch update, and must not advance those statistics.
#[test]
fn vector_normalize_observation_normalizes_final_observations_without_updating_stats() {
    let num_envs = 2_usize;
    let terminal_at = 3_usize;
    let env =
        NativeCounterVectorEnv::new(num_envs, terminal_at, VectorAutoResetMode::SameStep).unwrap();
    let mut wrapped = WrappedVectorEnv::new(env, VectorNormalizeObservation::new());

    wrapped.reset(VectorResetOptions::new()).unwrap();
    let mut step = None;
    for _ in 0..terminal_at {
        step = Some(wrapped.step(crate::actions(&[0, 1])).unwrap());
    }
    let step = step.expect("at least one step");

    assert_eq!(
        step.final_observation_mask,
        vec![true; num_envs],
        "both workers terminate on the last step under SameStep autoreset"
    );

    // Oracle over the PRIMARY rows only: reset (0,0), steps 1 and 2, then the
    // same-step reset observations (0,0) of the terminal step.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for state in [0_usize, 1, 2, 0] {
        for _ in 0..num_envs {
            rows.push(vec![state as f64]);
        }
    }
    let (expected_mean, expected_m2, expected_count) = vector_normalize_observation_oracle(&rows);

    let state = wrapped.wrapper.state();
    assert_eq!(
        state.count, expected_count,
        "final observations must NOT be folded into the running statistics"
    );
    assert_eq!(
        state.count,
        num_envs as u64 * (terminal_at as u64 + 1),
        "only the reset batch and one primary batch per step are counted"
    );

    let variance = expected_m2[0] / expected_count as f64;
    let expected_final =
        ((terminal_at as f64 - expected_mean[0]) / (variance + 1e-8).sqrt()) as f32;
    let final_observations = crate::values(
        step.final_observations
            .as_ref()
            .expect("SameStep autoreset carries final observations"),
    );
    for (worker, value) in final_observations.iter().enumerate() {
        assert!(
            (value - expected_final).abs() <= expected_final.abs() * 1e-5,
            "worker {worker} final observation {value} was not normalized with the \
             post-primary-update statistics (expected {expected_final})"
        );
    }
}

/// Statistics restored from a (serde round-tripped) snapshot must reproduce
/// bit-identical normalization.
#[cfg(feature = "serde")]
#[test]
fn vector_normalize_observation_state_serde_round_trip_reproduces_normalization() {
    let build = || {
        SyncVectorEnv::from_envs(
            vec![
                OffsetEnv::new(OffsetConfig { offset: 0.0 }).unwrap(),
                OffsetEnv::new(OffsetConfig { offset: 7.5 }).unwrap(),
            ],
            VectorAutoResetMode::Disabled,
        )
        .unwrap()
    };

    let mut original = WrappedVectorEnv::new(build(), VectorNormalizeObservation::new());
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        original.step(crate::actions(&[0, 1])).unwrap();
    }

    let snapshot = original.wrapper.state();
    let json = serde_json::to_string(&snapshot).expect("state must serialize");
    let restored_state: NormalizeObservationState =
        serde_json::from_str(&json).expect("state must deserialize");
    assert_eq!(
        restored_state, snapshot,
        "serde round-trip must be lossless"
    );

    let mut restored: VectorNormalizeObservation<SyncVectorEnv<OffsetEnv>> =
        VectorNormalizeObservation::new();
    restored
        .set_state(restored_state)
        .expect("installing a snapshot onto a fresh wrapper must succeed");
    assert_eq!(restored.state(), snapshot);

    // Feed both wrappers the identical next batch and compare bit for bit.
    let probe = || {
        gymnasium_core::batch_tensors::<f32, Obs>([offset_obs(0.0, 4), offset_obs(7.5, 4)].iter())
            .unwrap()
    };
    let mut original_next = probe();
    let mut restored_next = probe();
    let restored_env = build();
    VectorWrapper::wrap_batched_observation(
        &mut original.wrapper,
        &original.env,
        &mut original_next,
    )
    .unwrap();
    VectorWrapper::wrap_batched_observation(&mut restored, &restored_env, &mut restored_next)
        .unwrap();

    let original_values = crate::values(&original_next);
    let restored_values = crate::values(&restored_next);
    assert_eq!(original_values.len(), restored_values.len());
    for (index, (original, restored)) in original_values
        .iter()
        .zip(restored_values.iter())
        .enumerate()
    {
        assert_eq!(
            original.to_bits(),
            restored.to_bits(),
            "element {index} is not bitwise equal after the state round-trip"
        );
    }
    assert_eq!(
        original.wrapper.state(),
        restored.state(),
        "running statistics must stay in lockstep after the restore"
    );
}

/// Batch-shared statistics, stated as its own property: within one batch every lane is normalized
/// with the statistics computed after the *whole* batch has been folded in, not with the running
/// statistics as of that lane's own row.
#[test]
fn vector_normalize_observation_normalizes_every_lane_with_the_same_post_batch_statistics() {
    let env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    let mut wrapper: VectorNormalizeObservation<CounterVectorEnv> =
        VectorNormalizeObservation::new();
    let mut observations = Array::from_shape_vec(IxDyn(&[2, 1]), vec![1.0_f32, 3.0]).unwrap();

    wrapper
        .wrap_batched_observation(&env, &mut observations)
        .expect("batch must normalize");

    // Welford over [1, 3] is exact in f64: mean 2, m2 2, hence population variance 1.
    let state = wrapper.state();
    assert_eq!(state.count, 2, "both rows folded into the shared estimator");
    assert_eq!(state.mean, vec![2.0]);
    assert_eq!(state.m2, vec![2.0]);

    let expected = |x: f64| ((x - 2.0) / (1.0_f64 + 1e-8).sqrt()) as f32;
    let normalized = crate::values(&observations);
    assert_eq!(
        normalized[0].to_bits(),
        expected(1.0).to_bits(),
        "lane 0 must be normalized with the POST-batch statistics"
    );
    assert_eq!(
        normalized[1].to_bits(),
        expected(3.0).to_bits(),
        "lane 1 must be normalized with the same post-batch statistics"
    );
    // Had lane 0 been normalized with the statistics as of its own row alone (mean 1, variance 0)
    // it would have come out as exactly 0.0 instead.
    assert_ne!(
        normalized[0], 0.0,
        "lane 0 must not be normalized with statistics that saw only its own row"
    );
}

/// A masked reset returns the kept lanes' cached observations. Those rows were counted when they
/// were first observed, so only the lanes the reset touched may update the statistics; an
/// all-false mask is a no-op for them too.
#[test]
fn vector_normalize_observation_counts_only_the_lanes_a_masked_reset_touched() {
    let mut wrapped = WrappedVectorEnv::new(
        crate::split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeObservation::new(),
    );
    wrapped.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(wrapped.wrapper.count(), 2);

    wrapped
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    assert_eq!(wrapped.wrapper.count(), 3);

    wrapped
        .reset(VectorResetOptions::new().with_reset_mask(vec![false, false]))
        .unwrap();
    assert_eq!(wrapped.wrapper.count(), 3);

    // A step after a masked reset counts every lane again.
    wrapped.step(crate::actions(&[0, 0])).unwrap();
    assert_eq!(wrapped.wrapper.count(), 5);
}
