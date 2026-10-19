//! Episode-statistics-recording [`Wrapper`].

use core::marker::PhantomData;

use num_traits::ToPrimitive;

use crate::{
    GymnasiumError, Result,
    env::{Env, Info, StepReturn},
    wrappers::{
        Wrapper,
        record_episode_statistics_shared::{add_reward, checked_next_length, episode_info},
    },
};

/// A [`Wrapper`] that accumulates the per-episode return and length, injecting them into the
/// step [`Info`] as a nested `"episode"` map with `"r"`/`"l"` entries on the step that ends the
/// episode (`terminated || truncated`). The analogue of Gymnasium's `RecordEpisodeStatistics`,
/// without its wall-clock `"t"` entry, so the payload depends only on the transitions.
///
/// Requires `E::InfoType == Info`: the dynamic, backend-agnostic info type used to move info
/// across the wrapper/vector/dataset boundary, the same bound
/// [`SyncVectorEnv`](crate::env::SyncVectorEnv) already requires.
/// Exhausted episode lengths return a typed error before stepping; reset clears the counters.
/// Rewards that cannot be converted to `f64` contribute `0.0`; a floating-point NaN or infinite
/// reward propagates to the reported return and to the [`RecordEpisodeStatistics::state`]
/// snapshot, which [`RecordEpisodeStatistics::set_state`] restores like any other.
#[derive(Debug)]
pub struct RecordEpisodeStatistics<E: Env> {
    episode_return: f64,
    episode_length: u64,
    marker: PhantomData<fn() -> E>,
}

/// A checkpointable snapshot of [`RecordEpisodeStatistics`]'s in-flight episode counters.
///
/// Obtained via [`RecordEpisodeStatistics::state`] and installed via
/// [`RecordEpisodeStatistics::set_state`] so a training run can persist and resume the
/// mid-episode return/length bookkeeping across a process restart instead of silently reporting
/// a truncated `"episode"` payload at the next episode end.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct RecordEpisodeStatisticsState {
    /// Return accumulated so far in the current episode (the value
    /// [`Wrapper::post_reset`] zeroes). Non-finite once a NaN or infinite reward was accumulated;
    /// human-readable serde formats such as JSON then carry it as `"NaN"`, `"inf"` or `"-inf"`.
    #[cfg_attr(
        feature = "serde",
        serde(
            with = "crate::wrappers::record_episode_statistics_shared::episode_return_serde::single"
        )
    )]
    pub episode_return: f64,
    /// Number of steps taken so far in the current episode (the value
    /// [`Wrapper::post_reset`] zeroes).
    pub episode_length: u64,
}

impl<E: Env> RecordEpisodeStatistics<E> {
    /// Create a new [`RecordEpisodeStatistics`] wrapper with zeroed accumulators.
    #[must_use]
    pub fn new() -> Self {
        Self {
            episode_return: 0.0,
            episode_length: 0,
            marker: PhantomData,
        }
    }

    /// Return accumulated so far in the current episode.
    #[must_use]
    pub fn episode_return(&self) -> f64 {
        self.episode_return
    }

    /// Number of steps taken so far in the current episode.
    #[must_use]
    pub fn episode_length(&self) -> u64 {
        self.episode_length
    }

    /// Snapshot the in-flight episode counters for checkpointing.
    #[must_use]
    pub fn state(&self) -> RecordEpisodeStatisticsState {
        RecordEpisodeStatisticsState {
            episode_return: self.episode_return,
            episode_length: self.episode_length,
        }
    }

    /// Restore previously snapshotted episode counters, e.g. when resuming training from a
    /// mid-episode checkpoint. A [`Self::state`] snapshot whose return is non-finite because a
    /// NaN or infinite reward was accumulated restores like any other.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed, leaving this wrapper unchanged: `state.episode_length` is zero while
    /// `state.episode_return` is non-zero or NaN (such a return can only have been accumulated
    /// across at least one counted step).
    pub fn set_state(&mut self, state: RecordEpisodeStatisticsState) -> Result<()> {
        if state.episode_length == 0 && state.episode_return != 0.0 {
            return Err(GymnasiumError::ValueError(
                "RecordEpisodeStatistics episode length is zero but the episode return is non-zero"
                    .to_string(),
            ));
        }
        self.episode_return = state.episode_return;
        self.episode_length = state.episode_length;
        Ok(())
    }
}

impl<E: Env> Default for RecordEpisodeStatistics<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env<InfoType = Info>> Wrapper<E> for RecordEpisodeStatistics<E> {
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        checked_next_length(self.episode_length, || {
            GymnasiumError::ValueError(
                "RecordEpisodeStatistics episode length exhausted".to_string(),
            )
        })?;
        Ok(())
    }

    fn post_step(&mut self, _env: &E) -> Result<()> {
        self.episode_length = checked_next_length(self.episode_length, || {
            GymnasiumError::ValueError(
                "RecordEpisodeStatistics episode length exhausted".to_string(),
            )
        })?;
        Ok(())
    }

    fn wrap_step_return(&self, _env: &E, step_return: &mut StepReturn<E>) -> Result<()> {
        if step_return.terminated || step_return.truncated {
            // Gymnasium refuses rather than replace a provider's own `episode` entry.
            if step_return.info.contains_key("episode") {
                return Err(GymnasiumError::ValueError(
                    "RecordEpisodeStatistics cannot add `episode`: the step info already has it"
                        .to_string(),
                ));
            }
            // `wrap_step_return` runs before this wrapper's own `wrap_reward` (see
            // `WrappedEnv::step`), so `self.episode_return` here has not yet folded in this
            // step's reward. Read it straight off `step_return` instead of reporting a total
            // that is one step stale; `wrap_reward` below never mutates the reward value, so
            // this read observes the same value `wrap_reward` will accumulate moments later.
            // Match `add_reward`: unavailable conversions contribute zero, while NaN is preserved.
            let episode_return = self.episode_return + step_return.reward.to_f64().unwrap_or(0.0);
            let episode = episode_info(episode_return, self.episode_length);
            step_return.info.insert("episode", episode);
        }
        Ok(())
    }

    fn wrap_reward(&mut self, _env: &E, reward: &mut E::RewardType) -> Result<()> {
        add_reward(&mut self.episode_return, reward);
        Ok(())
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.episode_return = 0.0;
        self.episode_length = 0;
        Ok(())
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::{EnvConfig, InfoValue, ResetReturn};
    use crate::space::BoxSpace;

    #[derive(Clone, Copy)]
    struct TestEnvConfig;

    impl EnvConfig for TestEnvConfig {}

    #[cfg(feature = "ndarray")]
    type Obs = ndarray::Array<f32, ndarray::IxDyn>;

    /// Minimal [`Env`] used to exercise [`RecordEpisodeStatistics`] directly against hand-built
    /// [`StepReturn`] values; its `step`/`reset` are never called. `InfoType = Info` matches the
    /// bound `RecordEpisodeStatistics`'s [`Wrapper`] impl requires.
    #[cfg(feature = "ndarray")]
    struct TestEnv {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
    }

    #[cfg(feature = "ndarray")]
    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = f32;
        type ActionTensorLike = Obs;
        type Config = TestEnvConfig;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by RecordEpisodeStatistics tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by RecordEpisodeStatistics tests")
        }
    }

    #[cfg(feature = "ndarray")]
    fn obs() -> Obs {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[1]), vec![0.0]).expect("valid test array")
    }

    #[test]
    fn exhausted_episode_counter_returns_error_and_can_reset() {
        let env = TestEnv::new(TestEnvConfig).unwrap();
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();
        wrapper
            .set_state(RecordEpisodeStatisticsState {
                episode_return: 2.0,
                episode_length: u64::MAX - 1,
            })
            .unwrap();
        wrapper.post_step(&env).unwrap();
        let before = wrapper.state();
        assert!(matches!(
            wrapper.pre_step(&env),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(wrapper.state(), before);
        assert!(matches!(
            wrapper.post_step(&env),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(wrapper.state(), before);
        wrapper.post_reset(&env).unwrap();
        wrapper.post_step(&env).unwrap();
        assert_eq!(wrapper.episode_length(), 1);
    }

    #[cfg(feature = "ndarray")]
    fn step_return(reward: f32, terminated: bool, truncated: bool) -> StepReturn<TestEnv> {
        StepReturn {
            observation: obs(),
            reward,
            terminated,
            truncated,
            info: Info::new(),
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn accumulates_return_and_length_across_steps() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();

        for reward in [1.0_f32, 2.0, 3.0] {
            wrapper.post_step(&env).expect("post_step succeeds");
            let mut reward = reward;
            wrapper
                .wrap_reward(&env, &mut reward)
                .expect("wrap_reward succeeds");
        }

        assert_eq!(wrapper.episode_length(), 3);
        assert_eq!(wrapper.episode_return(), 6.0);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn refuses_to_replace_a_provider_episode_entry() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let wrapper = RecordEpisodeStatistics::<TestEnv>::new();
        let mut step = step_return(1.0, true, false);
        step.info.insert("episode", "provider");
        let error = wrapper.wrap_step_return(&env, &mut step).unwrap_err();
        assert!(error.to_string().contains("already has it"), "{error}");
        assert_eq!(step.info.get("episode"), Some(&InfoValue::from("provider")));
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn injects_episode_stats_into_info_only_on_terminal_step() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();

        // Non-terminal step: no `"episode"` key is injected.
        wrapper.post_step(&env).expect("post_step succeeds");
        let mut step = step_return(1.0, false, false);
        wrapper
            .wrap_step_return(&env, &mut step)
            .expect("wrap_step_return succeeds");
        wrapper
            .wrap_reward(&env, &mut step.reward)
            .expect("wrap_reward succeeds");
        assert!(step.info.get("episode").is_none());

        // Terminal step: `"episode"` key is injected with the running r/l totals, including
        // this step's own reward and length.
        wrapper.post_step(&env).expect("post_step succeeds");
        let mut step = step_return(2.0, true, false);
        wrapper
            .wrap_step_return(&env, &mut step)
            .expect("wrap_step_return succeeds");
        wrapper
            .wrap_reward(&env, &mut step.reward)
            .expect("wrap_reward succeeds");

        let episode = step
            .info
            .get("episode")
            .expect("episode stats injected on terminal step");
        let InfoValue::Map(episode) = episode else {
            panic!("expected episode info to be a nested map, got {episode:?}");
        };
        assert_eq!(episode.get("r"), Some(&InfoValue::F64(3.0)));
        assert_eq!(episode.get("l"), Some(&InfoValue::U64(2)));
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn truncation_also_triggers_injection() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();

        wrapper.post_step(&env).expect("post_step succeeds");
        let mut step = step_return(1.0, false, true);
        wrapper
            .wrap_step_return(&env, &mut step)
            .expect("wrap_step_return succeeds");

        assert!(step.info.get("episode").is_some());
    }

    /// Restoring a mid-episode snapshot onto a fresh wrapper reproduces the exact `"episode"`
    /// payload the original wrapper emits at the episode end, bit-for-bit in the return.
    #[cfg(feature = "ndarray")]
    #[test]
    fn state_round_trip_reproduces_the_terminal_episode_payload_bit_identically() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut original = RecordEpisodeStatistics::<TestEnv>::new();

        // Two mid-episode steps with rewards that exercise non-trivial f64 accumulation.
        for reward in [1.5_f32, 2.25] {
            original.post_step(&env).expect("post_step succeeds");
            let mut reward = reward;
            original
                .wrap_reward(&env, &mut reward)
                .expect("wrap_reward succeeds");
        }

        let snapshot = original.state();
        assert_eq!(snapshot.episode_length, 2, "snapshot is mid-episode");
        let mut restored = RecordEpisodeStatistics::<TestEnv>::new();
        restored
            .set_state(snapshot.clone())
            .expect("restoring a freshly snapshotted state must succeed");
        assert_eq!(
            restored.state(),
            snapshot,
            "state() immediately after set_state() must equal the snapshot"
        );

        // Drive both wrappers through the same terminal step and compare the emitted payloads.
        let mut payloads = Vec::new();
        for wrapper in [&mut original, &mut restored] {
            wrapper.post_step(&env).expect("post_step succeeds");
            let mut step = step_return(3.5, true, false);
            wrapper
                .wrap_step_return(&env, &mut step)
                .expect("wrap_step_return succeeds");
            wrapper
                .wrap_reward(&env, &mut step.reward)
                .expect("wrap_reward succeeds");
            let InfoValue::Map(episode) = step
                .info
                .get("episode")
                .expect("episode stats injected on terminal step")
                .clone()
            else {
                panic!("expected episode info to be a nested map");
            };
            payloads.push(episode);
        }
        let (Some(InfoValue::F64(original_return)), Some(InfoValue::F64(restored_return))) =
            (payloads[0].get("r"), payloads[1].get("r"))
        else {
            panic!("expected f64 episode returns");
        };
        assert_eq!(
            original_return.to_bits(),
            restored_return.to_bits(),
            "restored wrapper must reproduce a bit-identical episode return"
        );
        assert_eq!(payloads[0].get("l"), Some(&InfoValue::U64(3)));
        assert_eq!(payloads[0].get("l"), payloads[1].get("l"));
        assert_eq!(original.state(), restored.state());
    }

    /// A NaN or infinite reward propagates into the accumulated return (the documented
    /// accumulation rule), so the mid-episode snapshot taken after it must restore, and the
    /// restored wrapper must report the same non-finite return, bit for bit, at the episode end.
    #[cfg(feature = "ndarray")]
    #[test]
    fn state_round_trip_after_a_non_finite_reward_restores_and_reports_it() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut original = RecordEpisodeStatistics::<TestEnv>::new();
            for reward in [1.5_f32, poison] {
                original.post_step(&env).expect("post_step succeeds");
                let mut reward = reward;
                original
                    .wrap_reward(&env, &mut reward)
                    .expect("wrap_reward succeeds");
            }
            let snapshot = original.state();
            assert!(
                !snapshot.episode_return.is_finite(),
                "{poison}: the snapshot must carry the propagated non-finite return"
            );
            assert_eq!(snapshot.episode_length, 2, "snapshot is mid-episode");

            let mut restored = RecordEpisodeStatistics::<TestEnv>::new();
            restored
                .set_state(snapshot.clone())
                .unwrap_or_else(|error| {
                    panic!("{poison}: a reachable state must restore: {error}")
                });
            assert_eq!(
                restored.episode_return().to_bits(),
                snapshot.episode_return.to_bits()
            );
            assert_eq!(restored.episode_length(), snapshot.episode_length);

            let mut returns = Vec::new();
            for wrapper in [&mut original, &mut restored] {
                wrapper.post_step(&env).expect("post_step succeeds");
                let mut step = step_return(1.0, true, false);
                wrapper
                    .wrap_step_return(&env, &mut step)
                    .expect("wrap_step_return succeeds");
                wrapper
                    .wrap_reward(&env, &mut step.reward)
                    .expect("wrap_reward succeeds");
                let Some(InfoValue::Map(episode)) = step.info.get("episode") else {
                    panic!("{poison}: expected a nested episode map");
                };
                let Some(InfoValue::F64(episode_return)) = episode.get("r") else {
                    panic!("{poison}: expected an f64 episode return");
                };
                assert_eq!(episode.get("l"), Some(&InfoValue::U64(3)));
                returns.push(*episode_return);
            }
            // Arithmetic on a NaN yields some NaN whose sign and payload IEEE 754 leaves open
            // (Miri randomizes them), so NaNs compare by class and everything else by bits.
            let same = |left: f64, right: f64| {
                if left.is_nan() {
                    right.is_nan()
                } else {
                    left.to_bits() == right.to_bits()
                }
            };
            assert!(
                same(returns[0], returns[1]),
                "{poison}: reported returns diverged: {} and {}",
                returns[0],
                returns[1]
            );
            let expected = snapshot.episode_return + 1.0;
            assert!(
                same(returns[0], expected),
                "{poison}: the terminal return {} is not the restored return plus this step's \
                 reward, {expected}",
                returns[0]
            );
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_incoherent_states_without_mutation() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();
        wrapper.post_step(&env).expect("post_step succeeds");
        let mut reward = 2.0_f32;
        wrapper
            .wrap_reward(&env, &mut reward)
            .expect("wrap_reward succeeds");
        let before = wrapper.state();

        // A zero-length episode has accumulated nothing, so any non-zero return, NaN and the
        // infinities included, is incoherent.
        for state in [
            RecordEpisodeStatisticsState {
                episode_return: f64::NAN,
                episode_length: 0,
            },
            RecordEpisodeStatisticsState {
                episode_return: f64::INFINITY,
                episode_length: 0,
            },
            RecordEpisodeStatisticsState {
                episode_return: 1.0,
                episode_length: 0,
            },
        ] {
            let error = wrapper
                .set_state(state)
                .expect_err("an invalid restored state must be rejected");
            assert!(matches!(error, GymnasiumError::ValueError(_)));
            assert_eq!(
                wrapper.state(),
                before,
                "a rejected state must leave the wrapper unchanged"
            );
        }
    }

    #[cfg(feature = "serde")]
    #[test]
    fn state_serde_round_trip() {
        let state = RecordEpisodeStatisticsState {
            episode_return: -3.75,
            episode_length: 11,
        };

        let json = serde_json::to_string(&state).expect("state must serialize");
        let restored: RecordEpisodeStatisticsState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
        assert_eq!(json, r#"{"episode_return":-3.75,"episode_length":11}"#);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn non_finite_state_survives_a_json_round_trip() {
        for (episode_return, encoded) in [
            (f64::NAN, r#""NaN""#),
            (f64::INFINITY, r#""inf""#),
            (f64::NEG_INFINITY, r#""-inf""#),
        ] {
            let state = RecordEpisodeStatisticsState {
                episode_return,
                episode_length: 3,
            };
            let json = serde_json::to_string(&state).expect("state must serialize");
            assert_eq!(
                json,
                format!(r#"{{"episode_return":{encoded},"episode_length":3}}"#)
            );
            let restored: RecordEpisodeStatisticsState =
                serde_json::from_str(&json).expect("a non-finite return must deserialize");
            assert_eq!(
                restored.episode_return.to_bits(),
                episode_return.to_bits(),
                "{json}"
            );
            assert_eq!(restored.episode_length, 3);
        }
        let integral: RecordEpisodeStatisticsState =
            serde_json::from_str(r#"{"episode_return":4,"episode_length":1}"#).unwrap();
        assert_eq!(integral.episode_return, 4.0);
        assert!(
            serde_json::from_str::<RecordEpisodeStatisticsState>(
                r#"{"episode_return":"nan","episode_length":1}"#
            )
            .is_err()
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn post_reset_zeros_both_counters() {
        let env = TestEnv::new(TestEnvConfig).expect("env construction");
        let mut wrapper = RecordEpisodeStatistics::<TestEnv>::new();

        wrapper.post_step(&env).expect("post_step succeeds");
        let mut reward = 5.0_f32;
        wrapper
            .wrap_reward(&env, &mut reward)
            .expect("wrap_reward succeeds");
        assert_eq!(wrapper.episode_length(), 1);
        assert_eq!(wrapper.episode_return(), 5.0);

        wrapper.post_reset(&env).expect("post_reset succeeds");

        assert_eq!(wrapper.episode_length(), 0);
        assert_eq!(wrapper.episode_return(), 0.0);
    }
}
