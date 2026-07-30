//! Episode-statistics-recording [`Wrapper`].

use core::marker::PhantomData;

use num_traits::ToPrimitive;

use crate::{
    env::{Env, Info, StepReturn},
    wrappers::Wrapper,
    Result,
};

/// A [`Wrapper`] that accumulates the per-episode return and length, injecting them into the
/// step [`Info`] as a nested `"episode"` map with `"r"`/`"l"` entries on the step that ends the
/// episode (`terminated || truncated`). The analogue of Gymnasium's `RecordEpisodeStatistics`.
///
/// Requires `E::InfoType == Info`: the dynamic, backend-agnostic info type used to move info
/// across the wrapper/vector/dataset boundary, the same bound
/// [`SyncVectorEnv`](crate::env::SyncVectorEnv) already requires.
pub struct RecordEpisodeStatistics<E: Env> {
    episode_return: f64,
    episode_length: u64,
    marker: PhantomData<fn() -> E>,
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
}

impl<E: Env> Default for RecordEpisodeStatistics<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env<InfoType = Info>> Wrapper<E> for RecordEpisodeStatistics<E> {
    fn post_step(&mut self, _env: &E) -> Result<()> {
        self.episode_length += 1;
        Ok(())
    }

    fn wrap_step_return(&self, _env: &E, step_return: &mut StepReturn<E>) -> Result<()> {
        if step_return.terminated || step_return.truncated {
            // `wrap_step_return` runs before this wrapper's own `wrap_reward` (see
            // `WrappedEnv::step`), so `self.episode_return` here has not yet folded in this
            // step's reward. Read it straight off `step_return` instead of reporting a total
            // that is one step stale; `wrap_reward` below never mutates the reward value, so
            // this read observes the same value `wrap_reward` will accumulate moments later.
            let episode_return = self.episode_return + step_return.reward.to_f64().unwrap_or(0.0);
            let mut episode = Info::new();
            episode.insert("r", episode_return);
            episode.insert("l", self.episode_length);
            step_return.info.insert("episode", episode);
        }
        Ok(())
    }

    fn wrap_reward(&mut self, _env: &E, reward: &mut E::RewardType) -> Result<()> {
        self.episode_return += reward.to_f64().unwrap_or(0.0);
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
