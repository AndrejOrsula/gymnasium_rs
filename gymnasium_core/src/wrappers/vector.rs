//! Wrapper abstraction for [`VectorEnv`] instances.
//!
//! [`Wrapper`](crate::wrappers::Wrapper) operates on the scalar `E::TensorLike`/`E::RewardType`
//! types a single [`Env`](crate::env::Env) produces, so it cannot be reused directly for
//! vectorized environments: [`VectorEnv`] steps/resets return *batched* types
//! (`V::BatchedTensorLike`, `Vec<V::RewardType>`, [`VectorInfo`]) shaped across `num_envs`
//! workers at once. [`VectorWrapper`] mirrors [`Wrapper`](crate::wrappers::Wrapper)'s hook shape
//! over those batched types instead.
//!
//! # Scope
//!
//! This module only provides the trait and the [`WrappedVectorEnv`] adapter shell that threads
//! its hooks through a real [`VectorEnv`]. It intentionally does **not** include any vector-level
//! normalizer (the batched analogue of [`super::normalize::NormalizeObservation`] /
//! [`super::normalize_reward::NormalizeReward`]).
//!
//! That is deliberately left as follow-up work: a per-worker normalizer built by running the
//! existing scalar [`Wrapper`](crate::wrappers::Wrapper) normalizers independently inside each
//! worker would be statistically wrong, since each worker's running mean/variance estimator would
//! only ever see `1/num_envs` of the trajectory instead of folding statistics across every worker.
//! [`VectorWrapper::wrap_rewards`]/[`VectorWrapper::wrap_batched_observation`] receive the *entire*
//! per-step batch in one call precisely so that a future implementation can maintain one running
//! estimator shared across all `num_envs` workers, matching Gymnasium's vector `NormalizeReward`/
//! `NormalizeObservation` semantics.

use crate::{
    env::{
        RenderOutput, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
        VectorResetReturn, VectorStepReturn,
    },
    Result,
};

/// Abstraction for wrapping [`VectorEnv`] instances with additional functionality.
///
/// Every hook is a default no-op, mirroring [`Wrapper`](crate::wrappers::Wrapper): a
/// [`VectorWrapper`] stack made entirely of default implementors leaves the wrapped
/// [`VectorEnv`] observably unchanged.
pub trait VectorWrapper<V: VectorEnv> {
    /// In-place modification of the batched actions used by [`VectorEnv::step()`]. Applied
    /// before [`VectorWrapper::pre_step()`].
    fn wrap_actions(&self, _env: &V, _actions: &mut V::BatchedActionTensorLike) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::step()`].
    fn pre_step(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::step()`].
    fn post_step(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`VectorStepReturn`] returned by
    /// [`VectorEnv::step()`]. Applied after [`VectorWrapper::post_step()`].
    fn wrap_step_return(&self, _env: &V, _step_return: &mut VectorStepReturn<V>) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::reset()`].
    fn pre_reset(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::reset()`].
    fn post_reset(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire [`VectorResetReturn`] returned by
    /// [`VectorEnv::reset()`]. Applied after [`VectorWrapper::post_reset()`].
    fn wrap_reset_return(&self, _env: &V, _reset_return: &mut VectorResetReturn<V>) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the batched output observations contained in
    /// [`VectorStepReturn::observations`] and [`VectorResetReturn::observations`]. Applied after
    /// [`VectorWrapper::wrap_step_return()`]/[`VectorWrapper::wrap_reset_return()`].
    ///
    /// Takes `&mut self` so a wrapper can carry running state (e.g. a shared running
    /// mean/variance estimator, see the module-level docs). Note this does **not** touch
    /// [`VectorStepReturn::final_observations`]; a future observation-normalizing wrapper must
    /// decide separately whether/how to transform final observations.
    fn wrap_batched_observation(
        &mut self,
        _env: &V,
        _observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the entire per-worker reward vector contained in
    /// [`VectorStepReturn::rewards`]. Applied after [`VectorWrapper::wrap_step_return()`].
    ///
    /// Unlike [`Wrapper::wrap_reward`](crate::wrappers::Wrapper::wrap_reward), which is called
    /// once per scalar reward, this is called once per [`VectorEnv::step()`] with every worker's
    /// reward for that step. Takes `&mut self` so a wrapper can carry running state that is
    /// properly shared across all workers instead of duplicated per-worker.
    fn wrap_rewards(&mut self, _env: &V, _rewards: &mut Vec<V::RewardType>) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the output information contained in
    /// [`VectorStepReturn::infos`]/[`VectorStepReturn::final_infos`] and
    /// [`VectorResetReturn::infos`]. Applied after [`VectorWrapper::wrap_step_return()`]/
    /// [`VectorWrapper::wrap_reset_return()`].
    fn wrap_infos(&self, _env: &V, _infos: &mut VectorInfo) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::render()`].
    fn pre_render(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::render()`].
    fn post_render(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// In-place modification of the per-worker render output.
    fn wrap_render_output(
        &self,
        _env: &V,
        _render_output: &mut [Box<dyn RenderOutput>],
    ) -> Result<()> {
        Ok(())
    }

    /// Custom call before [`VectorEnv::close()`].
    fn pre_close(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }

    /// Custom call after [`VectorEnv::close()`].
    fn post_close(&mut self, _env: &V) -> Result<()> {
        Ok(())
    }
}

/// Implementation of a wrapped [`VectorEnv`] with a single [`VectorWrapper`] instance.
///
/// Unlike [`WrappedEnv`](crate::wrappers::WrappedEnv), which carries an ordered `Vec` of
/// dynamically-dispatched wrappers, [`WrappedVectorEnv`] carries exactly one statically-typed
/// [`VectorWrapper`]; stacking multiple behaviors is left to composing `W` (e.g. a tuple-struct
/// wrapper that itself forwards to further wrappers) rather than baking dynamic dispatch into
/// this minimal adapter shell.
pub struct WrappedVectorEnv<V: VectorEnv, W: VectorWrapper<V>> {
    /// Inner [`VectorEnv`] instance.
    pub env: V,
    /// The single [`VectorWrapper`] instance applied around [`WrappedVectorEnv::env`].
    pub wrapper: W,
}

impl<V: VectorEnv, W: VectorWrapper<V>> WrappedVectorEnv<V, W> {
    /// Create a new [`WrappedVectorEnv`] around the given [`VectorEnv`] and [`VectorWrapper`].
    pub fn new(env: V, wrapper: W) -> Self {
        Self { env, wrapper }
    }

    /// Wrapper for [`VectorEnv::step()`] that applies the [`VectorWrapper`] hooks in sequence.
    pub fn step(&mut self, mut actions: V::BatchedActionTensorLike) -> Result<VectorStepReturn<V>>
    where
        V: Sized,
    {
        self.wrapper.wrap_actions(&self.env, &mut actions)?;
        self.wrapper.pre_step(&self.env)?;

        let mut step_return = self.env.step(actions)?;

        self.wrapper.post_step(&self.env)?;
        self.wrapper.wrap_step_return(&self.env, &mut step_return)?;
        self.wrapper
            .wrap_batched_observation(&self.env, &mut step_return.observations)?;
        self.wrapper
            .wrap_rewards(&self.env, &mut step_return.rewards)?;
        self.wrapper.wrap_infos(&self.env, &mut step_return.infos)?;

        Ok(step_return)
    }

    /// Wrapper for [`VectorEnv::reset()`] that applies the [`VectorWrapper`] hooks in sequence.
    pub fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<V>>
    where
        V: Sized,
    {
        self.wrapper.pre_reset(&self.env)?;

        let mut reset_return = self.env.reset(options)?;

        self.wrapper.post_reset(&self.env)?;
        self.wrapper
            .wrap_reset_return(&self.env, &mut reset_return)?;
        self.wrapper
            .wrap_batched_observation(&self.env, &mut reset_return.observations)?;
        self.wrapper
            .wrap_infos(&self.env, &mut reset_return.infos)?;

        Ok(reset_return)
    }

    /// Wrapper for [`VectorEnv::render()`] that applies the [`VectorWrapper`] hooks in sequence.
    pub fn render(&mut self) -> Result<Vec<Box<dyn RenderOutput>>> {
        self.wrapper.pre_render(&self.env)?;

        let mut render_output = self.env.render()?;

        self.wrapper.post_render(&self.env)?;
        self.wrapper
            .wrap_render_output(&self.env, &mut render_output)?;

        Ok(render_output)
    }

    /// Wrapper for [`VectorEnv::close()`] that applies the [`VectorWrapper`] hooks in sequence.
    pub fn close(&mut self) -> Result<()> {
        self.wrapper.pre_close(&self.env)?;
        self.env.close()?;
        self.wrapper.post_close(&self.env)?;
        Ok(())
    }
}

impl<V: VectorEnv, W: VectorWrapper<V>> VectorEnv for WrappedVectorEnv<V, W> {
    type DType = V::DType;
    type TensorLike = V::TensorLike;
    type BatchedTensorLike = V::BatchedTensorLike;
    type ActionDType = V::ActionDType;
    type ActionTensorLike = V::ActionTensorLike;
    type BatchedActionTensorLike = V::BatchedActionTensorLike;
    type ActionSpace = V::ActionSpace;
    type ObservationSpace = V::ObservationSpace;
    type BatchedActionSpace = V::BatchedActionSpace;
    type BatchedObservationSpace = V::BatchedObservationSpace;
    type RewardType = V::RewardType;

    fn num_envs(&self) -> usize {
        self.env.num_envs()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.env.auto_reset_mode()
    }

    fn action_space(&self) -> &Self::ActionSpace {
        self.env.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.env.observation_space()
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        self.env.batched_action_space()
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        self.env.batched_observation_space()
    }

    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = WrappedVectorEnv::reset(self, options)?;
        Ok(VectorResetReturn {
            observations: reset.observations,
            infos: reset.infos,
            reset_mask: reset.reset_mask,
        })
    }

    fn step(&mut self, actions: Self::BatchedActionTensorLike) -> Result<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        let step = WrappedVectorEnv::step(self, actions)?;
        Ok(VectorStepReturn {
            observations: step.observations,
            rewards: step.rewards,
            terminations: step.terminations,
            truncations: step.truncations,
            infos: step.infos,
            auto_reset_mask: step.auto_reset_mask,
            final_observation_mask: step.final_observation_mask,
            final_observations: step.final_observations,
            final_infos: step.final_infos,
        })
    }

    fn render(&mut self) -> Result<Vec<Box<dyn RenderOutput>>> {
        WrappedVectorEnv::render(self)
    }

    fn close(&mut self) -> Result<()> {
        WrappedVectorEnv::close(self)
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::{Env, EnvConfig, Info, ResetReturn, StepReturn, SyncVectorEnv};
    use crate::space::{BoxSpace, DiscreteSpace};

    type Obs = ndarray::Array<f32, ndarray::IxDyn>;
    type Act = ndarray::Array<usize, ndarray::IxDyn>;

    #[derive(Clone, Copy)]
    struct TestEnvConfig {
        terminal_at: usize,
    }

    impl EnvConfig for TestEnvConfig {}

    /// Minimal [`Env`] used to exercise [`WrappedVectorEnv`] end to end through the real
    /// [`SyncVectorEnv`] vectorization adapter: rewards count up by 1 each step and the episode
    /// terminates after `terminal_at` steps.
    struct TestEnv {
        terminal_at: usize,
        action_space: DiscreteSpace,
        observation_space: BoxSpace<f32>,
        state: Option<usize>,
    }

    impl Env for TestEnv {
        type DType = f32;
        type TensorLike = Obs;
        type ActionDType = usize;
        type ActionTensorLike = Act;
        type Config = TestEnvConfig;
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

        fn new(cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                terminal_at: cfg.terminal_at,
                action_space: DiscreteSpace::new(2)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
                state: None,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            let state = self
                .state
                .as_mut()
                .expect("TestEnv::step called before reset");
            *state += 1;
            let terminated = *state >= self.terminal_at;
            Ok(StepReturn {
                observation: obs(*state),
                reward: 1.0,
                terminated,
                truncated: false,
                info: Info::new(),
            })
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            self.state = Some(0);
            Ok(ResetReturn {
                observation: obs(0),
                info: Info::new(),
            })
        }
    }

    fn obs(state: usize) -> Obs {
        Obs::from_shape_vec(ndarray::IxDyn(&[1]), vec![state as f32]).unwrap()
    }

    fn actions(values: &[usize]) -> Act {
        Act::from_shape_vec(ndarray::IxDyn(&[values.len(), 1]), values.to_vec()).unwrap()
    }

    fn sync_env(terminal_at: usize) -> SyncVectorEnv<TestEnv> {
        SyncVectorEnv::from_envs(
            vec![
                TestEnv::new(TestEnvConfig { terminal_at }).unwrap(),
                TestEnv::new(TestEnvConfig { terminal_at }).unwrap(),
            ],
            VectorAutoResetMode::Disabled,
        )
        .unwrap()
    }

    /// A trivial batch-aware [`VectorWrapper`] that rescales every worker's reward by a fixed
    /// factor, proving [`VectorWrapper::wrap_rewards`] is threaded through [`WrappedVectorEnv`].
    struct RewardScale {
        factor: f32,
        calls: usize,
    }

    impl<V: VectorEnv<RewardType = f32>> VectorWrapper<V> for RewardScale {
        fn wrap_rewards(&mut self, _env: &V, rewards: &mut Vec<V::RewardType>) -> Result<()> {
            self.calls += 1;
            for reward in rewards.iter_mut() {
                *reward *= self.factor;
            }
            Ok(())
        }
    }

    #[test]
    fn wrapped_vector_env_scales_rewards_through_a_real_vector_env() {
        let mut wrapped = WrappedVectorEnv::new(
            sync_env(10),
            RewardScale {
                factor: 10.0,
                calls: 0,
            },
        );

        wrapped.reset(VectorResetOptions::new()).unwrap();
        let step = wrapped.step(actions(&[0, 1])).unwrap();

        assert_eq!(
            step.rewards,
            vec![10.0, 10.0],
            "reward hook scaled every worker's reward"
        );
        assert_eq!(wrapped.wrapper.calls, 1);

        let step = wrapped.step(actions(&[0, 1])).unwrap();
        assert_eq!(step.rewards, vec![10.0, 10.0]);
        assert_eq!(wrapped.wrapper.calls, 2);
    }

    #[test]
    fn wrapped_vector_env_delegates_spaces_and_num_envs_unchanged() {
        let wrapped = WrappedVectorEnv::new(
            sync_env(10),
            RewardScale {
                factor: 1.0,
                calls: 0,
            },
        );

        assert_eq!(wrapped.num_envs(), 2);
        assert_eq!(
            wrapped.batched_action_space().num_envs(),
            wrapped.env.batched_action_space().num_envs()
        );
        assert_eq!(
            wrapped.batched_observation_space().num_envs(),
            wrapped.env.batched_observation_space().num_envs()
        );
    }

    #[test]
    fn wrapped_vector_env_as_vector_env_round_trips_step_and_reset() {
        let mut wrapped: WrappedVectorEnv<SyncVectorEnv<TestEnv>, RewardScale> =
            WrappedVectorEnv::new(
                sync_env(10),
                RewardScale {
                    factor: 2.0,
                    calls: 0,
                },
            );

        let reset = VectorEnv::reset(&mut wrapped, VectorResetOptions::new()).unwrap();
        assert_eq!(reset.observations.shape(), &[2, 1]);

        let step = VectorEnv::step(&mut wrapped, actions(&[0, 1])).unwrap();
        assert_eq!(step.rewards, vec![2.0, 2.0]);
    }
}
