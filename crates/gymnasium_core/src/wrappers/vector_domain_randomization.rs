//! Draw a fresh level per lane, and redraw a lane when its episode ends.
//!
//! The scalar wrapper resamples at every reset, which is the whole story when there is one
//! episode at a time. A batched environment autoresets lanes independently, so "every reset" has
//! to mean "every lane that just ended", and that is what this type adds: after each step it
//! reads the autoreset mask and redraws exactly the lanes it names.
//!
//! Redrawing on the step that ENDS an episode, rather than before the next one, is deliberate.
//! Under the next-step autoreset contract a lane's fresh initial state is drawn at the START of
//! the following step, so a level written now is the level that lane's next episode is drawn
//! from. Waiting would be one episode late.

use rand::rngs::StdRng;

use super::param_sampler::{sampler_rng, ParamSampler};
use crate::{
    env::{Env, Info, RenderOutput, ResetOptions},
    BatchSpace, ParameterizedEnv, Result, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn,
};

/// A batched environment whose lanes each carry their own randomized level.
pub struct VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    envs: SyncVectorEnv<E>,
    sampler: ParamSampler<E::Params>,
    base: E::Params,
    rng: StdRng,
}

impl<E> VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// Wrap `envs`, drawing the fields `sampler` declares from lane 0's current parameters.
    ///
    /// Lane 0 is the base for every lane because a `SyncVectorEnv` is homogeneous by
    /// construction: its lanes are the same environment built the same way.
    pub fn new(envs: SyncVectorEnv<E>, sampler: ParamSampler<E::Params>) -> Result<Self> {
        let base = envs.worker_params(0)?.clone();
        Ok(Self {
            envs,
            sampler,
            base,
            rng: sampler_rng(None),
        })
    }

    /// The wrapped batch.
    pub const fn envs(&self) -> &SyncVectorEnv<E> {
        &self.envs
    }

    /// The wrapped batch, mutably.
    pub const fn envs_mut(&mut self) -> &mut SyncVectorEnv<E> {
        &mut self.envs
    }

    /// Unwrap, returning the batch with whatever levels its lanes were last given.
    pub fn into_inner(self) -> SyncVectorEnv<E> {
        self.envs
    }

    /// One lane's current level.
    pub fn worker_params(&self, worker_index: usize) -> Result<&E::Params> {
        self.envs.worker_params(worker_index)
    }

    /// Draw a level into one lane, leaving the others alone.
    fn resample_worker(&mut self, worker_index: usize) -> Result<()> {
        if self.sampler.is_empty() {
            return Ok(());
        }
        let params = self.sampler.sample(&self.base, &mut self.rng)?;
        self.envs.set_worker_params(worker_index, params)
    }

    /// Draw an independent level into every lane.
    ///
    /// Lanes are drawn in index order from one generator, so a seeded batch is reproducible and
    /// lane `k` always gets the `k`-th draw.
    fn resample_all(&mut self) -> Result<()> {
        if self.sampler.is_empty() {
            return Ok(());
        }
        for worker_index in 0..self.envs.num_envs() {
            let params = self.sampler.sample(&self.base, &mut self.rng)?;
            self.envs.set_worker_params(worker_index, params)?;
        }
        Ok(())
    }
}

impl<E> VectorEnv for VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    type DType = <SyncVectorEnv<E> as VectorEnv>::DType;
    type TensorLike = <SyncVectorEnv<E> as VectorEnv>::TensorLike;
    type BatchedTensorLike = <SyncVectorEnv<E> as VectorEnv>::BatchedTensorLike;
    type ActionDType = <SyncVectorEnv<E> as VectorEnv>::ActionDType;
    type ActionTensorLike = <SyncVectorEnv<E> as VectorEnv>::ActionTensorLike;
    type BatchedActionTensorLike = <SyncVectorEnv<E> as VectorEnv>::BatchedActionTensorLike;
    type ActionSpace = <SyncVectorEnv<E> as VectorEnv>::ActionSpace;
    type ObservationSpace = <SyncVectorEnv<E> as VectorEnv>::ObservationSpace;
    type BatchedActionSpace = BatchSpace<E::ActionSpace>;
    type BatchedObservationSpace = BatchSpace<E::ObservationSpace>;
    type RewardType = <SyncVectorEnv<E> as VectorEnv>::RewardType;

    fn num_envs(&self) -> usize {
        self.envs.num_envs()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.envs.auto_reset_mode()
    }

    fn action_space(&self) -> &Self::ActionSpace {
        VectorEnv::action_space(&self.envs)
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        VectorEnv::observation_space(&self.envs)
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        self.envs.batched_action_space()
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        self.envs.batched_observation_space()
    }

    fn reset(&mut self, options: VectorResetOptions) -> Result<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        // A vector reset carries one option value per lane, not one seed. Lane 0's seed is the
        // sampler's stream seed: the batch is homogeneous and its lanes are seeded from one base,
        // so lane 0 identifies the batch as a whole. With no seeds given the sampler keeps the
        // stream it already has, which is what makes an unseeded batch continue rather than
        // restart its level sequence.
        if let Some(seed) = options
            .worker_options()
            .and_then(|worker| worker.first())
            .and_then(ResetOptions::seed)
        {
            self.rng = sampler_rng(Some(seed));
        }
        self.resample_all()?;
        let reset = self.envs.reset(options)?;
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
        let step = self.envs.step(actions)?;
        // Redraw exactly the lanes that just ended. The mask is this step's own, so a lane that
        // ran on is untouched and keeps the level it is being scored under.
        let ended: Vec<usize> = step
            .auto_reset_mask
            .iter()
            .enumerate()
            .filter_map(|(index, ended)| ended.then_some(index))
            .collect();
        for worker_index in ended {
            self.resample_worker(worker_index)?;
        }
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

    fn render(&mut self) -> Result<Vec<RenderOutput>> {
        self.envs.render()
    }

    fn close(&mut self) -> Result<()> {
        self.envs.close()
    }
}
