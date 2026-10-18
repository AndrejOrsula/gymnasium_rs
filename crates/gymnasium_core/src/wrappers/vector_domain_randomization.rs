//! Draw a fresh level per lane at each reset boundary.
//!
//! The scalar wrapper resamples at every reset, which is the whole story when there is one
//! episode at a time. A batched environment autoresets lanes independently, so "every reset" has
//! to mean "every lane selected for reset". Automatic reset preparation is scheduled by the
//! inner vector lifecycle: `NextStep` prepares a lane at the start of the following step, while
//! `SameStep` prepares it after its terminal step and before its immediate reset.
//!
//! The terminal observation and info remain attached to the episode that ended. A level is written
//! only at the reset boundary that starts the next episode, so a live episode is never changed by
//! preparation for a future reset.

use super::param_sampler::{ParamSampler, SamplerRng, sampler_rng};
use crate::env::VectorResetPlan;
use crate::{
    BatchSpace, ParameterizedEnv, Result, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn,
    env::{Env, EnvParams, Info, RenderOutput},
};

/// A batched environment whose lanes each carry their own randomized level.
///
/// Sampling uses one ChaCha12 stream in ascending selected-lane order. A reset
/// seed reseeds that stream only when its lane is selected; when several
/// selected lanes provide seeds, the lowest lane wins. Each lane otherwise
/// samples from the parameters captured for that lane at construction.
pub struct VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    envs: SyncVectorEnv<E>,
    sampler: ParamSampler<E::Params>,
    bases: Vec<E::Params>,
    rng: SamplerRng,
}

impl<E> std::fmt::Debug for VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
    SyncVectorEnv<E>: std::fmt::Debug,
    ParamSampler<E::Params>: std::fmt::Debug,
    E::Params: std::fmt::Debug,
{
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VectorDomainRandomization")
            .field("envs", &self.envs)
            .field("sampler", &self.sampler)
            .field("bases", &self.bases)
            .field("rng", &self.rng)
            .finish()
    }
}

impl<E> VectorDomainRandomization<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv,
    E::ActionSpace: Clone,
    E::ObservationSpace: Clone,
{
    /// Wrap `envs`, drawing the fields `sampler` declares from each lane's
    /// construction parameters.
    ///
    /// Bases are retained per lane. A homogeneous vector has compatible
    /// spaces, but parameter values may intentionally differ.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`SyncVectorEnv::worker_params`]. Every index read
    /// here is below [`VectorEnv::num_envs`], which is the worker count, so this
    /// does not fail in practice; the sampler is validated only when it draws.
    pub fn new(envs: SyncVectorEnv<E>, sampler: ParamSampler<E::Params>) -> Result<Self> {
        let bases = (0..envs.num_envs())
            .map(|worker_index| envs.worker_params(worker_index).cloned())
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            envs,
            sampler,
            bases,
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`](crate::GymnasiumError::ValueError) if
    /// `worker_index` is not below the number of workers.
    pub fn worker_params(&self, worker_index: usize) -> Result<&E::Params> {
        self.envs.worker_params(worker_index)
    }

    /// Stage candidates in ascending lane order. The caller has already
    /// validated the vector reset plan and preflighted every selected lane's
    /// options, so an all-false mask does no sampling and cannot reseed the
    /// sampler.
    fn prepare_candidates(
        sampler: &ParamSampler<E::Params>,
        bases: &[E::Params],
        rng: &mut SamplerRng,
        envs: &[E],
        plan: &VectorResetPlan,
    ) -> Result<Vec<Option<E::Params>>> {
        let indices = plan
            .reset_mask()
            .iter()
            .enumerate()
            .filter_map(|(index, selected)| selected.then_some(index))
            .collect::<Vec<_>>();
        if indices.is_empty() {
            return Ok(vec![None; envs.len()]);
        }

        // Decode every selected lane's reserved options before any callback
        // draw. Provider preflight already admitted these exact options in
        // `reset_with_preparation`; this first pass keeps malformed native
        // option payloads from reaching an earlier selected lane's callback.
        let mut requests = vec![None; envs.len()];
        for &worker_index in &indices {
            let options = &plan.worker_options()[worker_index];
            if options.info().is_empty()
                || options.info().keys().any(|key| {
                    matches!(
                        key.as_str(),
                        crate::PARAMS_KEY | crate::INITIAL_STATE_KEY | crate::TAG_KEY
                    )
                })
            {
                requests[worker_index] = Some(options.native_scalar_reset_reserved()?);
            }
        }

        // The whole batch draws from one staged stream, published only after
        // every candidate passes, so each draw advances it in place.
        let mut staged_rng = match indices
            .iter()
            .find_map(|index| plan.worker_options()[*index].seed())
        {
            Some(seed) => sampler_rng(Some(seed)),
            None => SamplerRng::deserialize_state(&rng.serialize_state()),
        };

        let mut prepared = vec![None; envs.len()];
        for worker_index in indices {
            let request = requests[worker_index].as_ref();
            let mut candidate = if sampler.is_empty() {
                envs[worker_index].params().clone()
            } else {
                sampler.sample_staged(&bases[worker_index], &mut staged_rng)?
            };
            if let Some(map) = request.as_ref().and_then(|request| request.params) {
                candidate.apply_map(map, true)?;
            }
            envs[worker_index].validate_reset_candidate(
                &candidate,
                request
                    .as_ref()
                    .and_then(|request| request.initial_state.as_deref()),
            )?;
            if !sampler.is_empty() {
                prepared[worker_index] = Some(candidate);
            }
        }
        *rng = staged_rng;
        Ok(prepared)
    }

    fn prepare_auto_candidates(
        sampler: &ParamSampler<E::Params>,
        bases: &[E::Params],
        rng: &mut SamplerRng,
        envs: &[E],
        indices: &[usize],
    ) -> Result<Vec<Option<E::Params>>> {
        // As in `prepare_candidates`: one staged stream, published only on success.
        let mut staged_rng = SamplerRng::deserialize_state(&rng.serialize_state());
        let mut prepared = Vec::with_capacity(indices.len());
        for &worker_index in indices {
            if sampler.is_empty() {
                prepared.push(None);
                continue;
            }
            let candidate = sampler.sample_staged(&bases[worker_index], &mut staged_rng)?;
            envs[worker_index].validate_reset_candidate(&candidate, None)?;
            prepared.push(Some(candidate));
        }
        *rng = staged_rng;
        Ok(prepared)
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
        let (envs, sampler, bases, rng) =
            (&mut self.envs, &self.sampler, &self.bases, &mut self.rng);
        let reset = envs.reset_with_preparation(
            options,
            |inner, plan| Self::prepare_candidates(sampler, bases, rng, inner, plan),
            |_worker_index, env, candidate| env.set_params(candidate.clone()).map(|()| true),
        )?;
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
        let (envs, sampler, bases, rng) =
            (&mut self.envs, &self.sampler, &self.bases, &mut self.rng);
        let step = envs.step_with_preparation(
            actions,
            |inner, indices, _phase| {
                Self::prepare_auto_candidates(sampler, bases, rng, inner, indices)
            },
            |_worker_index, env, candidate| {
                if let Some(params) = candidate {
                    env.set_params(params.clone()).map(|()| true)
                } else {
                    Ok(false)
                }
            },
        )?;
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
