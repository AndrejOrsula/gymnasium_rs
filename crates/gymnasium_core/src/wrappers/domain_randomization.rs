//! Draw a fresh level at every reset.
//!
//! This is the smallest useful consumer of the parameter contract: an environment plus a
//! [`ParamSampler`], resampled on each reset. It is a concrete type rather than a
//! [`super::Wrapper`] implementation because it must WRITE to the environment before the reset
//! draw happens, and the wrapper hooks deliberately hand out only a shared reference.
//!
//! Seeding a reset reproduces the whole episode, and the level is part of the episode, so a
//! seeded reset re-seeds the sampler as well and draws the same level again. A loop that wants a
//! sequence of different levels seeds once and then resets without a seed, which is also how it
//! would drive the environment underneath.
//!
//! The property that makes it safe to turn on is that it does not move the environment's own
//! random stream. The wrapper forwards the caller's seed to the environment unchanged and seeds
//! its own generator from a derived stream, so an environment wrapped in an EMPTY randomization
//! produces the same trajectory, observation for observation, as the same environment unwrapped.
//! Without that, every seeded comparison across a randomization boundary would differ for a
//! reason unrelated to the parameters.

use rand::rngs::StdRng;

use super::param_sampler::{sampler_rng, ParamSampler};
use crate::{
    env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn},
    EnvParams, ParameterizedEnv, Result,
};

/// An environment that draws a fresh parameter set at every reset.
pub struct DomainRandomization<E>
where
    E: Env + ParameterizedEnv,
{
    env: E,
    sampler: ParamSampler<E::Params>,
    base: E::Params,
    rng: StdRng,
}

impl<E> DomainRandomization<E>
where
    E: Env + ParameterizedEnv,
{
    /// Wrap `env`, drawing the fields `sampler` declares from the environment's CURRENT
    /// parameters as the base.
    ///
    /// The base matters: fields the sampler does not draw keep the value the environment was
    /// built with, so a caller can construct a deliberately non-default environment and randomize
    /// only part of it.
    #[must_use]
    pub fn new(env: E, sampler: ParamSampler<E::Params>) -> Self {
        let base = env.params().clone();
        Self {
            env,
            sampler,
            base,
            rng: sampler_rng(None),
        }
    }

    /// The wrapped environment.
    pub const fn env(&self) -> &E {
        &self.env
    }

    /// The wrapped environment, mutably.
    pub const fn env_mut(&mut self) -> &mut E {
        &mut self.env
    }

    /// Unwrap, returning the environment with whatever level it was last given.
    pub fn into_inner(self) -> E {
        self.env
    }

    /// The parameters every draw starts from.
    pub const fn base_params(&self) -> &E::Params {
        &self.base
    }

    /// The sampler this wrapper draws with.
    pub const fn sampler(&self) -> &ParamSampler<E::Params> {
        &self.sampler
    }

    /// Draw and install one level. Skipped entirely for an empty sampler, so an empty
    /// randomization performs no write at all rather than writing the base back.
    fn resample(&mut self) -> Result<()> {
        if self.sampler.is_empty() {
            return Ok(());
        }
        let params = self.sampler.sample(&self.base, &mut self.rng)?;
        self.env.set_params(params)
    }
}

impl<E> Env for DomainRandomization<E>
where
    E: Env + ParameterizedEnv,
{
    type DType = E::DType;
    type TensorLike = E::TensorLike;
    type ActionDType = E::ActionDType;
    type ActionTensorLike = E::ActionTensorLike;
    type Config = E::Config;
    type ActionSpace = E::ActionSpace;
    type ObservationSpace = E::ObservationSpace;
    type RewardType = E::RewardType;
    type InfoType = E::InfoType;

    fn action_space(&self) -> &Self::ActionSpace {
        self.env.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.env.observation_space()
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(E::new(cfg)?, ParamSampler::new()))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let step = self.env.step(action)?;
        Ok(StepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.resample()?;
        let reset = self.env.reset()?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        // Reseed the sampler from a DERIVED stream before drawing, so a seeded reset is
        // reproducible while the environment's own stream is left exactly where the caller's seed
        // puts it. The environment then receives the caller's options untouched, which means an
        // explicit `params` entry in those options wins: a caller pinning a level is replaying
        // something, and a replay must not be overwritten by a fresh draw.
        if let Some(seed) = options.seed() {
            self.rng = sampler_rng(Some(seed));
        }
        self.resample()?;
        let reset = self.env.reset_with(options)?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn render(&mut self) -> Result<RenderOutput> {
        self.env.render()
    }

    fn close(&mut self) -> Result<()> {
        self.env.close()
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }
}

/// The randomized environment still publishes its parameters, so a caller can read the level a
/// reset drew and record it.
impl<E> ParameterizedEnv for DomainRandomization<E>
where
    E: Env + ParameterizedEnv,
{
    type Params = E::Params;

    fn params(&self) -> &Self::Params {
        self.env.params()
    }

    fn validate_params(&self, params: &Self::Params) -> crate::Result<()> {
        self.env.validate_params(params)
    }

    fn set_params(&mut self, params: Self::Params) -> Result<()> {
        self.env.set_params(params)
    }

    fn params_schema() -> crate::ParamSchema
    where
        Self: Sized,
    {
        <E::Params as EnvParams>::schema()
    }
}
