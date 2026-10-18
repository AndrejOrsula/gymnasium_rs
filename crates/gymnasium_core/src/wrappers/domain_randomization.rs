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

use super::param_sampler::{ParamSampler, SamplerRng, sampler_rng};
use crate::{
    EnvParams, EnvironmentOperation, GymnasiumError, MutationDisposition, ParameterizedEnv, Result,
    env::{Env, RenderOutput, ResetOptions, ResetReturn, StepReturn},
    utils::error::{
        catch_provider_call, environment_operation_error, provider_unknown, reports_unchanged,
    },
};

/// An environment that draws a fresh parameter set at every reset.
#[derive(Debug)]
pub struct DomainRandomization<E>
where
    E: Env + ParameterizedEnv,
{
    env: E,
    sampler: ParamSampler<E::Params>,
    base: E::Params,
    rng: SamplerRng,
    disposition: MutationDisposition,
    close_started: bool,
    close_succeeded: bool,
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
            disposition: MutationDisposition::Unchanged,
            close_started: false,
            close_succeeded: false,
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
    ///
    /// The base is fixed at construction. [`ParameterizedEnv::set_params`] replaces only the
    /// current level: the next reset that draws starts from this base again, so a field the
    /// sampler does not draw returns to its construction value. A reset's params map overlays
    /// one draw; to change a field for every later draw, wrap an environment built with it.
    pub const fn base_params(&self) -> &E::Params {
        &self.base
    }

    /// The sampler this wrapper draws with.
    pub const fn sampler(&self) -> &ParamSampler<E::Params> {
        &self.sampler
    }

    /// The last known provider disposition.
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    /// Refuse an operation while the provider state is not known healthy. A reset is the
    /// recovery path, as for [`WrappedEnv`](super::WrappedEnv) and a vector randomization, so it
    /// is refused only after close.
    fn ensure_operable(&self, operation: EnvironmentOperation) -> Result<()> {
        let recovers = matches!(operation, EnvironmentOperation::Reset)
            && !matches!(self.disposition, MutationDisposition::Closed);
        if recovers || matches!(self.disposition, MutationDisposition::Unchanged) {
            Ok(())
        } else {
            Err(environment_operation_error(
                operation,
                self.disposition,
                GymnasiumError::EnvLifecycleError(
                    "domain-randomization provider state is not known healthy; reconstruct before reuse"
                        .to_string(),
                ),
            ))
        }
    }

    fn fail_operation<T>(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> Result<T> {
        self.disposition = if matches!(operation, EnvironmentOperation::Close) {
            MutationDisposition::Closed
        } else {
            MutationDisposition::ProviderUnknown
        };
        Err(provider_unknown(operation, source))
    }

    /// Stage one level and prove its reset request before crossing into the
    /// provider. The sampler and candidate remain local until every check has
    /// passed, so sampling and validation failures leave both unchanged.
    fn prepare_reset(
        &self,
        options: &ResetOptions,
        rng: &mut SamplerRng,
    ) -> Result<(E::Params, bool)> {
        catch_provider_call(EnvironmentOperation::Reset, || {
            self.env.preflight_reset_with(options)
        })?;
        let request = if options.info().is_empty()
            || options.info().keys().any(|key| {
                matches!(
                    key.as_str(),
                    crate::PARAMS_KEY | crate::INITIAL_STATE_KEY | crate::TAG_KEY
                )
            }) {
            Some(options.native_scalar_reset_reserved()?)
        } else {
            None
        };
        let mut params = if self.sampler.is_empty() {
            self.env.params().clone()
        } else {
            catch_provider_call(EnvironmentOperation::SetParams, || {
                self.sampler.sample_staged(&self.base, rng)
            })?
        };
        if let Some(map) = request.as_ref().and_then(|request| request.params) {
            params.apply_map(map, true)?;
        }
        catch_provider_call(EnvironmentOperation::Reset, || {
            self.env.validate_reset_candidate(
                &params,
                request
                    .as_ref()
                    .and_then(|request| request.initial_state.as_deref()),
            )
        })?;
        Ok((params, !self.sampler.is_empty()))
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
        self.ensure_operable(EnvironmentOperation::Step)?;
        let step = match catch_provider_call(EnvironmentOperation::Step, || self.env.step(action)) {
            Ok(step) => step,
            Err(source) if reports_unchanged(&source) => return Err(source),
            Err(source) => return self.fail_operation(EnvironmentOperation::Step, source),
        };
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
        self.reset_with(ResetOptions::new())
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_operable(EnvironmentOperation::Reset)?;
        // Stage the sampler stream and candidate first. The provider sees
        // reset options only after the candidate has passed parameter and
        // initial-state preflight. Explicit params are consumed after the
        // successful install, so replay wins without a second setter call.
        let mut staged_rng = match options.seed() {
            Some(seed) => sampler_rng(Some(seed)),
            None => SamplerRng::deserialize_state(&self.rng.serialize_state()),
        };
        let (params, install) = self.prepare_reset(&options, &mut staged_rng)?;
        self.rng = staged_rng;
        if install
            && let Err(source) = catch_provider_call(EnvironmentOperation::SetParams, || {
                self.env.set_params(params)
            })
        {
            return self.fail_operation(EnvironmentOperation::SetParams, source);
        }
        let reset_options = if install {
            options.without_reserved_params()
        } else {
            options
        };
        let reset = match catch_provider_call(EnvironmentOperation::Reset, || {
            self.env.reset_with(reset_options)
        }) {
            Ok(reset) => reset,
            // Nothing was installed, so an inner refusal that changed nothing leaves this
            // wrapper as it was, as for `step`. After an install the level did change, so the
            // refusal no longer describes this wrapper and it poisons.
            Err(source) if !install && reports_unchanged(&source) => return Err(source),
            Err(source) => return self.fail_operation(EnvironmentOperation::Reset, source),
        };
        self.disposition = MutationDisposition::Unchanged;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> Result<()> {
        self.ensure_operable(EnvironmentOperation::Reset)?;
        self.env.preflight_reset_with(options)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        self.ensure_operable(EnvironmentOperation::Render)?;
        match catch_provider_call(EnvironmentOperation::Render, || self.env.render()) {
            Ok(output) => Ok(output),
            Err(source) => self.fail_operation(EnvironmentOperation::Render, source),
        }
    }

    fn close(&mut self) -> Result<()> {
        if self.close_started {
            // Closing again after a successful close is a no-op, as for `WrappedEnv`; only a
            // failed close stays an error. A failed close also leaves the disposition `Closed`,
            // so success is tracked on its own.
            if self.close_succeeded {
                return Ok(());
            }
            return Err(environment_operation_error(
                EnvironmentOperation::Close,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(
                    "domain-randomization close was already attempted".to_string(),
                ),
            ));
        }
        self.close_started = true;
        match catch_provider_call(EnvironmentOperation::Close, || self.env.close()) {
            Ok(()) => {
                self.disposition = MutationDisposition::Closed;
                self.close_succeeded = true;
                Ok(())
            }
            Err(source) => self.fail_operation(EnvironmentOperation::Close, source),
        }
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

    fn validate_params(&self, params: &Self::Params) -> Result<()> {
        self.env.validate_params(params)
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> Result<()> {
        self.env.validate_reset_candidate(params, initial_state)
    }

    fn set_params(&mut self, params: Self::Params) -> Result<()> {
        self.ensure_operable(EnvironmentOperation::SetParams)?;
        match catch_provider_call(EnvironmentOperation::SetParams, || {
            self.env.set_params(params)
        }) {
            Ok(()) => Ok(()),
            Err(source) if reports_unchanged(&source) => Err(source),
            Err(source) => self.fail_operation(EnvironmentOperation::SetParams, source),
        }
    }

    fn params_schema() -> crate::ParamSchema
    where
        Self: Sized,
    {
        <E::Params as EnvParams>::schema()
    }
}
