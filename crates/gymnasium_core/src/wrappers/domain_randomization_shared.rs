//! The reset-candidate staging shared by the scalar
//! [`DomainRandomization`](super::domain_randomization::DomainRandomization) and the vector
//! [`VectorDomainRandomization`](super::vector_domain_randomization::VectorDomainRandomization).
//!
//! A scalar reset is one lane of a vector reset: draw the lane's level from its base on a staged
//! sampler stream, overlay the reset request's parameter map, and prove the candidate together
//! with the request's initial state, all before anything is installed. Each wrapper keeps its own
//! lifecycle and lane selection. They differ only in how a panicking provider call is attributed:
//! the scalar wrapper guards each call itself, while the vector environment already runs the
//! whole preparation inside one guard ([`Guard`]).

use super::param_sampler::{ParamSampler, SamplerRng, sampler_rng};
use crate::env::EnvParams;
use crate::utils::error::catch_provider_call;
use crate::{EnvironmentOperation, NativeResetRequest, ParameterizedEnv, Result};

/// How a provider call made while staging a candidate is guarded against panics.
#[derive(Debug, Clone, Copy)]
pub(super) enum Guard {
    /// Each call is guarded on its own: a sampler panic reports
    /// [`EnvironmentOperation::SetParams`], a candidate-validation panic
    /// [`EnvironmentOperation::Reset`].
    PerCall,
    /// The caller already runs the whole preparation inside one guard.
    Enclosing,
}

impl Guard {
    fn call<T>(
        self,
        operation: EnvironmentOperation,
        call: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        match self {
            Self::PerCall => catch_provider_call(operation, call),
            Self::Enclosing => call(),
        }
    }
}

/// The sampler stream one reset draws from: reseeded when the reset carries a seed, otherwise a
/// copy of `rng`. The caller publishes it only once every candidate of the reset has passed, so
/// a rejected reset leaves `rng` unchanged.
pub(super) fn staged_stream(rng: &SamplerRng, seed: Option<u64>) -> SamplerRng {
    match seed {
        Some(seed) => sampler_rng(Some(seed)),
        None => SamplerRng::deserialize_state(&rng.serialize_state()),
    }
}

/// Stage one lane's reset candidate: a draw from `base` on `rng` (an empty sampler keeps the
/// environment's current level), overlaid with `request`'s parameter map and proven against
/// `env` together with `request`'s initial state.
///
/// Returns the level to install, or `None` when the sampler is empty and nothing is installed;
/// the candidate is proven either way.
pub(super) fn reset_candidate<E: ParameterizedEnv>(
    env: &E,
    sampler: &ParamSampler<E::Params>,
    base: &E::Params,
    rng: &mut SamplerRng,
    request: &NativeResetRequest<'_>,
    guard: Guard,
) -> Result<Option<E::Params>> {
    use crate::ParamWritePolicy;

    let mut candidate = if sampler.is_empty() {
        env.params().clone()
    } else {
        guard.call(EnvironmentOperation::SetParams, || {
            sampler.sample_staged(base, rng)
        })?
    };
    if let Some(map) = request.params {
        candidate.apply_map(map, ParamWritePolicy::DynamicOnly)?;
    }
    guard.call(EnvironmentOperation::Reset, || {
        env.validate_reset_candidate(&candidate, request.initial_state.as_deref())
    })?;
    Ok((!sampler.is_empty()).then_some(candidate))
}
