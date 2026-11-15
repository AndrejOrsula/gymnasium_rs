//! Per-lane parameter doors.

use super::{SyncVectorEnv, vector_operation_error};
use crate::env::Env;
use crate::utils::error::catch_provider_call;
use crate::{
    EnvParams, EnvironmentOperation, GymnasiumError, InfoValue, ParameterizedEnv, Result,
    VectorOperation,
};
use std::collections::BTreeMap;

/// Per-lane parameter doors.
///
/// These are inherent methods rather than a trait so that a `SyncVectorEnv` over an environment
/// with no parameters is entirely unaffected: the bound is checked per method, at the call site.
///
/// The point of a per-lane door is that an outer procedure can retarget one lane, leaving the
/// other lanes' trajectories untouched. That is what a level-design or curriculum loop needs
/// while the batch keeps stepping, and it is why these writes touch no worker state, no space,
/// and no random number generator.
impl<E: Env + ParameterizedEnv> SyncVectorEnv<E> {
    /// The parameters of one lane.
    ///
    /// # Errors
    ///
    /// Returns a bare [`GymnasiumError::ValueError`] when `worker_index` is out of range.
    pub fn worker_params(&self, worker_index: usize) -> Result<&E::Params> {
        let env = self.envs.get(worker_index).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "worker index {worker_index} is out of range for {} workers",
                self.envs.len()
            ))
        })?;
        Ok(env.params())
    }

    fn ensure_params_allowed(&self) -> Result<()> {
        if self.close_started || self.poisoned {
            return Err(vector_operation_error(
                VectorOperation::SetParams,
                None,
                Vec::new(),
                self.disposition(),
                GymnasiumError::EnvLifecycleError(
                    "parameter write requires a healthy vector environment".to_string(),
                ),
            ));
        }
        Ok(())
    }

    fn preflight_params(&self, worker_index: usize, candidate: &E::Params) -> Result<()> {
        let env = self.envs.get(worker_index).ok_or_else(|| {
            super::refuse(
                VectorOperation::SetParams,
                Some(worker_index),
                GymnasiumError::ValueError(format!(
                    "worker index {worker_index} is out of range for {} workers",
                    self.envs.len()
                )),
            )
        })?;
        catch_provider_call(EnvironmentOperation::SetParams, || {
            env.validate_params(candidate)
        })
        .map_err(|source| super::refuse(VectorOperation::SetParams, Some(worker_index), source))
    }

    fn preflight_all_params(&self, params: &[E::Params]) -> Result<()> {
        for (worker_index, candidate) in params.iter().enumerate() {
            self.preflight_params(worker_index, candidate)?;
        }
        Ok(())
    }

    fn commit_params(
        &mut self,
        worker_index: usize,
        params: E::Params,
        committed_prefix: usize,
    ) -> Result<()> {
        match catch_provider_call(EnvironmentOperation::SetParams, || {
            self.envs[worker_index].set_params(params)
        }) {
            Ok(()) => Ok(()),
            Err(source) => Err(self.poison(
                VectorOperation::SetParams,
                worker_index,
                (0..committed_prefix).collect(),
                source,
            )),
        }
    }

    fn commit_all_params_owned(&mut self, params: Vec<E::Params>) -> Result<()> {
        for (worker_index, candidate) in params.into_iter().enumerate() {
            self.commit_params(worker_index, candidate, worker_index)?;
        }
        Ok(())
    }

    /// Retarget one lane after non-mutating per-instance preflight.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::SetParams`] carrying
    /// the current disposition ([`MutationDisposition::Closed`] or
    /// [`MutationDisposition::Poisoned`]) when close has begun or the aggregate is poisoned.
    /// Returns [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::Unchanged`]
    /// when `worker_index` is out of range or the lane's [`ParameterizedEnv::validate_params`]
    /// rejects `params`. If [`ParameterizedEnv::set_params`] then fails or panics, returns
    /// [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::ProviderUnknown`],
    /// listing the lanes already committed, and poisons the aggregate. Provider panics are reported
    /// as a [`GymnasiumError::ValueError`] source.
    ///
    /// [`MutationDisposition::Closed`]: crate::MutationDisposition::Closed
    /// [`MutationDisposition::Poisoned`]: crate::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: crate::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Unchanged`]: crate::MutationDisposition::Unchanged
    /// [`ParameterizedEnv::set_params`]: crate::ParameterizedEnv::set_params
    /// [`ParameterizedEnv::validate_params`]: crate::ParameterizedEnv::validate_params
    pub fn set_worker_params(&mut self, worker_index: usize, params: E::Params) -> Result<()> {
        self.ensure_params_allowed()?;
        self.preflight_params(worker_index, &params)?;
        self.commit_params(worker_index, params, 0)
    }

    /// Retarget every lane from one parameter set per lane.
    ///
    /// Preflight, including copying every candidate, leaves every lane unchanged on rejection.
    /// A provider failure during commit reports completed workers and poisons the aggregate;
    /// no rollback is attempted.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::SetParams`] carrying
    /// the current disposition ([`MutationDisposition::Closed`] or
    /// [`MutationDisposition::Poisoned`]) when close has begun or the aggregate is poisoned.
    /// Returns [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::Unchanged`]
    /// when `params.len()` differs from the worker count, a lane's
    /// [`ParameterizedEnv::validate_params`] rejects its candidate, or cloning a candidate panics.
    /// If [`ParameterizedEnv::set_params`] then fails or panics, returns
    /// [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::ProviderUnknown`],
    /// listing the lanes already committed, and poisons the aggregate. Provider panics are reported
    /// as a [`GymnasiumError::ValueError`] source.
    ///
    /// [`MutationDisposition::Closed`]: crate::MutationDisposition::Closed
    /// [`MutationDisposition::Poisoned`]: crate::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: crate::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Unchanged`]: crate::MutationDisposition::Unchanged
    /// [`ParameterizedEnv::set_params`]: crate::ParameterizedEnv::set_params
    /// [`ParameterizedEnv::validate_params`]: crate::ParameterizedEnv::validate_params
    pub fn set_all_params(&mut self, params: &[E::Params]) -> Result<()> {
        self.ensure_params_allowed()?;
        if params.len() != self.envs.len() {
            return Err(super::refuse(
                VectorOperation::SetParams,
                None,
                GymnasiumError::ValueError(format!(
                    "expected one parameter set per worker ({}), got {}",
                    self.envs.len(),
                    params.len()
                )),
            ));
        }
        self.preflight_all_params(params)?;
        let mut prepared = Vec::with_capacity(params.len());
        for (worker_index, candidate) in params.iter().enumerate() {
            let candidate =
                catch_provider_call(EnvironmentOperation::SetParams, || Ok(candidate.clone()))
                    .map_err(|source| {
                        super::refuse(VectorOperation::SetParams, Some(worker_index), source)
                    })?;
            prepared.push(candidate);
        }
        self.commit_all_params_owned(prepared)
    }

    /// Apply the same partial `Dynamic` parameter map to every lane.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::SetParams`] carrying
    /// the current disposition ([`MutationDisposition::Closed`] or
    /// [`MutationDisposition::Poisoned`]) when close has begun or the aggregate is poisoned.
    /// Returns [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::Unchanged`]
    /// when [`EnvParams::apply_map`] rejects `map` for any lane (unknown name, `Static` field, or
    /// invalid value) or a lane's [`ParameterizedEnv::validate_params`] rejects the result; no lane
    /// is written then. If [`ParameterizedEnv::set_params`] then fails or panics, returns
    /// [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::ProviderUnknown`],
    /// listing the lanes already committed, and poisons the aggregate. Provider panics are reported
    /// as a [`GymnasiumError::ValueError`] source.
    ///
    /// [`MutationDisposition::Closed`]: crate::MutationDisposition::Closed
    /// [`MutationDisposition::Poisoned`]: crate::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: crate::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Unchanged`]: crate::MutationDisposition::Unchanged
    /// [`ParameterizedEnv::set_params`]: crate::ParameterizedEnv::set_params
    /// [`ParameterizedEnv::validate_params`]: crate::ParameterizedEnv::validate_params
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> Result<()> {
        use crate::ParamWritePolicy;

        self.ensure_params_allowed()?;
        let mut updated = Vec::with_capacity(self.envs.len());
        for (worker_index, env) in self.envs.iter().enumerate() {
            let params = catch_provider_call(EnvironmentOperation::SetParams, || {
                let mut params = env.params().clone();
                params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
                Ok(params)
            })
            .map_err(|source| {
                super::refuse(VectorOperation::SetParams, Some(worker_index), source)
            })?;
            updated.push(params);
        }
        self.preflight_all_params(&updated)?;
        self.commit_all_params_owned(updated)
    }

    /// Apply a partial `Dynamic` parameter map to ONE lane, leaving every other lane alone.
    ///
    /// This is the door a population-based or level-replay loop needs: lanes hold different
    /// levels at the same time, so a write to one lane must not be a write to the batch.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VectorOperationError`] for [`VectorOperation::SetParams`] carrying
    /// the current disposition ([`MutationDisposition::Closed`] or
    /// [`MutationDisposition::Poisoned`]) when close has begun or the aggregate is poisoned.
    /// Returns [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::Unchanged`]
    /// when `worker_index` is out of range, [`EnvParams::apply_map`] rejects `map`, or the lane's
    /// [`ParameterizedEnv::validate_params`] rejects the result. If
    /// [`ParameterizedEnv::set_params`] then fails or panics, returns
    /// [`GymnasiumError::VectorOperationError`] with [`MutationDisposition::ProviderUnknown`],
    /// listing the lanes already committed, and poisons the aggregate. Provider panics are reported
    /// as a [`GymnasiumError::ValueError`] source.
    ///
    /// [`MutationDisposition::Closed`]: crate::MutationDisposition::Closed
    /// [`MutationDisposition::Poisoned`]: crate::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: crate::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Unchanged`]: crate::MutationDisposition::Unchanged
    /// [`ParameterizedEnv::set_params`]: crate::ParameterizedEnv::set_params
    /// [`ParameterizedEnv::validate_params`]: crate::ParameterizedEnv::validate_params
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> Result<()> {
        use crate::ParamWritePolicy;

        self.ensure_params_allowed()?;
        let current = self.envs.get(worker_index).ok_or_else(|| {
            super::refuse(
                VectorOperation::SetParams,
                Some(worker_index),
                GymnasiumError::ValueError(format!(
                    "worker index {worker_index} is out of range for {} workers",
                    self.envs.len()
                )),
            )
        })?;
        let params = catch_provider_call(EnvironmentOperation::SetParams, || {
            let mut params = current.params().clone();
            params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
            Ok(params)
        })
        .map_err(|source| super::refuse(VectorOperation::SetParams, Some(worker_index), source))?;
        self.set_worker_params(worker_index, params)
    }
}
