//! Per-lane parameter doors.

use super::{SyncVectorEnv, refuse, vector_operation_error};
use crate::env::Env;
use crate::{
    EnvParams, EnvironmentOperation, GymnasiumError, Result, VectorOperation,
    utils::error::catch_provider_call,
};

/// Per-lane parameter doors.
///
/// These are inherent methods rather than a trait so that a `SyncVectorEnv` over an environment
/// with no parameters is entirely unaffected: the bound is checked per method, at the call site.
///
/// The point of a per-lane door is that an outer procedure can retarget one lane, leaving the
/// other lanes' trajectories untouched. That is what a level-design or curriculum loop needs
/// while the batch keeps stepping, and it is why these writes touch no worker state, no space,
/// and no random number generator.
impl<E: Env + crate::ParameterizedEnv> SyncVectorEnv<E> {
    /// The parameters of one lane.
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
            refuse(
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
        .map_err(|source| refuse(VectorOperation::SetParams, Some(worker_index), source))
    }

    fn commit_params(
        &mut self,
        worker_index: usize,
        params: E::Params,
        committed_workers: &mut Vec<usize>,
    ) -> Result<()> {
        match catch_provider_call(EnvironmentOperation::SetParams, || {
            self.envs[worker_index].set_params(params)
        }) {
            Ok(()) => {
                committed_workers.push(worker_index);
                Ok(())
            }
            Err(source) => Err(self.poison(
                VectorOperation::SetParams,
                worker_index,
                std::mem::take(committed_workers),
                source,
            )),
        }
    }

    /// Retarget one lane after non-mutating per-instance preflight.
    pub fn set_worker_params(&mut self, worker_index: usize, params: E::Params) -> Result<()> {
        self.ensure_params_allowed()?;
        self.preflight_params(worker_index, &params)?;
        self.commit_params(worker_index, params, &mut Vec::new())
    }

    /// Retarget every lane from one parameter set per lane.
    ///
    /// Preflight, including copying every candidate, leaves every lane unchanged on rejection.
    /// A provider failure during commit reports completed workers and poisons the aggregate;
    /// no rollback is attempted.
    pub fn set_all_params(&mut self, params: &[E::Params]) -> Result<()> {
        self.ensure_params_allowed()?;
        if params.len() != self.envs.len() {
            return Err(refuse(
                VectorOperation::SetParams,
                None,
                GymnasiumError::ValueError(format!(
                    "expected one parameter set per worker ({}), got {}",
                    self.envs.len(),
                    params.len()
                )),
            ));
        }
        for (worker_index, candidate) in params.iter().enumerate() {
            self.preflight_params(worker_index, candidate)?;
        }
        let mut prepared = Vec::with_capacity(params.len());
        for (worker_index, candidate) in params.iter().enumerate() {
            let candidate =
                catch_provider_call(EnvironmentOperation::SetParams, || Ok(candidate.clone()))
                    .map_err(|source| {
                        refuse(VectorOperation::SetParams, Some(worker_index), source)
                    })?;
            prepared.push(candidate);
        }
        let mut committed_workers = Vec::with_capacity(params.len());
        for (worker_index, candidate) in prepared.into_iter().enumerate() {
            self.commit_params(worker_index, candidate, &mut committed_workers)?;
        }
        Ok(())
    }

    /// Apply the same partial `Dynamic` parameter map to every lane.
    pub fn set_all_params_map(
        &mut self,
        map: &std::collections::BTreeMap<String, crate::InfoValue>,
    ) -> Result<()> {
        self.ensure_params_allowed()?;
        let mut updated = Vec::with_capacity(self.envs.len());
        for (worker_index, env) in self.envs.iter().enumerate() {
            let params = catch_provider_call(EnvironmentOperation::SetParams, || {
                let mut params = env.params().clone();
                params.apply_map(map, true)?;
                Ok(params)
            })
            .map_err(|source| refuse(VectorOperation::SetParams, Some(worker_index), source))?;
            updated.push(params);
        }
        self.set_all_params(&updated)
    }

    /// Apply a partial `Dynamic` parameter map to ONE lane, leaving every other lane alone.
    ///
    /// This is the door a population-based or level-replay loop needs: lanes hold different
    /// levels at the same time, so a write to one lane must not be a write to the batch.
    pub fn set_worker_params_map(
        &mut self,
        worker_index: usize,
        map: &std::collections::BTreeMap<String, crate::InfoValue>,
    ) -> Result<()> {
        self.ensure_params_allowed()?;
        let current = self.envs.get(worker_index).ok_or_else(|| {
            refuse(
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
            params.apply_map(map, true)?;
            Ok(params)
        })
        .map_err(|source| refuse(VectorOperation::SetParams, Some(worker_index), source))?;
        self.set_worker_params(worker_index, params)
    }
}
