//! Owned parameter queries and preflight-before-write operations for remote providers.

use super::{
    AsyncVectorEnv, Env, GymnasiumError, Info, MutationDisposition, Result, VectorEnv,
    VectorOperation, worker,
};
use crate::{EnvParams, EnvironmentOperation, InfoValue, ParameterizedEnv};
use std::collections::BTreeMap;

impl<E> AsyncVectorEnv<E>
where
    E: Env<InfoType = Info> + ParameterizedEnv + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
    E::Params: Send,
{
    /// Read owned parameters from one idle worker.
    ///
    /// # Errors
    /// Returns pending/closed, index or provider errors.
    pub fn worker_params_map(&self, index: usize) -> Result<BTreeMap<String, InfoValue>> {
        self.idle("worker_params_map")?;
        let worker = self.inner.envs.get(index).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "worker index {index} is out of range for {} workers",
                self.num_envs()
            ))
        })?;
        worker::receive(
            &worker.submit(EnvironmentOperation::SetParams, |env| {
                Ok(env.params().to_map())
            })?,
            None,
        )?
    }

    /// Apply a dynamic parameter map to one lane after provider preflight.
    ///
    /// # Errors
    /// Refuses pending, closed, poisoned or invalid requests; provider writes can poison.
    pub fn set_worker_params_map(
        &mut self,
        index: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> Result<()> {
        self.set_params_maps(&[index], map)
    }

    /// Preflight every lane before applying the same dynamic map to all lanes.
    ///
    /// # Errors
    /// Refuses pending, closed, poisoned or invalid requests; provider writes can poison.
    pub fn set_all_params_map(&mut self, map: &BTreeMap<String, InfoValue>) -> Result<()> {
        self.set_params_maps(&(0..self.num_envs()).collect::<Vec<_>>(), map)
    }

    fn set_params_maps(
        &mut self,
        indices: &[usize],
        map: &BTreeMap<String, InfoValue>,
    ) -> Result<()> {
        use crate::ParamWritePolicy;

        self.idle("set_params")?;
        if self.inner.poisoned {
            return Err(super::super::validation::vector_operation_error(
                VectorOperation::SetParams,
                None,
                Vec::new(),
                MutationDisposition::Poisoned,
                GymnasiumError::EnvLifecycleError(
                    "parameter write requires a healthy vector environment".to_string(),
                ),
            ));
        }
        let mut prepared = Vec::with_capacity(indices.len());
        for &index in indices {
            let worker = self.inner.envs.get(index).ok_or_else(|| {
                super::super::autoreset::refuse(
                    VectorOperation::SetParams,
                    Some(index),
                    GymnasiumError::ValueError(format!(
                        "worker index {index} is out of range for {} workers",
                        self.num_envs()
                    )),
                )
            })?;
            let map = map.clone();
            let candidate = worker::receive(
                &worker.submit(EnvironmentOperation::SetParams, move |env| {
                    let mut candidate = env.params().clone();
                    candidate.apply_map(&map, ParamWritePolicy::DynamicOnly)?;
                    env.validate_params(&candidate)?;
                    Ok(candidate)
                })?,
                None,
            )?
            .map_err(|source| {
                super::super::autoreset::refuse(VectorOperation::SetParams, Some(index), source)
            })?;
            prepared.push(candidate);
        }
        let mut committed = Vec::new();
        for (&index, candidate) in indices.iter().zip(prepared) {
            let result = worker::receive(
                &self.inner.envs[index].submit(EnvironmentOperation::SetParams, move |env| {
                    env.set_params(candidate)
                })?,
                None,
            )?;
            if let Err(source) = result {
                self.inner.poisoned = true;
                return Err(super::super::validation::vector_operation_error(
                    VectorOperation::SetParams,
                    Some(index),
                    committed,
                    MutationDisposition::ProviderUnknown,
                    source,
                ));
            }
            committed.push(index);
        }
        Ok(())
    }
}
