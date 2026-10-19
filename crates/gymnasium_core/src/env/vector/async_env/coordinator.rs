//! Dispatch, resumable collection, and publication through the existing autoreset owner.

use super::worker::receive;
use super::{
    AsyncVectorEnv, Duration, Env, Info, Instant, Pending, Result, VectorAutoResetMode, VectorEnv,
    VectorResetOptions, VectorResetReturn, VectorStepReturn, WorkerState,
};
use crate::{EnvironmentOperation, ResetReturn, StepReturn};

impl<E> AsyncVectorEnv<E>
where
    E: Env<InfoType = Info> + Send + 'static,
    E::TensorLike: Send,
    E::ActionTensorLike: Send,
    E::RewardType: Send,
{
    /// Admit and dispatch one step without waiting for provider results.
    ///
    /// # Errors
    /// Returns a pending/closed error, or the unchanged admission error of the shared vector.
    pub fn step_async(&mut self, actions: E::ActionTensorLike) -> Result<()> {
        self.idle("step_async")?;
        let actions = self.inner.admit_step(&actions)?;
        // Next-step resets need no options or preparation on this public path.
        for (index, action) in actions.into_iter().enumerate() {
            let worker = &mut self.inner.envs[index];
            worker.step = None;
            worker.reset = None;
            if self.inner.states[index] == WorkerState::Done {
                worker.reset_reply = Some(worker.submit(EnvironmentOperation::Reset, |env| {
                    env.reset().map(|r| ResetReturn {
                        observation: r.observation,
                        info: r.info,
                    })
                })?);
            } else {
                worker.step_reply =
                    Some(worker.submit(EnvironmentOperation::Step, move |env| {
                        env.step(action).map(|s| StepReturn {
                            observation: s.observation,
                            reward: s.reward,
                            terminated: s.terminated,
                            truncated: s.truncated,
                            info: s.info,
                        })
                    })?);
            }
        }
        self.pending = Some(Pending::Step {
            actions_dispatched: false,
        });
        Ok(())
    }

    /// Wait for the pending step. Timeout leaves it pending for another wait.
    ///
    /// # Errors
    /// Returns [`crate::GymnasiumError::AsyncTimeout`], pending/closed errors, or the shared
    /// provider/publication error widened to include every dispatched worker.
    pub fn step_wait(&mut self, timeout: Option<Duration>) -> Result<VectorStepReturn<Self>> {
        self.waiting(true)?;
        let deadline = Self::deadline(timeout);
        self.collect(deadline)?;
        let Some(Pending::Step { actions_dispatched }) = &mut self.pending else {
            unreachable!()
        };
        if !*actions_dispatched {
            *actions_dispatched = true;
            if self.inner.auto_reset_mode() == VectorAutoResetMode::SameStep {
                for worker in &mut self.inner.envs {
                    if worker
                        .step
                        .as_ref()
                        .is_some_and(|s| s.as_ref().is_ok_and(|s| s.terminated || s.truncated))
                    {
                        worker.reset_reply =
                            Some(worker.submit(EnvironmentOperation::Reset, |env| {
                                env.reset().map(|r| ResetReturn {
                                    observation: r.observation,
                                    info: r.info,
                                })
                            })?);
                    }
                }
            }
        }
        self.collect(deadline)?;
        self.pending = None;
        let next = self
            .inner
            .states
            .iter()
            .filter(|s| **s == WorkerState::Done)
            .map(|_| ())
            .collect::<Vec<_>>();
        let steps = self
            .inner
            .envs
            .iter_mut()
            .map(|worker| {
                worker.step.take().map_or(
                    super::super::autoreset::step::WorkerStep::NotRun,
                    super::super::autoreset::step::WorkerStep::Ran,
                )
            })
            .collect::<Vec<_>>();
        let result = self.inner.step_workers(
            steps,
            &next,
            |_, indices, _| Ok(vec![(); indices.len()]),
            |_, _, ()| Ok(false),
        );
        // Discard unconsumed replies after an earlier worker fails. Every dispatched provider
        // has finished; no old result may leak into full-reset recovery.
        for worker in &mut self.inner.envs {
            worker.step = None;
            worker.reset = None;
        }
        match result {
            Ok(s) => Ok(VectorStepReturn {
                observations: s.observations,
                rewards: s.rewards,
                terminations: s.terminations,
                truncations: s.truncations,
                infos: s.infos,
                auto_reset_mask: s.auto_reset_mask,
                final_observation_mask: s.final_observation_mask,
                final_observations: s.final_observations,
                final_infos: s.final_infos,
            }),
            Err(error) => Err(self.account(error, (0..self.num_envs()).collect())),
        }
    }

    /// Resolve and admit every reset option, then dispatch selected workers.
    ///
    /// # Errors
    /// Returns pending/closed or unchanged reset-plan/preflight errors before dispatch.
    pub fn reset_async(&mut self, options: VectorResetOptions) -> Result<()> {
        self.idle("reset_async")?;
        let plan = self.inner.admit_reset(options)?;
        for (index, selected) in plan.reset_mask().iter().copied().enumerate() {
            if selected {
                let options = plan.worker_options()[index].clone();
                let worker = &mut self.inner.envs[index];
                worker.reset_reply =
                    Some(worker.submit(EnvironmentOperation::Reset, move |env| {
                        env.reset_with(options).map(|r| ResetReturn {
                            observation: r.observation,
                            info: r.info,
                        })
                    })?);
            }
        }
        self.pending = Some(Pending::Reset(plan));
        Ok(())
    }

    /// Wait for the pending explicit reset. Timeout preserves its plan and replies.
    ///
    /// # Errors
    /// Returns timeout, pending/closed, provider or batched-publication errors.
    pub fn reset_wait(&mut self, timeout: Option<Duration>) -> Result<VectorResetReturn<Self>> {
        self.waiting(false)?;
        self.collect(Self::deadline(timeout))?;
        let Some(Pending::Reset(plan)) = self.pending.take() else {
            unreachable!()
        };
        let ran = plan
            .reset_mask()
            .iter()
            .enumerate()
            .filter_map(|(i, selected)| selected.then_some(i))
            .collect();
        let result =
            self.inner
                .reset_after_preparation(plan, Vec::new(), vec![false; self.num_envs()]);
        for worker in &mut self.inner.envs {
            worker.reset = None;
        }
        match result {
            Ok(r) => Ok(VectorResetReturn {
                observations: r.observations,
                infos: r.infos,
                reset_mask: r.reset_mask,
            }),
            Err(error) => Err(self.account(error, ran)),
        }
    }

    fn collect(&mut self, deadline: Option<Instant>) -> Result<()> {
        for worker in &mut self.inner.envs {
            if let Some(rx) = &worker.step_reply {
                let reply = receive(rx, deadline)?;
                worker.step = Some(reply);
                worker.step_reply = None;
            }
            if let Some(rx) = &worker.reset_reply {
                let reply = receive(rx, deadline)?;
                worker.reset = Some(reply);
                worker.reset_reply = None;
            }
        }
        Ok(())
    }
}
