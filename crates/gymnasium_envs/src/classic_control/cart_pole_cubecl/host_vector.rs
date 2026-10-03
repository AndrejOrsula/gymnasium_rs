//! The host-state [`CartPoleCubeVectorEnv`]: Rust-owned lane state, host-side termination,
//! reward and autoreset, and one [`CartPolePhysics`] provider call per step.

use gymnasium_core::{
    BatchSpace, EnvironmentOperation, GymnasiumError, GymnasiumResult, Info, MutationDisposition,
    RenderOutput, VectorAutoResetMode, VectorEnv, VectorInfo, VectorOperation, VectorResetOptions,
    VectorResetReturn, VectorStepReturn, batch_tensors,
    space::{BoxSpace, DiscreteSpace, Space},
    split_batched_tensor,
};
use rand::{RngExt, rngs::StdRng};

use super::super::cart_pole::{CartPoleConfig, CartPoleState, validate_cart_pole_config};
use super::super::resident::{catch_provider_panic, validate_launch_elements};
use super::super::{DiscreteAction, Observation, observation, seeded_rng};
#[cfg(feature = "cubecl-cpu")]
use super::physics::CpuPhysics;
#[cfg(feature = "cubecl-wgpu")]
use super::physics::WgpuPhysics;
use super::physics::{CartPolePhysics, validate_physics_output};

fn host_step_error(source: GymnasiumError) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Step,
        // The provider may have launched, mutated its own state, or queued device work
        // before returning an error/panic. This opaque legacy physics door provides no
        // rollback proof, so only the host env's own state is known to be unchanged.
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(source),
    }
}

fn host_step_postcondition_error(source: GymnasiumError) -> GymnasiumError {
    // A successful return does not prove that an opaque custom provider is pure. It may have
    // advanced interior/device state before returning malformed output, so the host owner must
    // conservatively classify this postcondition failure as ProviderUnknown and gate retries.
    GymnasiumError::DependencyError(format!(
        "CartPole physics provider output postcondition failed: {source}"
    ))
}

/// Batched CartPole whose per-step physics runs as a `cubecl-cpu` MLIR kernel.
///
/// State is held host-side (one `CartPoleState` per worker); each `step` packs
/// the live workers into device arrays, launches one kernel over all lanes, and
/// reads the next f64 state back. The launch tiles the lanes across a `CubeCount` grid within
/// the constructor's checked extent and index limits. A physics provider
/// error, panic, or malformed output is returned as `ProviderUnknown`; a recoverable failure or
/// panic while assembling results after a successful provider call is returned as `Poisoned`.
/// Both dispositions gate later `step`/`reset` calls; reconstruct the env after either outcome.
pub struct CartPoleCubeVectorEnv<P: CartPolePhysics> {
    physics: P,
    cfg: CartPoleConfig,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    batched_action_space: BatchSpace<DiscreteSpace>,
    batched_observation_space: BatchSpace<BoxSpace<f32>>,
    auto_reset_mode: VectorAutoResetMode,
    rng: StdRng,
    states: Vec<Option<CartPoleState>>,
    done: Vec<bool>,
    steps_beyond_terminated: Vec<Option<u64>>,
    /// Reusable host-side input columns for the CubeCL physics call. Every lane is overwritten
    /// before each provider invocation, so an invalid preflight can leave only scratch contents
    /// changed while the environment state remains untouched.
    in_x: Vec<f64>,
    in_x_dot: Vec<f64>,
    in_theta: Vec<f64>,
    in_theta_dot: Vec<f64>,
    in_action: Vec<u32>,
    /// Health of the opaque host physics provider. A provider error or panic makes the provider
    /// state unknowable, so later stateful operations stay gated until this env is reconstructed.
    disposition: MutationDisposition,
    #[cfg(test)]
    fail_post_commit_after_worker: Option<usize>,
    #[cfg(test)]
    panic_post_commit_after_worker: Option<usize>,
    closed: bool,
}

/// Experimental f64 physics on the cubecl-cpu MLIR runtime.
///
/// This alias is not release-supported. Use it only on an explicitly equipped
/// CubeCL/MLIR runner whose strict parity tests pass.
#[cfg(feature = "cubecl-cpu")]
pub type CubeCartPoleVectorEnv = CartPoleCubeVectorEnv<CpuPhysics>;

/// Host-state CartPole vector env whose per-step physics runs on the WGPU runtime.
///
/// State remains in Rust-owned host vectors; each step packs/uploads the live lanes, launches the
/// f32 kernel, reads the resulting columns back, and rebuilds host observations. Use
/// [`super::WgpuResidentCartPole`] for the separate device-state API.
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuHostCartPoleVectorEnv = CartPoleCubeVectorEnv<WgpuPhysics>;

/// Deprecated compatibility alias for [`WgpuHostCartPoleVectorEnv`]. This alias is host-state,
/// not a device-resident environment.
#[cfg(feature = "cubecl-wgpu")]
#[deprecated(note = "use WgpuHostCartPoleVectorEnv; this alias is host-state, not device-resident")]
pub type WgpuCartPoleVectorEnv = WgpuHostCartPoleVectorEnv;

impl<P: CartPolePhysics> CartPoleCubeVectorEnv<P> {
    pub fn new(
        cfg: CartPoleConfig,
        num_envs: usize,
        auto_reset_mode: VectorAutoResetMode,
    ) -> GymnasiumResult<Self> {
        if num_envs == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "CubeCartPoleVectorEnv requires num_envs >= 1".to_string(),
            ));
        }
        // The one launch-size-narrowing owner: rejecting oversized lane counts here, before any
        // state exists, keeps every later `CartPolePhysics::step` u32 narrowing an invariant
        // instead of an inline unchecked conversion.
        validate_launch_elements(num_envs, 1, "CartPole cube physics lanes")?;
        validate_cart_pole_config(&cfg)?;

        let high = [
            cfg.params.x_threshold * 2.0,
            f64::INFINITY,
            cfg.params.theta_threshold_radians * 2.0,
            f64::INFINITY,
        ];
        let observation_space = BoxSpace::new_independent_bounds(
            vec![4],
            high.into_iter()
                .map(|value| (-(value as f32), value as f32))
                .collect(),
        )?;
        let action_space = DiscreteSpace::new(2)?;

        Ok(Self {
            physics: P::new(),
            rng: seeded_rng(cfg.seed),
            batched_action_space: BatchSpace::new::<usize, DiscreteAction>(
                action_space.clone(),
                num_envs,
            )?,
            batched_observation_space: BatchSpace::new::<f32, Observation>(
                observation_space.clone(),
                num_envs,
            )?,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![None; num_envs],
            done: vec![false; num_envs],
            steps_beyond_terminated: vec![None; num_envs],
            in_x: vec![0.0; num_envs],
            in_x_dot: vec![0.0; num_envs],
            in_theta: vec![0.0; num_envs],
            in_theta_dot: vec![0.0; num_envs],
            in_action: vec![0; num_envs],
            disposition: MutationDisposition::Unchanged,
            #[cfg(test)]
            fail_post_commit_after_worker: None,
            #[cfg(test)]
            panic_post_commit_after_worker: None,
            cfg,
            closed: false,
        })
    }

    fn ensure_open(&self, operation: &str) -> GymnasiumResult<()> {
        if self.closed {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }

    fn ensure_healthy(&self, operation: EnvironmentOperation) -> GymnasiumResult<()> {
        if matches!(self.disposition, MutationDisposition::Unchanged) {
            Ok(())
        } else {
            Err(GymnasiumError::EnvironmentOperationError {
                operation,
                disposition: self.disposition,
                source: Box::new(GymnasiumError::EnvLifecycleError(format!(
                    "CartPole host physics is unavailable after {}; reconstruct the environment",
                    self.disposition
                ))),
            })
        }
    }

    fn host_provider_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        self.disposition = MutationDisposition::ProviderUnknown;
        host_step_error(source)
    }

    fn host_post_commit_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        self.disposition = MutationDisposition::Poisoned;
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::Poisoned,
            source: Box::new(source),
        }
    }

    /// Last known mutation disposition for this host-state vector environment.
    ///
    /// Successful validation leaves this `Unchanged`. A provider error, panic, or malformed
    /// output returns `ProviderUnknown`; post-provider assembly failure returns `Poisoned`. Both
    /// gate later `step`/`reset` calls; call [`Self::close`] for cleanup (which publishes `Closed`),
    /// then reconstruct the environment.
    #[must_use]
    pub const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    fn sample_initial_state(&mut self) -> CartPoleState {
        let low = self.cfg.params.reset_low;
        let high = self.cfg.params.reset_high;
        CartPoleState::new(
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
            self.rng.random_range(low..high),
        )
    }

    fn reset_state(&mut self) -> CartPoleState {
        self.cfg
            .initial_state
            .unwrap_or_else(|| self.sample_initial_state())
    }

    /// The termination predicate reads this environment's parameters, not the schema defaults:
    /// a caller that narrows the pole angle must get an environment that terminates there.
    fn terminated(&self, state: CartPoleState) -> bool {
        let params = &self.cfg.params;
        state.x < -params.x_threshold
            || state.x > params.x_threshold
            || state.theta < -params.theta_threshold_radians
            || state.theta > params.theta_threshold_radians
    }

    fn obs_of(state: CartPoleState) -> GymnasiumResult<Observation> {
        observation([state.x, state.x_dot, state.theta, state.theta_dot])
    }

    fn reward_for(&mut self, worker: usize, terminated: bool) -> f32 {
        let sutton_barto = self.cfg.params.sutton_barto_reward;
        if terminated {
            // The `Some` arm mirrors the scalar env's "reward 0 after the terminal
            // step" rule. Under the vector autoreset contract it is never taken (a
            // done worker is reset or errored before being re-stepped), so a
            // terminating step always sees `None`; kept for scalar fidelity.
            if let Some(steps) = &mut self.steps_beyond_terminated[worker] {
                *steps += 1;
                if sutton_barto { -1.0 } else { 0.0 }
            } else {
                self.steps_beyond_terminated[worker] = Some(0);
                if sutton_barto { -1.0 } else { 1.0 }
            }
        } else if sutton_barto {
            0.0
        } else {
            1.0
        }
    }

    #[cfg(test)]
    fn post_commit_test_hook(&self, worker_index: usize) -> GymnasiumResult<()> {
        if self.panic_post_commit_after_worker == Some(worker_index) {
            panic!("injected CartPole host post-commit panic after worker {worker_index}");
        }
        if self.fail_post_commit_after_worker == Some(worker_index) {
            return Err(GymnasiumError::DependencyError(format!(
                "injected CartPole host post-commit failure after worker {worker_index}"
            )));
        }
        Ok(())
    }
}

impl<P: CartPolePhysics> VectorEnv for CartPoleCubeVectorEnv<P> {
    type DType = f32;
    type TensorLike = Observation;
    type BatchedTensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = DiscreteAction;
    type BatchedActionTensorLike = DiscreteAction;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        self.states.len()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.batched_action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("reset")?;
        self.ensure_healthy(EnvironmentOperation::Reset)?;
        let reset_plan = options.resolve(self.num_envs())?;
        reset_plan.require_empty_worker_options()?;
        let (reset_mask, _) = reset_plan.into_parts();
        // Check every kept lane before drawing any reset, so a refused mask leaves the lanes and
        // the random stream untouched, as `SyncVectorEnv` does.
        if let Some(worker_index) = reset_mask
            .iter()
            .zip(&self.states)
            .position(|(&should_reset, state)| !should_reset && state.is_none())
        {
            return Err(GymnasiumError::VectorOperationError {
                operation: VectorOperation::Reset,
                failed_worker: Some(worker_index),
                committed_workers: Vec::new(),
                disposition: MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::EnvLifecycleError(format!(
                    "worker {worker_index} has no cached observation; reset it first"
                ))),
            });
        }
        let mut infos = Vec::with_capacity(self.num_envs());
        let mut observations = Vec::with_capacity(self.num_envs());

        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if should_reset {
                let state = self.reset_state();
                self.states[worker_index] = Some(state);
                self.done[worker_index] = false;
                self.steps_beyond_terminated[worker_index] = None;
                infos.push(Some(Info::new()));
                observations.push(Self::obs_of(state)?);
            } else {
                let state = self.states[worker_index].ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(format!(
                        "worker {worker_index} has no cached observation"
                    ))
                })?;
                infos.push(None);
                observations.push(Self::obs_of(state)?);
            }
        }

        Ok(VectorResetReturn {
            observations: batch_tensors::<f32, Observation>(observations.iter())?,
            infos: VectorInfo::from_optional_infos(self.num_envs(), infos)?,
            reset_mask,
        })
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("step")?;
        self.ensure_healthy(EnvironmentOperation::Step)?;
        let num_envs = self.num_envs();
        let actions = split_batched_tensor::<usize, DiscreteAction>(
            &actions,
            num_envs,
            self.action_space.shape(),
        )?;

        // Pack live state + action for every lane (done lanes carry their terminal
        // state; their physics output is ignored in favour of a reset).
        for (worker_index, action) in actions.iter().enumerate() {
            if let Some(issue) = self.action_space.check(action).issue() {
                return Err(GymnasiumError::SpaceError(issue.to_string()));
            }
            let value = action.as_slice_memory_order().ok_or_else(|| {
                GymnasiumError::ValueError("CartPole action must be contiguous".to_string())
            })?[0];
            self.in_action[worker_index] = value as u32;

            // Pre-pass validation (atomicity): reject misuse BEFORE the kernel
            // launch or any state mutation, mirroring SyncVectorEnv's pre-pass so
            // a mid-batch error never leaves the env half-stepped.
            if self.done[worker_index] {
                if matches!(self.auto_reset_mode, VectorAutoResetMode::Disabled) {
                    return Err(GymnasiumError::EnvLifecycleError(format!(
                        "worker {worker_index} needs reset"
                    )));
                }
            } else if self.states[worker_index].is_none() {
                return Err(GymnasiumError::EnvLifecycleError(format!(
                    "worker {worker_index} needs reset"
                )));
            }

            self.in_x[worker_index] = 0.0;
            self.in_x_dot[worker_index] = 0.0;
            self.in_theta[worker_index] = 0.0;
            self.in_theta_dot[worker_index] = 0.0;
            if let Some(state) = self.states[worker_index] {
                self.in_x[worker_index] = state.x;
                self.in_x_dot[worker_index] = state.x_dot;
                self.in_theta[worker_index] = state.theta;
                self.in_theta_dot[worker_index] = state.theta_dot;
            }
        }

        let output = catch_provider_panic("CartPole host physics step", || {
            self.physics.try_step_with_params(
                &self.cfg.params,
                &self.in_x,
                &self.in_x_dot,
                &self.in_theta,
                &self.in_theta_dot,
                &self.in_action,
            )
        });
        let output = match output {
            Ok(output) => output,
            Err(source) => return Err(self.host_provider_failure(source)),
        };
        let (next_x, next_x_dot, next_theta, next_theta_dot) =
            match validate_physics_output(output, num_envs) {
                Ok(output) => output,
                Err(source) => {
                    return Err(self.host_provider_failure(host_step_postcondition_error(source)));
                }
            };

        let post_provider_result = catch_provider_panic(
            "CartPole host post-provider orchestration",
            || {
                let mut observations = Vec::with_capacity(num_envs);
                let mut infos = Vec::with_capacity(num_envs);
                let mut final_infos = Vec::with_capacity(num_envs);
                let mut rewards = Vec::with_capacity(num_envs);
                let mut terminations = Vec::with_capacity(num_envs);
                let mut truncations = Vec::with_capacity(num_envs);
                let mut auto_reset_mask = vec![false; num_envs];
                let mut final_observation_mask = vec![false; num_envs];
                // A final-observation staging row is needed only when SameStep replaces the primary
                // observation with a reset row. NextStep and Disabled already publish the terminal row
                // as `observations`, so their final batch can borrow that row directly.
                let mut final_observation_values = None;

                for worker_index in 0..num_envs {
                    if self.done[worker_index] {
                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep => {
                                let state = self.reset_state();
                                self.states[worker_index] = Some(state);
                                self.done[worker_index] = false;
                                self.steps_beyond_terminated[worker_index] = None;
                                let obs = Self::obs_of(state)?;
                                observations.push(obs);
                                infos.push(Some(Info::new()));
                                final_infos.push(None);
                                rewards.push(0.0);
                                terminations.push(false);
                                truncations.push(false);
                                auto_reset_mask[worker_index] = true;
                                #[cfg(test)]
                                self.post_commit_test_hook(worker_index)?;
                                continue;
                            }
                            // Disabled-done is rejected in the pre-pass; SameStep never
                            // parks a worker as `done` (it resets inline at termination).
                            VectorAutoResetMode::SameStep | VectorAutoResetMode::Disabled => {
                                return Err(GymnasiumError::EnvLifecycleError(
                            "done worker reached an impossible post-provider state; reconstruct the environment"
                                .to_string(),
                        ));
                            }
                        }
                    }

                    // `states[worker_index]` is guaranteed `Some` by the pre-pass.
                    let next = CartPoleState::new(
                        next_x[worker_index],
                        next_x_dot[worker_index],
                        next_theta[worker_index],
                        next_theta_dot[worker_index],
                    );
                    let terminated = self.terminated(next);
                    let reward = self.reward_for(worker_index, terminated);
                    let next_obs = Self::obs_of(next)?;
                    self.states[worker_index] = Some(next);

                    rewards.push(reward);
                    terminations.push(terminated);
                    truncations.push(false);

                    if terminated {
                        final_observation_mask[worker_index] = true;
                        final_infos.push(Some(Info::new()));
                        match self.auto_reset_mode {
                            VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                                observations.push(next_obs);
                                infos.push(Some(Info::new()));
                                self.done[worker_index] = true;
                            }
                            VectorAutoResetMode::SameStep => {
                                let final_observations = final_observation_values
                                    .get_or_insert_with(|| {
                                        (0..num_envs).map(|_| None).collect::<Vec<_>>()
                                    });
                                final_observations[worker_index] = Some(next_obs);
                                let state = self.reset_state();
                                self.states[worker_index] = Some(state);
                                self.done[worker_index] = false;
                                self.steps_beyond_terminated[worker_index] = None;
                                observations.push(Self::obs_of(state)?);
                                infos.push(Some(Info::new()));
                                auto_reset_mask[worker_index] = true;
                            }
                        }
                    } else {
                        observations.push(next_obs);
                        infos.push(Some(Info::new()));
                        final_infos.push(None);
                    }
                    #[cfg(test)]
                    self.post_commit_test_hook(worker_index)?;
                }

                let has_final = final_observation_mask.iter().any(|value| *value);
                let final_observations = if has_final {
                    let final_observation_values = final_observation_values.as_ref();
                    Some(batch_tensors::<f32, Observation>((0..num_envs).map(
                        |worker_index| {
                            final_observation_values
                                .and_then(|values| values[worker_index].as_ref())
                                .unwrap_or(&observations[worker_index])
                        },
                    ))?)
                } else {
                    None
                };

                Ok(VectorStepReturn {
                    observations: batch_tensors::<f32, Observation>(observations.iter())?,
                    rewards,
                    terminations,
                    truncations,
                    infos: VectorInfo::from_optional_infos(num_envs, infos)?,
                    auto_reset_mask,
                    final_observation_mask,
                    final_observations,
                    final_infos: VectorInfo::from_optional_infos(num_envs, final_infos)?,
                })
            },
        );
        match post_provider_result {
            Ok(step) => Ok(step),
            Err(source) => Err(self.host_post_commit_failure(source)),
        }
    }

    /// One [`RenderOutput`] per lane, in lane order, as the `VectorEnv` render contract asks.
    ///
    /// Every lane is dispatched through the same private `render_frame` owner the scalar
    /// environments use, so the requested render mode means the same thing here: `None` renders
    /// nothing, `Text`/`ansi` renders the glyph strip, `Scene` renders the vector scene, and
    /// `Image` is refused. The text and scene both come from the shared visual owner and are
    /// drawn with THIS environment's parameters, so a retargeted environment is drawn as the
    /// world it simulates.
    ///
    /// A lane that has not been reset yet has no state to draw, so it yields
    /// [`RenderOutput::None`] whatever the mode: an empty tile is honest, an upright pole at the
    /// origin is not.
    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        self.ensure_open("render")?;
        self.ensure_healthy(EnvironmentOperation::Render)?;
        self.states
            .iter()
            .map(|state| match state {
                Some(state) => super::super::render_frame(
                    &self.cfg.render_mode,
                    "CartPole",
                    || super::super::visual::cart_pole_strip(*state, &self.cfg.params),
                    || {
                        Ok(super::super::visual::cart_pole_scene(
                            *state,
                            &self.cfg.params,
                        ))
                    },
                ),
                None => Ok(RenderOutput::None),
            })
            .collect()
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.closed = true;
        self.disposition = MutationDisposition::Closed;
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod physics_output_tests;
