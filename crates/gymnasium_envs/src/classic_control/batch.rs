//! Host batch environments: many lanes of one classic-control family stepped together in
//! contiguous buffers.
//!
//! [`HostBatchEnv<E>`] holds `N` lanes of the scalar environment `E` (one of [`CartPoleEnv`],
//! [`MountainCarEnv`], [`AcrobotEnv`], [`FlappyEnv`], [`PendulumEnv`],
//! [`MountainCarContinuousEnv`] or [`PointMassEnv`]) and advances every lane with one call. It
//! is the CPU counterpart of the resident tier: the same lane-major observations, rewards and
//! flags, written into buffers the batch owns and reuses, with no per-step allocation, tensor
//! construction, wrapper dispatch or info map.
//!
//! # Equivalence
//!
//! Each lane advances through the function its scalar environment's `step` calls, draws resets
//! from its own seeded generator exactly as that environment does, and counts steps exactly as
//! the registered `TimeLimit` does. Lane `i` of a batch built with seed `s_i`, parameters `p`,
//! episode limit `m` and an autoreset mode therefore produces, bit for bit, the observations,
//! rewards, terminations and truncations of worker `i` of the catalog's sync vector built with
//! the same seed, parameters, limit and mode (and, under
//! [`VectorAutoResetMode::SameStep`], the same final observations).
//!
//! What a batch does not carry is the scalar path's per-step [`gymnasium_core::Info`]: no
//! `is_success`, reset tags or `env_params` provenance. Use the catalog vector when those
//! matter.
//!
//! # Failure
//!
//! A step admits every lane's action and computes every lane before it changes anything, so an
//! error (an invalid action, a non-finite state) leaves the whole batch as it was. Parameter
//! writes are validated completely before any lane changes.
//!
//! [`CartPoleEnv`]: crate::classic_control::CartPoleEnv
//! [`MountainCarEnv`]: crate::classic_control::MountainCarEnv
//! [`AcrobotEnv`]: crate::classic_control::AcrobotEnv
//! [`FlappyEnv`]: crate::classic_control::FlappyEnv
//! [`PendulumEnv`]: crate::classic_control::PendulumEnv
//! [`MountainCarContinuousEnv`]: crate::classic_control::MountainCarContinuousEnv
//! [`PointMassEnv`]: crate::classic_control::PointMassEnv
//! [`HostBatchEnv<E>`]: crate::classic_control::batch::HostBatchEnv
//! [`VectorAutoResetMode::SameStep`]: gymnasium_core::VectorAutoResetMode::SameStep

use std::collections::BTreeMap;

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, InfoValue, ParamSchema, Scene, VectorAutoResetMode,
};
use rand::rngs::StdRng;

use super::contract::validate_write;
use super::lanes::{LaneDynamics, LaneStep};
use super::seeded_rng;

/// `N` lanes of the classic-control environment `E`, stepped together.
///
/// See the [module documentation](self) for the equivalence and failure contracts.
#[derive(Debug)]
pub struct HostBatchEnv<E: LaneDynamics> {
    params: Vec<E::Params>,
    rngs: Vec<StdRng>,
    /// Lane states, empty until the first [`Self::reset`].
    states: Vec<E::State>,
    memory: Vec<E::Memory>,
    /// Steps since each lane's last reset, as the registered `TimeLimit` counts them.
    elapsed: Vec<u64>,
    /// Lanes whose episode ended on their last step and have not been reset since.
    ended: Vec<bool>,
    max_episode_steps: Option<u64>,
    auto_reset_mode: VectorAutoResetMode,
    observations: Vec<f32>,
    final_observations: Vec<f32>,
    rewards: Vec<f32>,
    terminations: Vec<bool>,
    truncations: Vec<bool>,
    reset_mask: Vec<bool>,
    /// Per-lane results of the step being computed, published only once every lane succeeded.
    scratch: Vec<Option<ComputedLane<E>>>,
}

/// One lane's computed but unpublished step: the dynamics' result and the lane's next memory.
type ComputedLane<E> = (
    LaneStep<<E as LaneDynamics>::State>,
    <E as LaneDynamics>::Memory,
);

impl<E: LaneDynamics> HostBatchEnv<E> {
    /// Build `seeds.len()` lanes sharing `params`.
    ///
    /// Lane `i`'s generator is seeded like a scalar environment constructed with `seeds[i]`
    /// (`None` draws fresh entropy). `max_episode_steps` is the registered `TimeLimit` budget
    /// (`None` never truncates). No lane has a state until [`Self::reset`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `seeds` is empty, if `max_episode_steps` is
    /// `Some(0)`, or if `seeds.len()` times the per-lane observation length or action dimension
    /// overflows `usize`. Also returns the scalar environment's constructor-time parameter errors:
    /// [`GymnasiumError::ValueError`] when a field is outside its schema domain and
    /// [`GymnasiumError::InvalidConfigError`] when a cross-field rule of
    /// [`EnvParams::validate`] fails (Pendulum additionally rejects a non-finite `gravity` with
    /// [`GymnasiumError::InvalidConfigError`]).
    pub fn new(
        params: E::Params,
        seeds: &[Option<u64>],
        max_episode_steps: Option<u64>,
        auto_reset_mode: VectorAutoResetMode,
    ) -> GymnasiumResult<Self> {
        let num_envs = seeds.len();
        if num_envs == 0 {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{} host batch requires at least one lane",
                E::ENV_NAME
            )));
        }
        if max_episode_steps == Some(0) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{} host batch max_episode_steps must be at least 1",
                E::ENV_NAME
            )));
        }
        let observation_elements = num_envs.checked_mul(E::OBSERVATION_LEN).ok_or_else(|| {
            GymnasiumError::InvalidConfigError(format!(
                "{} host batch of {num_envs} lanes overflows its observation buffer",
                E::ENV_NAME
            ))
        })?;
        num_envs.checked_mul(E::ACTION_DIM).ok_or_else(|| {
            GymnasiumError::InvalidConfigError(format!(
                "{} host batch of {num_envs} lanes overflows its action length",
                E::ENV_NAME
            ))
        })?;
        E::validate_construction(&params)?;

        Ok(Self {
            params: vec![params; num_envs],
            rngs: seeds.iter().map(|seed| seeded_rng(*seed)).collect(),
            states: Vec::with_capacity(num_envs),
            memory: vec![E::Memory::default(); num_envs],
            elapsed: vec![0; num_envs],
            ended: vec![false; num_envs],
            max_episode_steps,
            auto_reset_mode,
            observations: vec![0.0; observation_elements],
            final_observations: vec![0.0; observation_elements],
            rewards: vec![0.0; num_envs],
            terminations: vec![false; num_envs],
            truncations: vec![false; num_envs],
            reset_mask: vec![false; num_envs],
            scratch: vec![None; num_envs],
        })
    }

    /// Number of lanes.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.params.len()
    }

    /// One lane's observation shape.
    #[must_use]
    pub fn observation_shape(&self) -> &'static [usize] {
        E::OBSERVATION_SHAPE
    }

    /// One lane's flattened observation length.
    #[must_use]
    pub fn observation_len(&self) -> usize {
        E::OBSERVATION_LEN
    }

    /// Action elements per lane; [`Self::step`] takes `num_envs() * action_dim()` of them.
    #[must_use]
    pub fn action_dim(&self) -> usize {
        E::ACTION_DIM
    }

    #[must_use]
    pub fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    /// The `TimeLimit` budget, or `None` when lanes never truncate.
    #[must_use]
    pub fn max_episode_steps(&self) -> Option<u64> {
        self.max_episode_steps
    }

    /// Whether [`Self::reset`] has given every lane a state.
    #[must_use]
    pub fn is_reset(&self) -> bool {
        !self.states.is_empty()
    }

    /// Reset every lane, drawing from each lane's own generator.
    ///
    /// Afterwards [`Self::observations`] holds the reset observations, rewards and flags are
    /// zero, and [`Self::reset_mask`] is set on every lane.
    ///
    /// # Errors
    ///
    /// Never returns an error: every lane's reset draw is infallible. The `Result` keeps the
    /// signature aligned with the other lifecycle methods.
    pub fn reset(&mut self) -> GymnasiumResult<()> {
        self.states.clear();
        self.states.extend(
            self.params
                .iter()
                .zip(&mut self.rngs)
                .map(|(params, rng)| E::sample_state(params, rng)),
        );
        for lane in 0..self.num_envs() {
            self.publish_reset(lane);
        }
        self.rewards.fill(0.0);
        self.terminations.fill(false);
        self.truncations.fill(false);
        self.reset_mask.fill(true);
        Ok(())
    }

    /// Reset one lane, reseeding its generator first when `seed` is given, as a scalar
    /// environment's seeded reset does. The lane's step outputs become those of a reset; every
    /// other lane is untouched.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if called before [`Self::reset`], or
    /// [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`]. On error neither
    /// the lane nor its generator has changed.
    pub fn reset_lane(&mut self, lane: usize, seed: Option<u64>) -> GymnasiumResult<()> {
        self.require_reset("reset_lane")?;
        self.check_lane(lane)?;
        if let Some(seed) = seed {
            self.rngs[lane] = seeded_rng(Some(seed));
        }
        self.restart_lane(lane);
        Ok(())
    }

    /// Advance every lane by one step. `actions` is lane-major, `action_dim()` elements per lane.
    ///
    /// Under [`VectorAutoResetMode::NextStep`] a lane whose episode ended on its previous step is
    /// reset instead of stepped (its action is still admitted, and ignored), with reward 0 and
    /// both flags false. Under [`VectorAutoResetMode::SameStep`] a lane that ends is reset in the
    /// same call: [`Self::observations`] holds its reset observation and
    /// [`Self::final_observations`] its terminal one. Under [`VectorAutoResetMode::Disabled`]
    /// stepping is refused while any lane's episode has ended; reset it with
    /// [`Self::reset_lane`] first.
    ///
    /// On error nothing has changed.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if called before [`Self::reset`], or under
    /// [`VectorAutoResetMode::Disabled`] while any lane's episode has ended.
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` is not
    /// `num_envs() * action_dim()`, or if a lane's action is refused exactly as its scalar
    /// environment refuses it (a discrete action outside the action space, or a non-finite
    /// continuous element), with the lane named in the message. Returns
    /// [`GymnasiumError::EnvLifecycleError`] naming the lane if its dynamics produce a state the
    /// scalar environment rejects (Acrobot, CartPole and CartPoleSwingUp refuse non-finite or
    /// beyond-`f32` state values).
    pub fn step(&mut self, actions: &[E::ActionElem]) -> GymnasiumResult<()> {
        self.require_reset("step")?;
        let num_envs = self.num_envs();
        let expected = num_envs * E::ACTION_DIM;
        if actions.len() != expected {
            return Err(GymnasiumError::ValueError(format!(
                "{} host batch step takes {expected} action elements ({num_envs} lanes x {}), got {}",
                E::ENV_NAME,
                E::ACTION_DIM,
                actions.len()
            )));
        }
        if self.auto_reset_mode == VectorAutoResetMode::Disabled
            && let Some(lane) = self.ended.iter().position(|&ended| ended)
        {
            return Err(GymnasiumError::EnvLifecycleError(format!(
                "{} host batch lane {lane} step called after its episode ended; reset the lane \
                 first",
                E::ENV_NAME
            )));
        }
        for (lane, action) in actions.chunks_exact(E::ACTION_DIM).enumerate() {
            E::admit_action(&self.params[lane], action).map_err(|error| in_lane(lane, error))?;
        }

        let next_step_resets = self.auto_reset_mode == VectorAutoResetMode::NextStep;
        for (lane, action) in actions.chunks_exact(E::ACTION_DIM).enumerate() {
            self.scratch[lane] = if next_step_resets && self.ended[lane] {
                None
            } else {
                let mut memory = self.memory[lane];
                let step = E::step_lane(
                    &self.params[lane],
                    self.states[lane],
                    &mut memory,
                    action,
                    &mut self.rngs[lane],
                )
                .map_err(|error| in_lane(lane, error))?;
                Some((step, memory))
            };
        }

        for lane in 0..num_envs {
            let Some((step, memory)) = self.scratch[lane].take() else {
                self.restart_lane(lane);
                continue;
            };
            self.states[lane] = step.state;
            self.memory[lane] = memory;
            self.elapsed[lane] = self.elapsed[lane].saturating_add(1);
            let truncated = self
                .max_episode_steps
                .is_some_and(|limit| self.elapsed[lane] >= limit);
            self.write_lane_observation(lane);
            self.rewards[lane] = step.reward;
            self.terminations[lane] = step.terminated;
            self.truncations[lane] = truncated;
            let ended = step.terminated || truncated;
            if ended && self.auto_reset_mode == VectorAutoResetMode::SameStep {
                let row = Self::row(lane);
                self.final_observations[row.clone()].copy_from_slice(&self.observations[row]);
                self.states[lane] = E::sample_state(&self.params[lane], &mut self.rngs[lane]);
                self.publish_reset(lane);
                self.reset_mask[lane] = true;
            } else {
                self.ended[lane] = ended;
                self.reset_mask[lane] = false;
            }
        }
        Ok(())
    }

    /// Every lane's current observation, lane-major (`num_envs() * observation_len()`).
    #[must_use]
    pub fn observations(&self) -> &[f32] {
        &self.observations
    }

    /// One lane's current observation.
    ///
    /// # Panics
    ///
    /// Panics when `lane` is out of range.
    #[must_use]
    pub fn lane_observation(&self, lane: usize) -> &[f32] {
        &self.observations[Self::row(lane)]
    }

    /// Terminal observations of the lanes a [`VectorAutoResetMode::SameStep`] step reset, valid
    /// where [`Self::reset_mask`] is set after a step; other rows hold stale values.
    #[must_use]
    pub fn final_observations(&self) -> &[f32] {
        &self.final_observations
    }

    /// Rewards of the last step (zero for lanes it reset under NextStep, and after a reset).
    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }

    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        &self.terminations
    }

    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        &self.truncations
    }

    /// Lanes whose current observation starts a new episode: every lane after
    /// [`Self::reset`], the lane after [`Self::reset_lane`], and after a step the lanes it reset.
    #[must_use]
    pub fn reset_mask(&self) -> &[bool] {
        &self.reset_mask
    }

    /// Steps lane `lane` has taken since its last reset.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn elapsed_steps(&self, lane: usize) -> GymnasiumResult<u64> {
        self.check_lane(lane)?;
        Ok(self.elapsed[lane])
    }

    /// One lane's simulation state, or `None` before the first reset or out of range.
    #[must_use]
    pub fn lane_state(&self, lane: usize) -> Option<E::State> {
        self.states.get(lane).copied()
    }

    /// The schema every lane's parameters follow.
    #[must_use]
    pub fn params_schema(&self) -> ParamSchema {
        <E::Params as EnvParams>::schema()
    }

    /// One lane's parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_params(&self, lane: usize) -> GymnasiumResult<&E::Params> {
        self.check_lane(lane)?;
        Ok(&self.params[lane])
    }

    /// One lane's parameters as a map keyed by canonical name.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_params_map(&self, lane: usize) -> GymnasiumResult<BTreeMap<String, InfoValue>> {
        Ok(self.lane_params(lane)?.to_map())
    }

    /// Replace one lane's parameters under the scalar environment's rule: the set must pass the
    /// schema and its own validation, and `Static` fields cannot change. The new values take
    /// effect from the lane's next step or reset.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`], if a field
    /// of `params` is outside its schema domain, or if `params` changes a `Static` field; returns
    /// the parameter set's [`EnvParams::validate`] error (a
    /// [`GymnasiumError::InvalidConfigError`] for the classic-control families) if a cross-field
    /// rule fails. On error the lane keeps its parameters.
    pub fn set_lane_params(&mut self, lane: usize, params: E::Params) -> GymnasiumResult<()> {
        self.check_lane(lane)?;
        validate_write(&self.params[lane], &params)?;
        self.params[lane] = params;
        Ok(())
    }

    /// Apply a partial map of `Dynamic` parameters to one lane, leaving its other fields alone.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`], or if
    /// [`EnvParams::apply_map`] refuses `map` (an unknown name, a write to a `Static` field, or a
    /// value outside its field's kind or domain); a merged set that fails a cross-field rule
    /// returns that [`EnvParams::validate`] error. On error the lane keeps its parameters.
    pub fn set_lane_params_map(
        &mut self,
        lane: usize,
        map: &BTreeMap<String, InfoValue>,
    ) -> GymnasiumResult<()> {
        self.check_lane(lane)?;
        let mut params = self.params[lane];
        params.apply_map(map, true)?;
        self.set_lane_params(lane, params)
    }

    /// Give every lane the same parameters, or leave every lane unchanged if any lane refuses.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain
    /// or if `params` changes a `Static` field of any lane (prefixed with the first refusing lane),
    /// and returns the parameter set's [`EnvParams::validate`] error (a
    /// [`GymnasiumError::InvalidConfigError`] for the classic-control families) if a cross-field
    /// rule fails. On error no lane has changed.
    pub fn set_params(&mut self, params: E::Params) -> GymnasiumResult<()> {
        for (lane, current) in self.params.iter().enumerate() {
            validate_write(current, &params).map_err(|error| in_lane(lane, error))?;
        }
        self.params.fill(params);
        Ok(())
    }

    /// The drawable scene of one lane's current state, as its scalar environment renders it.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if called before [`Self::reset`], or
    /// [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_scene(&self, lane: usize) -> GymnasiumResult<Scene> {
        self.require_reset("lane_scene")?;
        self.check_lane(lane)?;
        Ok(E::scene(&self.params[lane], &self.states[lane]))
    }

    /// Frames per second for real-time display of one lane, as its scalar environment's
    /// `render_fps` reports under the lane's parameters.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Self::num_envs`].
    pub fn lane_frame_rate(&self, lane: usize) -> GymnasiumResult<u32> {
        self.check_lane(lane)?;
        Ok(E::frame_rate(&self.params[lane]))
    }

    fn row(lane: usize) -> std::ops::Range<usize> {
        lane * E::OBSERVATION_LEN..(lane + 1) * E::OBSERVATION_LEN
    }

    /// Draw a fresh state for `lane` and publish it with a reset's step outputs: zero reward,
    /// both flags clear, reset mask set.
    fn restart_lane(&mut self, lane: usize) {
        self.states[lane] = E::sample_state(&self.params[lane], &mut self.rngs[lane]);
        self.publish_reset(lane);
        self.rewards[lane] = 0.0;
        self.terminations[lane] = false;
        self.truncations[lane] = false;
        self.reset_mask[lane] = true;
    }

    /// Start a new episode on `lane` from its already drawn state.
    fn publish_reset(&mut self, lane: usize) {
        self.memory[lane] = E::Memory::default();
        self.elapsed[lane] = 0;
        self.ended[lane] = false;
        self.write_lane_observation(lane);
    }

    fn write_lane_observation(&mut self, lane: usize) {
        E::write_observation(
            &self.params[lane],
            &self.states[lane],
            &mut self.observations[Self::row(lane)],
        );
    }

    fn require_reset(&self, operation: &str) -> GymnasiumResult<()> {
        if self.is_reset() {
            Ok(())
        } else {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{} host batch {operation} called before reset",
                E::ENV_NAME
            )))
        }
    }

    fn check_lane(&self, lane: usize) -> GymnasiumResult<()> {
        if lane < self.num_envs() {
            Ok(())
        } else {
            Err(GymnasiumError::ValueError(format!(
                "{} host batch has {} lanes; lane {lane} does not exist",
                E::ENV_NAME,
                self.num_envs()
            )))
        }
    }
}

/// Name the lane in a lane's refusal, keeping the error's kind.
fn in_lane(lane: usize, error: GymnasiumError) -> GymnasiumError {
    match error {
        GymnasiumError::ValueError(message) => {
            GymnasiumError::ValueError(format!("lane {lane}: {message}"))
        }
        GymnasiumError::EnvLifecycleError(message) => {
            GymnasiumError::EnvLifecycleError(format!("lane {lane}: {message}"))
        }
        other => other,
    }
}
