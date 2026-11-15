//! Host batch environments: many lanes of one classic-control family stepped together in
//! contiguous buffers.
//!
//! [`HostBatchEnv<E>`] holds `N` lanes of the scalar environment `E` (one of [`CartPoleEnv`],
//! [`MountainCarEnv`], [`AcrobotEnv`], [`FlappyEnv`], [`PendulumEnv`],
//! [`MountainCarContinuousEnv`] or [`PointMassEnv`]) and advances every lane with one call. It
//! is the CPU counterpart of the resident tier: the same lane-major observations, rewards and
//! flags, written into buffers the batch owns and reuses, with no tensor construction, wrapper
//! dispatch or info map, and no per-step allocation on a single thread (see [Threads](#threads)).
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
//! # Threads
//!
//! A step runs in three passes: admission of every lane's action, the lanes' dynamics, and
//! publication (outputs, episode counters and autoresets). Admission and publication run on the
//! calling thread in lane order. The dynamics pass is split into contiguous lane ranges, one per
//! worker, when the batch's nominal serial work (its lanes times the family's private
//! `LaneDynamics::LANE_STEP_NS`) earns enough workers from `crate::threading::split_workers` to
//! repay a split (for CartPole, from 8,422 lanes), on up to
//! [`std::thread::available_parallelism`] threads: the calling thread
//! computes the first range while scoped threads compute the others, each writing only its own
//! lanes' scratch slots and drawing only from its own lanes' generators. Each lane therefore
//! makes the same draws in the same order as on one thread, and an error names the lowest
//! failing lane, exactly as the single-threaded pass reports it. Lanes another thread computes
//! beyond a failing lane change nothing either: a family whose step draws never fails (the
//! `LaneDynamics::step_lane` contract), and computed results are only published once every lane
//! succeeded. Smaller batches, and targets without threads, compute every lane on the calling
//! thread. A threaded step spawns its scoped workers per call, which allocates.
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
use std::ops::Range;
use std::{panic, thread};

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, InfoValue, ParamSchema, Scene, VectorAutoResetMode,
};
use rand::rngs::StdRng;

use super::contract;
use super::lanes::{LaneDynamics, LaneStep};

use crate::threading;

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
    /// Threads the dynamics pass of a step uses, the calling thread included; fixed at
    /// construction (see the module's [Threads](self#threads) section).
    dynamics_workers: usize,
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
            rngs: seeds.iter().map(|seed| super::seeded_rng(*seed)).collect(),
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
            dynamics_workers: threading::split_workers(num_envs, E::LANE_STEP_NS),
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

    /// Reset policy applied when a lane terminates or truncates.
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
            self.rngs[lane] = super::seeded_rng(Some(seed));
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
    /// scalar environment rejects (Acrobot, CartPole and the Control Suite Cartpoles refuse
    /// non-finite or beyond-`f32` state values).
    pub fn step(&mut self, actions: &[E::ActionElem]) -> GymnasiumResult<()> {
        self.step_with_workers(actions, self.dynamics_workers)
    }

    /// [`Self::step`] with its dynamics pass split across `workers` threads (one computes every
    /// lane on the calling thread).
    fn step_with_workers(
        &mut self,
        actions: &[E::ActionElem],
        workers: usize,
    ) -> GymnasiumResult<()> {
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

        let pass = DynamicsPass::<E> {
            params: &self.params,
            states: &self.states,
            memory: &self.memory,
            ended: &self.ended,
            actions,
            next_step_resets: self.auto_reset_mode == VectorAutoResetMode::NextStep,
        };
        if workers > 1 {
            pass.run_split(workers, &mut self.rngs, &mut self.scratch)?;
        } else {
            pass.run(0, &mut self.rngs, &mut self.scratch)?;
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

    /// Whether each lane terminated on the last step.
    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        &self.terminations
    }

    /// Whether each lane was truncated on the last step.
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
        contract::validate_write(&self.params[lane], &params)?;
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
        use gymnasium_core::ParamWritePolicy;

        self.check_lane(lane)?;
        let mut params = self.params[lane];
        params.apply_map(map, ParamWritePolicy::DynamicOnly)?;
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
            contract::validate_write(current, &params).map_err(|error| in_lane(lane, error))?;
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

    fn row(lane: usize) -> Range<usize> {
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

/// The read-only inputs of one step's dynamics pass, shared by every worker. Lane `i` reads
/// element `i` of each slice (`ACTION_DIM` elements of `actions`).
struct DynamicsPass<'step, E: LaneDynamics> {
    params: &'step [E::Params],
    states: &'step [E::State],
    memory: &'step [E::Memory],
    ended: &'step [bool],
    actions: &'step [E::ActionElem],
    next_step_resets: bool,
}

impl<E: LaneDynamics> DynamicsPass<'_, E> {
    /// Compute lanes `first_lane..first_lane + scratch.len()` in lane order into `scratch`, lane
    /// `first_lane + k` drawing only from `rngs[k]`. A lane the step resets under
    /// [`VectorAutoResetMode::NextStep`] gets `None`.
    ///
    /// Stops at the range's first failing lane and returns its error, named by lane; the slots
    /// after it keep stale values that publication never reads.
    fn run(
        &self,
        first_lane: usize,
        rngs: &mut [StdRng],
        scratch: &mut [Option<ComputedLane<E>>],
    ) -> GymnasiumResult<()> {
        let lanes = first_lane..first_lane + scratch.len();
        let actions = &self.actions[lanes.start * E::ACTION_DIM..lanes.end * E::ACTION_DIM];
        for (((lane, slot), rng), action) in lanes
            .zip(scratch)
            .zip(rngs)
            .zip(actions.chunks_exact(E::ACTION_DIM))
        {
            *slot = if self.next_step_resets && self.ended[lane] {
                None
            } else {
                let mut memory = self.memory[lane];
                let step = E::step_lane(
                    &self.params[lane],
                    self.states[lane],
                    &mut memory,
                    action,
                    rng,
                )
                .map_err(|error| in_lane(lane, error))?;
                Some((step, memory))
            };
        }
        Ok(())
    }

    /// [`Self::run`] over every lane, split into `workers` contiguous ranges: the calling thread
    /// computes the first range and one scoped thread each of the others. Every range runs, each
    /// stopping at its own first failing lane; the error returned is that of the lowest failing
    /// lane, whichever thread finished first. A worker's panic resumes on the calling thread.
    fn run_split(
        &self,
        workers: usize,
        rngs: &mut [StdRng],
        scratch: &mut [Option<ComputedLane<E>>],
    ) -> GymnasiumResult<()> {
        let chunk = scratch.len().div_ceil(workers).max(1);
        thread::scope(|scope| {
            let mut ranges = rngs.chunks_mut(chunk).zip(scratch.chunks_mut(chunk));
            let Some((first_rngs, first_scratch)) = ranges.next() else {
                return Ok(());
            };
            let handles = ranges
                .enumerate()
                .map(|(index, (rngs, scratch))| {
                    scope.spawn(move || self.run((index + 1) * chunk, rngs, scratch))
                })
                .collect::<Vec<_>>();
            #[cfg(test)]
            tests::SPAWNED_WORKERS.with(|spawned| spawned.set(spawned.get() + handles.len()));
            let mut result = self.run(0, first_rngs, first_scratch);
            // Ranges are joined in lane order, so the first error kept is the lowest lane's.
            for handle in handles {
                let range_result = handle
                    .join()
                    .unwrap_or_else(|payload| panic::resume_unwind(payload));
                result = result.and(range_result);
            }
            result
        })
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

#[cfg(test)]
mod tests {
    //! The threaded dynamics pass against the single-threaded one: identical outputs, draws and
    //! first error at 1, 8, 64 and 1,024 lanes, for families that fail without drawing (CartPole,
    //! Acrobot), draw on step (Flappy, FrozenLake, Blackjack) or take continuous actions
    //! (Pendulum).

    use std::cell::Cell;

    use gymnasium_core::{GymnasiumError, VectorAutoResetMode};

    use super::{HostBatchEnv, LaneDynamics};
    use crate::classic_control::acrobot_params::AcrobotParams;
    use crate::classic_control::cart_pole_params::CartPoleParams;
    use crate::classic_control::flappy_params::FlappyParams;
    use crate::classic_control::pendulum_params::PendulumParams;
    use crate::classic_control::{
        AcrobotEnv, AcrobotState, CartPoleEnv, CartPoleState, FlappyEnv, PendulumEnv,
    };
    use crate::threading;
    use crate::toy_text::{BlackjackEnv, BlackjackParams, FrozenLakeEnv, FrozenLakeParams};

    thread_local! {
        /// Scoped workers the threaded pass spawned from this thread (the calling thread's own
        /// range excluded), so a test can prove the split actually ran.
        pub(super) static SPAWNED_WORKERS: Cell<usize> = const { Cell::new(0) };
    }

    const LANE_COUNTS: [usize; 4] = [1, 8, 64, 1_024];
    /// Worker counts that divide the lanes evenly, unevenly and beyond the lane count.
    const WORKER_COUNTS: [usize; 4] = [2, 3, 8, 24];
    const MODES: [VectorAutoResetMode; 2] =
        [VectorAutoResetMode::NextStep, VectorAutoResetMode::SameStep];

    fn spawned_workers() -> usize {
        SPAWNED_WORKERS.with(Cell::get)
    }

    /// SplitMix64, a dependency-free action stream.
    struct Mix(u64);

    impl Mix {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    fn batch<E: LaneDynamics>(
        params: E::Params,
        lanes: usize,
        limit: u64,
        mode: VectorAutoResetMode,
    ) -> HostBatchEnv<E> {
        let seeds = (0..lanes as u64)
            .map(|lane| Some(lane * 7 + 3))
            .collect::<Vec<_>>();
        let mut batch = HostBatchEnv::new(params, &seeds, Some(limit), mode).unwrap();
        batch.reset().unwrap();
        batch
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Every observable output, every lane's state and episode counters, and every generator's
    /// full internal state.
    fn assert_same<E: LaneDynamics>(serial: &HostBatchEnv<E>, threaded: &HostBatchEnv<E>) {
        assert_eq!(bits(&serial.observations), bits(&threaded.observations));
        assert_eq!(
            bits(&serial.final_observations),
            bits(&threaded.final_observations)
        );
        assert_eq!(bits(&serial.rewards), bits(&threaded.rewards));
        assert_eq!(serial.terminations, threaded.terminations);
        assert_eq!(serial.truncations, threaded.truncations);
        assert_eq!(serial.reset_mask, threaded.reset_mask);
        assert_eq!(serial.states, threaded.states);
        assert_eq!(serial.elapsed, threaded.elapsed);
        assert_eq!(serial.ended, threaded.ended);
        assert_eq!(serial.rngs, threaded.rngs);
    }

    /// Step a single-threaded batch and one threaded batch per worker count through the same
    /// actions, comparing everything after every step. Returns the number of lane resets seen,
    /// so callers can require that autoreset draws were exercised.
    fn assert_threaded_matches_serial<E: LaneDynamics>(
        params: E::Params,
        limit: u64,
        steps: usize,
        action: impl Fn(u64) -> E::ActionElem,
    ) -> usize {
        let mut resets = 0;
        for mode in MODES {
            for lanes in LANE_COUNTS {
                let mut serial = batch::<E>(params, lanes, limit, mode);
                let mut threaded =
                    WORKER_COUNTS.map(|workers| (workers, batch::<E>(params, lanes, limit, mode)));
                let mut mix = Mix(lanes as u64);
                let before = spawned_workers();
                for _ in 0..steps {
                    let actions = (0..lanes * E::ACTION_DIM)
                        .map(|_| action(mix.next()))
                        .collect::<Vec<_>>();
                    serial.step_with_workers(&actions, 1).unwrap();
                    resets += serial.reset_mask.iter().filter(|&&reset| reset).count();
                    for (workers, threaded) in &mut threaded {
                        threaded.step_with_workers(&actions, *workers).unwrap();
                        assert_same(&serial, threaded);
                    }
                }
                // Every batch of two or more lanes ran split: per step, each worker count spawns
                // one thread per range beyond the first.
                let spawned_per_step = WORKER_COUNTS
                    .map(|workers| lanes.div_ceil(lanes.div_ceil(workers)) - 1)
                    .iter()
                    .sum::<usize>();
                assert_eq!(spawned_workers() - before, spawned_per_step * steps);
                if lanes > 1 {
                    assert!(spawned_per_step > 0);
                }
            }
        }
        resets
    }

    #[test]
    fn cart_pole_threads_match_serial() {
        let resets = assert_threaded_matches_serial::<CartPoleEnv>(
            CartPoleParams::default(),
            40,
            90,
            |draw| (draw & 1) as usize,
        );
        assert!(resets > 0);
    }

    #[test]
    fn acrobot_threads_match_serial() {
        let resets = assert_threaded_matches_serial::<AcrobotEnv>(
            AcrobotParams::default(),
            12,
            30,
            |draw| (draw % 3) as usize,
        );
        assert!(resets > 0);
    }

    #[test]
    fn flappy_threads_match_serial_including_step_draws() {
        let resets = assert_threaded_matches_serial::<FlappyEnv>(
            FlappyParams::default(),
            200,
            120,
            |draw| usize::from(draw % 5 == 0),
        );
        assert!(resets > 0);
    }

    #[test]
    fn frozen_lake_threads_match_serial_including_slip_draws() {
        let params = FrozenLakeParams::default();
        assert!(
            params.slippery_rate > 0.0,
            "the default lake slips, drawing per step"
        );
        let resets = assert_threaded_matches_serial::<FrozenLakeEnv>(params, 20, 60, |draw| {
            (draw % 4) as usize
        });
        assert!(resets > 0);
    }

    #[test]
    fn blackjack_threads_match_serial_including_card_draws() {
        let resets = assert_threaded_matches_serial::<BlackjackEnv>(
            BlackjackParams::default(),
            50,
            20,
            |draw| (draw & 1) as usize,
        );
        assert!(resets > 0);
    }

    #[test]
    fn pendulum_threads_match_serial() {
        let resets = assert_threaded_matches_serial::<PendulumEnv>(
            PendulumParams::default(),
            25,
            60,
            |draw| ((draw >> 40) as f32 / (1u64 << 24) as f32).mul_add(6.0, -3.0),
        );
        assert!(resets > 0);
    }

    fn poisoned_batch<E: LaneDynamics>(
        params: E::Params,
        lanes: usize,
        poisoned: &[usize],
        poison: E::State,
    ) -> HostBatchEnv<E> {
        let mut batch = batch::<E>(params, lanes, 100, VectorAutoResetMode::SameStep);
        for &lane in poisoned {
            batch.states[lane] = poison;
        }
        batch
    }

    /// Poisoned lanes fail with a non-finite state. The lane reported must be the lowest one,
    /// whichever worker computed it; the batch must be left exactly as it was; and the next good
    /// step must match the single-threaded pass.
    fn assert_first_error_lane<E: LaneDynamics>(
        params: E::Params,
        poison: E::State,
        action: E::ActionElem,
    ) {
        for lanes in LANE_COUNTS {
            // Failures only in later ranges, then one in the calling thread's first range too.
            let later = vec![
                lanes - 1,
                lanes / 2,
                lanes * 3 / 4,
                (lanes / 2 + 1).min(lanes - 1),
            ];
            let mut with_first_range = later.clone();
            with_first_range.push(lanes / 8);
            for poisoned in [later, with_first_range] {
                let first = *poisoned.iter().min().unwrap();
                let actions = vec![action; lanes * E::ACTION_DIM];
                let control = poisoned_batch::<E>(params, lanes, &poisoned, poison);
                let mut serial = poisoned_batch::<E>(params, lanes, &poisoned, poison);
                let expected = serial.step_with_workers(&actions, 1).unwrap_err();
                assert!(matches!(expected, GymnasiumError::EnvLifecycleError(_)));
                assert!(
                    expected.to_string().contains(&format!("lane {first}: ")),
                    "{expected}"
                );
                assert_same(&serial, &control);
                let healthy = batch::<E>(params, lanes, 100, VectorAutoResetMode::SameStep);
                serial.states.clone_from(&healthy.states);
                serial.step_with_workers(&actions, 1).unwrap();

                for workers in WORKER_COUNTS {
                    let mut threaded = poisoned_batch::<E>(params, lanes, &poisoned, poison);
                    let error = threaded.step_with_workers(&actions, workers).unwrap_err();
                    assert_eq!(error.to_string(), expected.to_string());
                    assert_same(&threaded, &control);
                    threaded.states.clone_from(&healthy.states);
                    threaded.step_with_workers(&actions, workers).unwrap();
                    assert_same(&serial, &threaded);
                }
            }
        }
    }

    #[test]
    fn cart_pole_threads_report_lowest_failing_lane() {
        assert_first_error_lane::<CartPoleEnv>(
            CartPoleParams::default(),
            CartPoleState::new(0.0, f64::MAX, 0.0, 0.0),
            1,
        );
    }

    #[test]
    fn acrobot_threads_report_lowest_failing_lane() {
        assert_first_error_lane::<AcrobotEnv>(
            AcrobotParams::default(),
            AcrobotState::new(0.0, 0.0, f64::MAX, f64::MAX),
            2,
        );
    }

    #[test]
    fn admission_reports_lowest_refused_lane_before_any_dynamics() {
        for lanes in LANE_COUNTS {
            let mut actions = vec![0; lanes];
            actions[lanes - 1] = 7;
            actions[lanes / 2] = 9;
            let first = (lanes / 2).min(lanes - 1);
            let mut threaded =
                batch::<CartPoleEnv>(CartPoleParams::default(), lanes, 100, MODES[0]);
            let control = batch::<CartPoleEnv>(CartPoleParams::default(), lanes, 100, MODES[0]);
            let before = spawned_workers();
            let error = threaded.step_with_workers(&actions, 8).unwrap_err();
            assert!(matches!(error, GymnasiumError::ValueError(_)));
            assert!(
                error.to_string().contains(&format!("lane {first}: ")),
                "{error}"
            );
            assert_eq!(
                spawned_workers(),
                before,
                "admission fails before the dynamics pass"
            );
            assert_same(&threaded, &control);
        }
    }

    #[test]
    fn worker_count_follows_the_family_cost_and_lane_count() {
        let available = threading::available_threads();
        // CartPole's cheap lanes stay on one thread where Acrobot's already split.
        let small = batch::<CartPoleEnv>(CartPoleParams::default(), 1_024, 10, MODES[0]);
        assert_eq!(small.dynamics_workers, 1);
        let acrobot = batch::<AcrobotEnv>(AcrobotParams::default(), 1_024, 10, MODES[0]);
        assert_eq!(
            acrobot.dynamics_workers,
            threading::split_workers(1_024, AcrobotEnv::LANE_STEP_NS)
        );
        assert_eq!(acrobot.dynamics_workers, available.min(5));
        let large = batch::<CartPoleEnv>(CartPoleParams::default(), 1 << 14, 10, MODES[0]);
        assert_eq!(
            large.dynamics_workers,
            threading::split_workers(1 << 14, CartPoleEnv::LANE_STEP_NS)
        );
        assert_eq!(large.dynamics_workers, available.min(5));
    }
}
