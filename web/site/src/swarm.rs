//! The batch of lanes the page steps, its catalog, and its action policies.

use std::collections::{BTreeMap, VecDeque};

use gymnasium::envs::{
    AnyNativeBatchEnv, NativeBoxBounds, NativeEnvCatalog, NativeEnvDescriptor, NativeSpaceSchema,
    NativeVectorEnvConfig,
};
use gymnasium::{
    GymnasiumError, GymnasiumResult, InfoValue, ParamSchema, Scene, VectorAutoResetMode,
};

use crate::controller;
use crate::host_adapter::HostVector;
use crate::lane::Lane;
use crate::params::{axis_value, param_value, write_lanes_all_or_nothing};
use crate::rng::SplitMix64;

/// Largest per-environment lane ceiling (a 128 x 128 map); Rapier rows cap at 1,024 lanes.
pub const MAX_LANES: usize = 16_384;
const RAPIER_MAX_LANES: usize = 1_024;
/// Completed-episode returns retained for the page's statistics.
const RECENT_RETURNS: usize = 128;

/// Short catalog names the page uses, with their canonical IDs.
pub const ENVIRONMENTS: &[(&str, &str)] = &[
    ("cartpole", "rs/classic_control/cart_pole"),
    ("mountaincar", "rs/classic_control/mountain_car"),
    ("acrobot", "rs/classic_control/acrobot"),
    ("pendulum", "rs/classic_control/pendulum"),
    ("flappy", "rs/classic_control/flappy"),
    ("pointmass", "rs/classic_control/point_mass"),
    (
        "mountaincarcontinuous",
        "rs/classic_control/mountain_car_continuous",
    ),
    ("frozenlake", "rs/toy_text/frozen_lake"),
    ("cliffwalking", "rs/toy_text/cliff_walking"),
    ("taxi", "rs/toy_text/taxi"),
    ("blackjack", "rs/toy_text/blackjack"),
    ("gridworld", "rs/toy_text/grid_world"),
    ("cartpoleswingup", "rs/classic_control/cart_pole_swing_up"),
    ("lander", "rs/physics/lander"),
    ("landercontinuous", "rs/physics/lander_continuous"),
    ("reacher", "rs/physics/reacher"),
    ("pusher", "rs/physics/pusher"),
];

/// How a swarm chooses its actions.
#[derive(Clone, Debug, PartialEq)]
pub enum Policy {
    /// Uniform samples from the action space.
    Random,
    /// The hand-written heuristic in [`controller`] for this environment.
    Controller,
    /// A shipped, environment-specific policy.
    Pretrained,
    /// A visitor-editable environment-specific neural policy.
    Editable,
    /// One externally supplied action, applied to every lane.
    Manual(Vec<f32>),
}

#[derive(Clone, Debug, PartialEq)]
enum ActionDomain {
    Discrete { start: usize, n: usize },
    Box { low: Vec<f32>, high: Vec<f32> },
}

impl ActionDomain {
    /// Map a pretrained policy's normalized output to the environment's action space.
    fn map_pretrained(&self, action: &mut [f32]) -> GymnasiumResult<()> {
        match self {
            Self::Discrete { start, n } => {
                if action.len() != 1
                    || !(action[0].is_finite()
                        && action[0].fract() == 0.0
                        && action[0] >= 0.0
                        && action[0] < *n as f32)
                {
                    return Err(GymnasiumError::ValueError(
                        "RL policy discrete action is outside its action space".to_owned(),
                    ));
                }
                action[0] += *start as f32;
            }
            Self::Box { low, high } => {
                if action.len() != low.len()
                    || low.len() != high.len()
                    || action
                        .iter()
                        .any(|value| !(value.is_finite() && (-1.0..=1.0).contains(value)))
                {
                    return Err(GymnasiumError::ValueError(
                        "RL policy continuous action is outside its action space".to_owned(),
                    ));
                }
                for ((value, low), high) in action.iter_mut().zip(low).zip(high) {
                    *value = *low + f32::midpoint(*value, 1.0) * (*high - *low);
                }
            }
        }
        Ok(())
    }
}

/// Validate and normalize every resident action into a retained buffer before device admission.
#[cfg(any(target_arch = "wasm32", test))]
fn fill_resident_actions(
    domain: &ActionDomain,
    actions: &[f32],
    validated: &mut Vec<f32>,
) -> GymnasiumResult<()> {
    validated.clear();
    match domain {
        ActionDomain::Discrete { n, .. } => {
            for &value in actions {
                if value.is_finite() && value >= 0.0 && value.round() < *n as f32 {
                    validated.push(value.round());
                } else {
                    validated.clear();
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be an integer in 0..{n}, got {value}"
                    )));
                }
            }
        }
        ActionDomain::Box { low, high } => {
            for ((value, low), high) in actions
                .chunks_exact(low.len())
                .flat_map(|row| row.iter().zip(low).zip(high))
            {
                if value.is_finite() {
                    validated.push(value.clamp(*low, *high));
                } else {
                    validated.clear();
                    return Err(GymnasiumError::ValueError(format!(
                        "box action must be finite, got {value}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// One lane's most recent step. It outlives the automatic reset that follows a terminated or
/// truncated step, so the page can show how the episode ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transition {
    pub action: Vec<f32>,
    pub reward: f32,
    pub terminated: bool,
    /// The registered episode limit was reached on this step.
    pub truncated: bool,
    /// The native task success flag, when the environment reports one.
    pub success: Option<bool>,
    /// The step's 1-based index within its episode.
    pub episode_step: u64,
}

/// One axis of [`Swarm::sweep`]: a Dynamic `F64` parameter and the range its cells cover.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SweepAxis<'a> {
    pub name: &'a str,
    pub low: f64,
    pub high: f64,
}

/// What steps a swarm's lanes.
enum Simulator {
    /// The host batch: the native environments, stepped on the CPU in this WASM module.
    Host(Box<AnyNativeBatchEnv>),
    /// Catalog scalar fallback for the four Rapier rows without batch factories.
    Scalar(HostVector),
    /// The resident (CubeCL) twins on a WebGPU adapter, with a host copy of what the page reads.
    #[cfg(target_arch = "wasm32")]
    Resident(Box<Resident>),
}

impl Simulator {
    fn observation(&self, lane: usize) -> Option<&[f32]> {
        match self {
            Self::Host(batch) => batch.lane_observation(lane),
            Self::Scalar(vector) => vector.observation(lane),
            #[cfg(target_arch = "wasm32")]
            Self::Resident(resident) => resident
                .observations
                .get(lane * resident.width..(lane + 1) * resident.width),
        }
    }
}

/// A resident batch and the host copy the page reads between steps. Browser builds only.
#[cfg(target_arch = "wasm32")]
struct Resident {
    /// Owns the batch while ready, marks asynchronous work while it is taken, and remembers
    /// ambiguous device failures until this swarm is rebuilt.
    batch: ResidentBatchState,
    connection: std::rc::Rc<crate::device::Connection>,
    adapter: crate::device::Adapter,
    /// Values in one lane's state row.
    width: usize,
    /// Every lane's state row as last read, lane-major.
    observations: Vec<f32>,
    /// Each lane's parameter values in schema order; the device holds the same values as f32.
    params: Vec<Vec<f64>>,
    /// A device reset moved the state since `observations` was read; read it before choosing.
    stale: bool,
    /// Lanes whose episode ended on the last step. The resident environments reset them on the
    /// next step and ignore their action there.
    ended: Vec<bool>,
    render_fps: Option<u32>,
}

#[cfg(target_arch = "wasm32")]
enum ResidentBatchState {
    Ready(Box<crate::device::ResidentBatch>),
    Busy,
    Failed(String),
}

/// Lifetime counters and the bounded recent-return window.
#[derive(Default)]
struct Tally {
    total_steps: u64,
    episodes: u64,
    recent_returns: VecDeque<f32>,
}

/// One step's signals, lane by lane.
struct Signals<'a> {
    rewards: &'a [f32],
    terminated: &'a [bool],
    truncated: &'a [bool],
    success: &'a [Option<bool>],
    /// Lanes the step reset instead of stepping (resident `NextStep` autoreset); `None` when the
    /// simulator resets in the step that ends an episode.
    reset: Option<&'a [bool]>,
}

/// A batch of independent environments of one catalog row.
pub struct Swarm {
    short_name: &'static str,
    env_id: String,
    domain: ActionDomain,
    schema: ParamSchema,
    /// Every lane's environment, stepped together; lane `i` of the simulator is `lanes[i]`.
    sim: Simulator,
    lanes: Vec<Lane>,
    seed: u64,
    tally: Tally,
    /// The action [`Swarm::choose`] picked last, refilled in place by every policy.
    action: Vec<f32>,
    /// Every lane's action for the step in progress, lane-major.
    actions: Vec<f32>,
    /// `actions` as indices, for a discrete row.
    indices: Vec<usize>,
    /// Validated resident actions kept alive across asynchronous device steps.
    #[cfg(target_arch = "wasm32")]
    resident_actions: Vec<f32>,
    /// The controllers' working storage, shared by the lanes.
    scratch: controller::Scratch,
    /// The swarm's validated heuristic settings.
    heuristic: controller::Config,
    /// The swarm's editable neural policy and shared inference storage.
    editable: crate::editable::EditablePolicy,
    editable_scratch: Vec<f32>,
    /// The pretrained policy's working storage, shared by the lanes.
    pretrained_scratch: Vec<f32>,
}

impl std::fmt::Debug for Swarm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Swarm")
            .field("env_id", &self.env_id)
            .field("lanes", &self.lanes.len())
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

impl Swarm {
    /// Build `lanes` environments of `env` on the host simulator, seeding lane `i` and its random
    /// actions with `seed + i`, and reset them all. `env` is a short name or canonical ID from
    /// [`ENVIRONMENTS`]; registry aliases are not resolved.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `env` is not in [`ENVIRONMENTS`], if `lanes` is
    /// zero or above [`max_lanes`] for it, or if the row's action space is neither discrete nor a
    /// bounded box. Propagates errors from the native catalog while building its descriptor, its
    /// batch (or, for a Rapier row, its scalar lanes) and resetting the lanes, and from building
    /// the row's heuristic ([`controller::Config::new`]) and editable policy.
    pub fn new(env: &str, lanes: usize, seed: u64) -> GymnasiumResult<Self> {
        let (short_name, id) = admit(env, lanes)?;
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(id)?;
        // Lane `i` and its random actions are seeded `seed + i`. The batch resets a lane in the
        // step that ends its episode, at termination or at the registered episode limit.
        let seeds: Vec<Option<u64>> = (0..lanes)
            .map(|lane| Some(seed.wrapping_add(lane as u64)))
            .collect();
        let sim = if uses_scalar_vector(id) {
            Simulator::Scalar(HostVector::new(&descriptor, seeds)?)
        } else {
            let mut batch = catalog.make_batch(
                NativeVectorEnvConfig::new(descriptor.id().to_owned(), lanes)
                    .with_worker_seeds(seeds)
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )?;
            batch.reset()?;
            Simulator::Host(Box::new(batch))
        };
        Self::assemble(short_name, &descriptor, sim, lanes, seed)
    }

    fn assemble(
        short_name: &'static str,
        descriptor: &NativeEnvDescriptor<'_>,
        sim: Simulator,
        lanes: usize,
        seed: u64,
    ) -> GymnasiumResult<Self> {
        let heuristic = controller::Config::new(short_name)?;
        let action_schema = descriptor.action_schema();
        let editable = crate::editable::EditablePolicy::new(
            short_name,
            descriptor.observation_schema().shape().iter().product(),
            match action_schema {
                NativeSpaceSchema::Discrete { n, .. } => n,
                NativeSpaceSchema::Box { shape, .. } => shape.iter().product(),
                _ => {
                    return Err(GymnasiumError::ValueError(format!(
                        "unsupported action schema for environment {}",
                        descriptor.id()
                    )));
                }
            },
            action_schema.is_box(),
        )?;
        let editable_scratch = vec![0.0; editable.scratch_len()];
        let domain = action_domain(descriptor.action_schema())?;
        #[cfg(target_arch = "wasm32")]
        let action_dim = match &domain {
            ActionDomain::Discrete { .. } => 1,
            ActionDomain::Box { low, .. } => low.len(),
        };
        Ok(Self {
            short_name,
            env_id: descriptor.id().to_owned(),
            domain,
            schema: descriptor.params_schema(),
            sim,
            lanes: (0..lanes)
                .map(|lane| Lane::new(seed.wrapping_add(lane as u64)))
                .collect(),
            seed,
            tally: Tally::default(),
            action: Vec::new(),
            actions: Vec::new(),
            indices: Vec::new(),
            #[cfg(target_arch = "wasm32")]
            resident_actions: Vec::with_capacity(lanes * action_dim),
            scratch: controller::Scratch::default(),
            heuristic,
            editable,
            editable_scratch,
            pretrained_scratch: crate::pretrained::for_env(short_name)
                .map(|policy| vec![0.0; policy.scratch_len()])
                .unwrap_or_default(),
        })
    }

    pub fn short_name(&self) -> &'static str {
        self.short_name
    }

    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    pub fn lanes(&self) -> usize {
        self.lanes.len()
    }

    /// What steps the lanes: `"rust"`, `"cubecl-gpu"` or `"cubecl-cpu"`.
    pub fn simulator(&self) -> &'static str {
        match &self.sim {
            Simulator::Host(_) => "rust",
            Simulator::Scalar(_) => "rust",
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => match resident.adapter {
                crate::device::Adapter::Gpu => "cubecl-gpu",
                crate::device::Adapter::Cpu => "cubecl-cpu",
            },
        }
    }

    /// The WebGPU adapter's self-description for a resident swarm; empty otherwise or when the
    /// browser withholds it.
    pub fn adapter_label(&self) -> &str {
        match &self.sim {
            Simulator::Host(_) => "",
            Simulator::Scalar(_) => "",
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => &resident.connection.label,
        }
    }

    pub fn total_steps(&self) -> u64 {
        self.tally.total_steps
    }

    pub fn episodes(&self) -> u64 {
        self.tally.episodes
    }

    pub fn recent_returns(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.tally.recent_returns.iter().copied()
    }

    pub fn observation(&self, lane: usize) -> Option<&[f32]> {
        self.sim.observation(lane)
    }

    pub fn heuristic_info(&self) -> String {
        self.heuristic.info_json()
    }

    pub fn heuristic_values(&self) -> &[f32] {
        self.heuristic.values()
    }

    /// Replace the heuristic's settings atomically; see [`controller::Config::replace`].
    ///
    /// # Errors
    ///
    /// Propagates [`controller::Config::replace`]'s [`GymnasiumError::ValueError`] for a wrong
    /// value count or an out-of-range or non-integer value, leaving the settings unchanged.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn set_heuristic_values(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.heuristic.replace(values)
    }

    /// Restore the heuristic's default settings.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn reset_heuristic(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.heuristic.reset();
        Ok(())
    }

    pub fn editable_policy_info(&self) -> String {
        self.editable.info_json().to_owned()
    }

    pub fn editable_weights(&self) -> &[f32] {
        self.editable.values()
    }

    /// Replace the editable policy's weights atomically, in their published order.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `values` does not hold exactly one value per
    /// weight or any value is not finite or lies outside `[-100, 100]`; the weights are then
    /// unchanged.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn set_editable_weights(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.editable.replace(values)
    }

    /// Restore the editable policy's default weights.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn reset_editable_policy(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.editable.reset();
        Ok(())
    }

    /// Clear completed-return statistics and exclude episodes already in progress until they
    /// begin again. Environment state, random streams, last transitions, policies and lifetime
    /// step/episode counts stay unchanged.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn clear_policy_returns(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        for lane in &mut self.lanes {
            // An ended resident lane has already begun its next episode in lane bookkeeping,
            // even though its terminal frame remains visible until the next device step.
            lane.straddles_write = lane.episode_steps > 0;
        }
        self.clear_returns();
        Ok(())
    }

    #[cfg(target_arch = "wasm32")]
    fn ensure_host_policy_mutable(&self) -> GymnasiumResult<()> {
        if let Simulator::Resident(resident) = &self.sim {
            resident.check_failure()?;
            match &resident.batch {
                ResidentBatchState::Ready(_) => {}
                ResidentBatchState::Busy => return Err(asynchronous()),
                ResidentBatchState::Failed(_) => unreachable!("failure was checked above"),
            }
        }
        Ok(())
    }

    pub fn episode_return(&self, lane: usize) -> Option<f32> {
        self.lanes.get(lane).map(|lane| lane.episode_return)
    }

    /// `lane`'s most recent step, if it has stepped since construction or the last reset.
    pub fn last_transition(&self, lane: usize) -> Option<&Transition> {
        self.lanes.get(lane)?.last.as_ref()
    }

    /// Whether `lane`'s episode has not taken a step yet: its frame does not continue the
    /// previous one. A resident lane that just ended still shows its final frame (it resets on
    /// the next step), which continues the previous one.
    pub fn fresh(&self, lane: usize) -> Option<bool> {
        let state = self.lanes.get(lane)?;
        #[cfg(target_arch = "wasm32")]
        if let Simulator::Resident(resident) = &self.sim
            && resident.ended[lane]
        {
            return Some(false);
        }
        Some(state.episode_steps == 0)
    }

    /// Step every lane once with actions from `policy`. A manual action that any lane would
    /// refuse is refused before a lane moves. Resident swarms step through
    /// `step_resident` instead.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before any lane moves if a [`Policy::Manual`] action
    /// has the wrong length or a value outside the action space, if [`Policy::Pretrained`] is
    /// asked of an environment without a shipped policy or one whose dimensions do not match, if
    /// [`Policy::Editable`]'s input does not match the observation, if the heuristic, shipped or
    /// editable policy refuses a lane's observation or picks an action outside the action space,
    /// or if a Flappy frame is malformed; when a later lane's choice fails, earlier lanes' random
    /// streams and controller memory have already advanced. Propagates the environments' step
    /// errors. A resident
    /// swarm always refuses: with [`GymnasiumError::EnvLifecycleError`] after a device failure,
    /// else with [`GymnasiumError::ValueError`].
    pub fn step(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        // Refused before the choice, which advances the lanes' random streams.
        #[cfg(target_arch = "wasm32")]
        if let Simulator::Resident(resident) = &self.sim {
            resident.check_failure()?;
            return Err(asynchronous());
        }
        if let Policy::Manual(action) = policy {
            self.check_manual(action)?;
        }
        self.check_pretrained(policy)?;
        self.fill_actions(policy)?;
        if matches!(self.domain, ActionDomain::Discrete { .. }) {
            self.indices.clear();
            for &value in &self.actions {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be a non-negative integer, got {value}"
                    )));
                }
                self.indices.push(value.round() as usize);
            }
        }
        let batch = match &mut self.sim {
            Simulator::Host(batch) => batch,
            Simulator::Scalar(vector) => {
                let signals = match self.domain {
                    ActionDomain::Discrete { .. } => vector.step_discrete(&self.indices)?,
                    ActionDomain::Box { ref low, .. } => {
                        vector.step_continuous(&self.actions, low.len())?
                    }
                };
                let width = match self.domain {
                    ActionDomain::Discrete { .. } => 1,
                    ActionDomain::Box { ref low, .. } => low.len(),
                };
                record(
                    &mut self.lanes,
                    &mut self.tally,
                    &self.actions,
                    width,
                    &Signals {
                        rewards: &signals.rewards,
                        terminated: &signals.terminated,
                        truncated: &signals.truncated,
                        success: &signals.success,
                        reset: None,
                    },
                );
                return Ok(());
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(_) => return Err(asynchronous()),
        };
        match self.domain {
            ActionDomain::Discrete { .. } => {
                batch.step_discrete(&self.indices)?;
            }
            ActionDomain::Box { .. } => batch.step_continuous(&self.actions)?,
        }
        let width = batch.action_dim();
        record(
            &mut self.lanes,
            &mut self.tally,
            &self.actions,
            width,
            &Signals {
                rewards: batch.rewards(),
                terminated: batch.terminations(),
                truncated: batch.truncations(),
                success: &[],
                reset: None,
            },
        );
        Ok(())
    }

    /// Choose every lane's action into `self.actions`.
    fn fill_actions(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        self.actions.clear();
        for index in 0..self.lanes.len() {
            self.choose(index, policy)?;
            self.actions.extend_from_slice(&self.action);
        }
        Ok(())
    }

    /// Reseed every lane and its random actions with its construction seed, reset it, and clear
    /// the statistics, so a reset swarm replays what a new one with the same parameters would.
    ///
    /// # Errors
    ///
    /// Propagates the environments' reset errors; the host batch resets lane by lane, so earlier
    /// lanes may already be reset, while lane bookkeeping and statistics stay unchanged. A
    /// resident swarm returns [`GymnasiumError::EnvLifecycleError`] while a device step is in
    /// flight or after a device failure, and a failed device reset marks the device failed.
    pub fn reset(&mut self) -> GymnasiumResult<()> {
        match &mut self.sim {
            Simulator::Host(batch) => {
                for (index, lane) in self.lanes.iter().enumerate() {
                    batch.reset_lane(index, Some(lane.seed))?;
                }
            }
            Simulator::Scalar(vector) => vector.reset(
                (0..self.lanes.len())
                    .map(|index| Some(self.lanes[index].seed))
                    .collect(),
            )?,
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => resident.reset()?,
        }
        for lane in &mut self.lanes {
            lane.begin_episode();
            lane.rng = SplitMix64::for_actions(lane.seed);
            lane.last = None;
        }
        self.tally.total_steps = 0;
        self.tally.episodes = 0;
        self.clear_returns();
        Ok(())
    }

    /// Forget completed-episode returns, overall and per lane.
    fn clear_returns(&mut self) {
        for lane in &mut self.lanes {
            lane.completed = 0;
            lane.return_sum = 0.0;
        }
        self.tally.recent_returns.clear();
    }

    /// The environment's published parameter schema.
    pub fn schema(&self) -> ParamSchema {
        self.schema
    }

    /// Write one parameter on every lane, or on none: the environments validate the value and
    /// refuse Static fields, and if any lane refuses, every lane keeps its previous value.
    /// Nothing is clamped here. Like every parameter write, it clears the return statistics,
    /// which describe the old parameters, leaves the episodes in flight unrecorded, and redraws
    /// the start of lanes that have not stepped. Returns the canonical name of the field written.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `name` is neither a field nor an alias of
    /// [`Swarm::schema`], or if `value` does not fit the field's kind: an integer field needs an
    /// integer of magnitude below 2^53, a boolean field 0 or 1, and an `F64` field a finite value.
    /// Propagates a lane's refusal of the write (a Static field or a domain violation), after which
    /// every lane keeps its previous value; if restoring an earlier lane then also fails, the
    /// [`GymnasiumError::ValueError`] names the lanes left changed. Also propagates errors from
    /// redrawing the start of lanes that have not stepped, and a resident swarm's device
    /// refusals and failures.
    pub fn set_param(&mut self, name: &str, value: f64) -> GymnasiumResult<&'static str> {
        let (name, value) = param_value(self.schema, name, value)?;
        let map = BTreeMap::from([(name.to_owned(), value)]);
        self.write_lanes(&vec![map; self.lanes.len()])?;
        Ok(name)
    }

    /// Apply `maps[i]` to lane `i` for every lane, or to none. Keys must be canonical names.
    fn write_lanes(&mut self, maps: &[BTreeMap<String, InfoValue>]) -> GymnasiumResult<()> {
        let untouched = self.tally.total_steps == 0;
        match &mut self.sim {
            Simulator::Host(batch) => write_host_lanes(batch, maps)?,
            Simulator::Scalar(vector) => {
                if untouched {
                    let seeds = self.lanes.iter().map(|lane| Some(lane.seed)).collect();
                    vector.rebuild(maps, seeds)?;
                } else {
                    vector.write_lanes(maps)?;
                }
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => resident.write_lanes(self.schema, maps)?,
        }
        // Before anything has stepped, the redraw starts from each lane's construction seed, so
        // a reset swarm still replays a new one written the same way.
        match &mut self.sim {
            Simulator::Host(batch) => {
                for (index, lane) in self.lanes.iter_mut().enumerate() {
                    if lane.episode_steps == 0 {
                        // Its start was drawn under the old parameters; draw it again under the
                        // new ones.
                        batch.reset_lane(index, untouched.then_some(lane.seed))?;
                        lane.begin_episode();
                    } else {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
            Simulator::Scalar(vector) => {
                if !untouched {
                    let mask = self
                        .lanes
                        .iter()
                        .map(|lane| lane.episode_steps == 0)
                        .collect();
                    vector.reset_lanes(mask, vec![None; self.lanes.len()])?;
                }
                for lane in &mut self.lanes {
                    if untouched || lane.episode_steps == 0 {
                        lane.begin_episode();
                    } else {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                // The device resets every lane or none. Untouched, that is the same redraw; once
                // lanes have stepped, an ended lane draws its next start under the new values
                // anyway, and every other episode in flight straddles the write.
                if untouched {
                    resident.reset()?;
                }
                for (index, lane) in self.lanes.iter_mut().enumerate() {
                    if untouched {
                        lane.begin_episode();
                    } else if !resident.ended[index] {
                        lane.memory.retune();
                        lane.straddles_write = true;
                    }
                }
            }
        }
        self.clear_returns();
        Ok(())
    }

    /// Give each lane its own values for every Dynamic `F64` field, drawn uniformly from the
    /// schema's default randomization range. `spread` in `[0, 1]` shrinks that range around the
    /// default, so 0 restores the defaults. Draws depend only on the swarm seed and `roll`, so a
    /// `(spread, roll)` pair always reproduces the same lanes. All lanes change or none do.
    ///
    /// # Errors
    ///
    /// Propagates the same write errors as [`Swarm::set_param`] after its name and value checks:
    /// a lane's refusal of its drawn values (a NaN `spread` draws NaN), a failed rollback, a failed
    /// redraw, and a resident swarm's device refusals and failures.
    pub fn randomize(&mut self, spread: f64, roll: u64) -> GymnasiumResult<()> {
        let spread = spread.clamp(0.0, 1.0);
        let mut rng = SplitMix64(
            self.seed ^ 0xD1B5_4A32_D192_ED03 ^ roll.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let maps = (0..self.lanes.len())
            .map(|_| {
                self.schema
                    .searchable_fields()
                    .map(|field| {
                        let (low, high) = field.default_range;
                        let low = field.default + (low - field.default) * spread;
                        let high = field.default + (high - field.default) * spread;
                        let value = low + (high - low) * rng.unit();
                        (field.name.to_owned(), InfoValue::F64(value))
                    })
                    .collect::<BTreeMap<String, InfoValue>>()
            })
            .collect::<Vec<_>>();
        self.write_lanes(&maps)
    }

    /// Lay the lanes out as a grid `columns` cells wide over two Dynamic `F64` parameters: lane
    /// `i` takes the centre of x cell `i % columns` and y cell `i / columns`, spaced
    /// geometrically for log-scale fields. The axes may have different cell counts. Every other
    /// searchable parameter returns to its default, then all lanes and statistics reset. If any
    /// lane refuses its cell, no lane changes and nothing resets. Returns the row count.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before anything changes if `columns` is zero or does
    /// not divide the lane count, if both axes name the same field, if an axis does not name a
    /// Dynamic `F64` field (aliases are not resolved), or if an axis range is not finite, is empty
    /// or reversed, or starts at or below zero on a log-scale field. Propagates the same write
    /// errors as [`Swarm::set_param`] and then any error from [`Swarm::reset`].
    pub fn sweep(
        &mut self,
        x: &SweepAxis<'_>,
        y: &SweepAxis<'_>,
        columns: usize,
    ) -> GymnasiumResult<usize> {
        let lanes = self.lanes.len();
        if columns == 0 || !lanes.is_multiple_of(columns) {
            return Err(GymnasiumError::ValueError(format!(
                "a sweep needs a lane count divisible by its column count, got {lanes} lanes \
                 in {columns} columns"
            )));
        }
        let rows = lanes / columns;
        if x.name == y.name {
            return Err(GymnasiumError::ValueError(format!(
                "sweep axes must differ, both are {:?}",
                x.name
            )));
        }
        let x_log = self.sweep_axis_is_log(x)?;
        let y_log = self.sweep_axis_is_log(y)?;
        let defaults: BTreeMap<String, InfoValue> = self
            .schema
            .searchable_fields()
            .map(|field| (field.name.to_owned(), InfoValue::F64(field.default)))
            .collect();
        let maps = (0..self.lanes.len())
            .map(|index| {
                let mut map = defaults.clone();
                let cell_x = axis_value(x, x_log, index % columns, columns);
                let cell_y = axis_value(y, y_log, index / columns, rows);
                map.insert(x.name.to_owned(), InfoValue::F64(cell_x));
                map.insert(y.name.to_owned(), InfoValue::F64(cell_y));
                map
            })
            .collect::<Vec<_>>();
        self.write_lanes(&maps)?;
        self.reset()?;
        Ok(rows)
    }

    /// Whether `axis` names a searchable (Dynamic `F64`) field with log scale; errors for any
    /// other field or an empty or non-finite range. Domain checks stay with the environment.
    fn sweep_axis_is_log(&self, axis: &SweepAxis<'_>) -> GymnasiumResult<bool> {
        let field = self
            .schema
            .searchable_fields()
            .find(|field| field.name == axis.name)
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "{:?} is not a Dynamic f64 parameter of {}",
                    axis.name, self.env_id
                ))
            })?;
        let log = field.scale.as_str() == "log";
        if !(axis.low.is_finite() && axis.high.is_finite() && axis.low < axis.high)
            || (log && axis.low <= 0.0)
        {
            return Err(GymnasiumError::ValueError(format!(
                "invalid sweep range {}..{} for {:?}",
                axis.low, axis.high, axis.name
            )));
        }
        Ok(log)
    }

    /// Mean completed-episode return of each lane since the last reset, accepted parameter write
    /// or policy-return clear; `None` before a lane's first such episode ends.
    pub fn lane_mean_returns(&self) -> impl ExactSizeIterator<Item = Option<f32>> + '_ {
        self.lanes.iter().map(|lane| {
            (lane.completed > 0).then(|| (lane.return_sum / f64::from(lane.completed)) as f32)
        })
    }

    /// Completed episodes of each lane since the last reset, accepted parameter write or
    /// policy-return clear.
    pub fn lane_episodes(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.lanes.iter().map(|lane| lane.completed)
    }

    /// Current value of one parameter on one lane, by canonical name or alias.
    pub fn param(&self, lane: usize, name: &str) -> Option<f64> {
        match &self.sim {
            Simulator::Host(batch) => {
                let map = batch.lane_params_map(lane).ok()?;
                let name = self.schema.field(name).map_or(name, |field| field.name);
                match map.get(name)? {
                    InfoValue::F64(value) => Some(*value),
                    InfoValue::I64(value) => Some(*value as f64),
                    InfoValue::U64(value) => Some(*value as f64),
                    InfoValue::Bool(value) => Some(f64::from(u8::from(*value))),
                    _ => None,
                }
            }
            Simulator::Scalar(vector) => {
                let params = vector.lane_params(lane)?;
                let field = self.schema.field(name)?;
                params.get(self.schema.index_of(field.name)?).copied()
            }
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                Some(resident.params.get(lane)?[self.schema.index_of(name)?])
            }
        }
    }

    /// Render one lane's current frame, drawn with the parameters the lane simulates.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below [`Swarm::lanes`], or for a
    /// resident lane whose state row cannot be drawn. Propagates the host environments' scene
    /// errors.
    pub fn scene(&mut self, lane: usize) -> GymnasiumResult<Scene> {
        if lane >= self.lanes.len() {
            return Err(GymnasiumError::ValueError(format!(
                "lane {lane} is out of range"
            )));
        }
        match &self.sim {
            Simulator::Host(batch) => batch.lane_scene(lane),
            Simulator::Scalar(vector) => vector.scene(self.short_name, lane),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                let row = self.sim.observation(lane).unwrap_or_default();
                gymnasium::envs::scene_from_obs_with_params(
                    self.short_name,
                    row,
                    &resident.params[lane],
                )
                .ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "lane {lane}'s state row cannot be drawn as {}",
                        self.env_id
                    ))
                })
            }
        }
    }

    /// Frames per second the environment declares for real-time display (its control rate).
    pub fn render_fps(&self) -> Option<u32> {
        match &self.sim {
            Simulator::Host(batch) => batch.lane_frame_rate(0).ok(),
            Simulator::Scalar(vector) => vector.render_fps(),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => resident.render_fps,
        }
    }

    /// Discrete action count, or 0 for a box action space.
    pub fn discrete_actions(&self) -> usize {
        match &self.domain {
            ActionDomain::Discrete { n, .. } => *n,
            ActionDomain::Box { .. } => 0,
        }
    }

    /// Box action bounds as `[low0, high0, low1, high1, ...]`, empty for discrete spaces.
    pub fn action_bounds(&self) -> Vec<f32> {
        match &self.domain {
            ActionDomain::Discrete { .. } => Vec::new(),
            ActionDomain::Box { low, high } => low
                .iter()
                .zip(high)
                .flat_map(|(low, high)| [*low, *high])
                .collect(),
        }
    }

    /// Refuse a manual action any lane would refuse, before a lane moves: a step that failed
    /// part-way would leave earlier lanes a step ahead and the controllers' memory folded.
    fn check_manual(&self, action: &[f32]) -> GymnasiumResult<()> {
        let refuse = |why: String| {
            Err(GymnasiumError::ValueError(format!(
                "{}: {why}",
                self.env_id
            )))
        };
        match &self.domain {
            ActionDomain::Discrete { start, n } => {
                let [value] = action else {
                    return refuse(format!("expects 1 action value, got {}", action.len()));
                };
                let valid = value.is_finite()
                    && value.fract() == 0.0
                    && *value >= *start as f32
                    && *value < (start + n) as f32;
                if !valid {
                    return refuse(format!(
                        "action must be an integer in {start}..{}, got {value}",
                        start + n
                    ));
                }
            }
            ActionDomain::Box { low, high } => {
                if action.len() != low.len() {
                    return refuse(format!(
                        "expects {} action value(s), got {}",
                        low.len(),
                        action.len()
                    ));
                }
                for (dim, ((value, low), high)) in action.iter().zip(low).zip(high).enumerate() {
                    if !(value.is_finite() && low <= value && value <= high) {
                        return refuse(format!(
                            "action {dim} must lie in [{low}, {high}], got {value}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// Pick `lane`'s next action into `self.action` and return it. A step the controller did not
    /// choose still reaches its memory, so it can take over mid-episode.
    fn choose(&mut self, lane: usize, policy: &Policy) -> GymnasiumResult<&[f32]> {
        self.action.clear();
        let Self {
            sim,
            lanes,
            action,
            scratch,
            pretrained_scratch,
            heuristic,
            editable,
            editable_scratch,
            domain,
            short_name,
            ..
        } = self;
        #[cfg(target_arch = "wasm32")]
        if let Simulator::Resident(resident) = sim
            && resident.ended[lane]
        {
            // This step resets the lane and ignores its action, which must still be admissible.
            neutral_action(domain, action);
            return Ok(&self.action);
        }
        let obs = sim
            .observation(lane)
            .expect("every lane has an observation once the batch is reset");
        let lane = &mut lanes[lane];
        let mut flappy_history = lane.flappy_features.clone();
        let mut flappy_features = [0.0; 6];
        if *short_name == "flappy" {
            flappy_features = if lane.episode_steps == 0 || !lane.flappy_features_initialized {
                flappy_history.reset(obs)?
            } else {
                flappy_history.observe(obs)?
            };
        }
        match policy {
            Policy::Manual(manual) => action.extend_from_slice(manual),
            Policy::Controller => {
                if !controller::act_configured(
                    short_name,
                    obs,
                    heuristic,
                    &mut lane.memory,
                    scratch,
                    action,
                ) {
                    return Err(GymnasiumError::ValueError(format!(
                        "heuristic refused observation for environment {short_name:?}"
                    )));
                }
            }
            Policy::Pretrained => {
                let policy = crate::pretrained::for_env(short_name)
                    .expect("pretrained policy availability checked before choosing");
                action.resize(policy.action_dim(), 0.0);
                let model_obs: &[f32] = match policy.preprocessing {
                    crate::pretrained::Preprocessing::FlappyPixelsV1 => &flappy_features,
                    crate::pretrained::Preprocessing::Identity
                    | crate::pretrained::Preprocessing::TaxiOneHotV1 => obs,
                };
                let chose = policy.act(model_obs, pretrained_scratch, action);
                if !chose {
                    return Err(GymnasiumError::ValueError(format!(
                        "RL policy refused observation for environment {short_name:?}"
                    )));
                }
                domain.map_pretrained(action)?;
            }
            Policy::Editable => {
                action.resize(editable.action_dim(), 0.0);
                let model_obs: &[f32] = match editable.preprocessing() {
                    crate::pretrained::Preprocessing::FlappyPixelsV1 => &flappy_features,
                    crate::pretrained::Preprocessing::Identity
                    | crate::pretrained::Preprocessing::TaxiOneHotV1 => obs,
                };
                if !editable.act(model_obs, editable_scratch, action) {
                    return Err(GymnasiumError::ValueError(format!(
                        "editable policy refused observation for environment {short_name:?}"
                    )));
                }
                domain.map_pretrained(action)?;
            }
            Policy::Random => sample_action(domain, &mut lane.rng, action),
        }
        lane.flappy_features = flappy_history;
        lane.flappy_features_initialized = true;
        if !matches!(policy, Policy::Controller) {
            controller::follow(short_name, obs, action, &mut lane.memory);
        }
        Ok(&self.action)
    }

    fn check_pretrained(&self, policy: &Policy) -> GymnasiumResult<()> {
        if matches!(policy, Policy::Pretrained) {
            let Some(policy) = crate::pretrained::for_env(self.short_name) else {
                return Err(GymnasiumError::ValueError(format!(
                    "no RL policy for environment {:?}",
                    self.short_name
                )));
            };
            let input_dim = policy.raw_input_dim();
            let feature_input_dim = policy.feature_input_dim();
            let output_dim = policy.layers.last().map(|layer| layer.output);
            let observation_dim = self.sim.observation(0).map(<[f32]>::len);
            let compatible = Some(input_dim) == observation_dim
                && policy
                    .layers
                    .first()
                    .is_some_and(|layer| layer.input == feature_input_dim)
                && match (&self.domain, policy.action_rule) {
                    (ActionDomain::Discrete { n, .. }, crate::pretrained::ActionRule::Argmax) => {
                        output_dim == Some(*n)
                    }
                    (ActionDomain::Box { low, .. }, crate::pretrained::ActionRule::TanhMean) => {
                        output_dim == Some(2 * low.len())
                    }
                    _ => false,
                };
            if !compatible {
                return Err(GymnasiumError::ValueError(format!(
                    "RL policy dimensions do not match environment {:?}",
                    self.short_name
                )));
            }
        }
        if matches!(policy, Policy::Editable) {
            let observation_dim = self.sim.observation(0).map(<[f32]>::len);
            if Some(self.editable.raw_input_dim()) != observation_dim {
                return Err(GymnasiumError::ValueError(format!(
                    "editable policy raw input dimension does not match environment {:?}",
                    self.short_name
                )));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn host_batch(&self) -> &AnyNativeBatchEnv {
        match &self.sim {
            Simulator::Host(batch) => batch,
            Simulator::Scalar(_) => unreachable!("batch-only tests use batch-backed swarms"),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(_) => unreachable!("tests build host swarms"),
        }
    }
}

/// Check the lane budget and resolve `env` to its short name and canonical ID.
fn admit(env: &str, lanes: usize) -> GymnasiumResult<(&'static str, &'static str)> {
    if lanes == 0 {
        return Err(GymnasiumError::ValueError(format!(
            "lane count must be positive, got {lanes}"
        )));
    }
    let resolved = resolve(env)?;
    let maximum = max_lanes(env)?;
    if lanes > maximum {
        return Err(GymnasiumError::ValueError(format!(
            "lane count for {} must be in 1..={maximum}, got {lanes}",
            resolved.1
        )));
    }
    Ok(resolved)
}

/// Maximum simultaneous lanes admitted for a short name or canonical environment ID.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `env` is neither a short name nor a canonical ID in
/// [`ENVIRONMENTS`].
pub fn max_lanes(env: &str) -> GymnasiumResult<usize> {
    let (_, id) = resolve(env)?;
    Ok(if uses_scalar_vector(id) {
        RAPIER_MAX_LANES
    } else {
        MAX_LANES
    })
}

fn uses_scalar_vector(id: &str) -> bool {
    matches!(
        id,
        "rs/physics/lander"
            | "rs/physics/lander_continuous"
            | "rs/physics/reacher"
            | "rs/physics/pusher"
    )
}

/// Apply `maps[i]` to lane `i` of a host batch for every lane, or roll the lanes already written
/// back to their previous values of the written fields and return the refusal. Keys must be
/// canonical names, which is how the previous values are read back. Each lane validates its whole
/// map before storing any of it, and a lane's previous values passed that check, so the rollback
/// is not expected to be refused; if it is, every lane is still tried and the error names the
/// lanes left changed.
fn write_host_lanes(
    batch: &mut AnyNativeBatchEnv,
    maps: &[BTreeMap<String, InfoValue>],
) -> GymnasiumResult<()> {
    write_lanes_all_or_nothing(
        batch,
        maps.len(),
        |batch, index| {
            let current = batch.lane_params_map(index)?;
            Ok(maps[index]
                .keys()
                .filter_map(|name| Some((name.clone(), current.get(name)?.clone())))
                .collect::<BTreeMap<String, InfoValue>>())
        },
        |batch, index| batch.set_lane_params_map(index, &maps[index]),
        AnyNativeBatchEnv::set_lane_params_map,
        "restoring the earlier lanes then failed for",
    )
}

/// Fold one step's signals into the lanes and the tally. A lane the step reset instead of stepping
/// (resident autoreset) keeps its last transition and counts nothing; its episode already ended.
fn record(
    lanes: &mut [Lane],
    tally: &mut Tally,
    actions: &[f32],
    width: usize,
    signals: &Signals<'_>,
) {
    for (index, lane) in lanes.iter_mut().enumerate() {
        if signals.reset.is_some_and(|reset| reset[index]) {
            continue;
        }
        let reward = signals.rewards[index];
        let terminated = signals.terminated[index];
        let truncated = signals.truncated[index];
        let success = signals.success.get(index).copied().flatten();
        lane.episode_return += reward;
        lane.episode_steps += 1;
        tally.total_steps += 1;
        let last = lane.last.get_or_insert_with(Transition::default);
        last.action.clear();
        last.action
            .extend_from_slice(&actions[index * width..(index + 1) * width]);
        last.reward = reward;
        last.terminated = terminated;
        last.truncated = truncated;
        last.success = success;
        last.episode_step = lane.episode_steps;
        if terminated || truncated {
            if !lane.straddles_write {
                if tally.recent_returns.len() == RECENT_RETURNS {
                    tally.recent_returns.pop_front();
                }
                tally.recent_returns.push_back(lane.episode_return);
                lane.completed += 1;
                lane.return_sum += f64::from(lane.episode_return);
            }
            tally.episodes += 1;
            lane.begin_episode();
        }
    }
}

/// Append a uniform sample from the action space, drawn from the lane's own stream.
fn sample_action(domain: &ActionDomain, rng: &mut SplitMix64, out: &mut Vec<f32>) {
    match domain {
        ActionDomain::Discrete { start, n } => {
            let pick = start + ((rng.next() % (*n as u64)) as usize);
            out.push(pick as f32);
        }
        ActionDomain::Box { low, high } => {
            for (low, high) in low.iter().zip(high) {
                let unit = rng.unit() as f32;
                out.push(low + (high - low) * unit);
            }
        }
    }
}

/// An admissible action that means nothing in particular: the first index, or zero clipped into
/// the box.
#[cfg(target_arch = "wasm32")]
fn neutral_action(domain: &ActionDomain, out: &mut Vec<f32>) {
    match domain {
        ActionDomain::Discrete { start, .. } => out.push(*start as f32),
        ActionDomain::Box { low, high } => out.extend(
            low.iter()
                .zip(high)
                .map(|(low, high)| 0.0_f32.clamp(*low, *high)),
        ),
    }
}

fn resolve(env: &str) -> GymnasiumResult<(&'static str, &'static str)> {
    ENVIRONMENTS
        .iter()
        .copied()
        .find(|(short, id)| *short == env || *id == env)
        .ok_or_else(|| GymnasiumError::ValueError(format!("unknown demo environment {env:?}")))
}

fn action_domain(schema: NativeSpaceSchema) -> GymnasiumResult<ActionDomain> {
    if let Some(domain) = schema.discrete_domain() {
        return Ok(ActionDomain::Discrete {
            start: domain.start(),
            n: domain.n(),
        });
    }
    let len: usize = schema.shape().iter().product();
    let (low, high) = match schema.bounds() {
        Some(NativeBoxBounds::Identical { low, high }) => (vec![low; len], vec![high; len]),
        Some(NativeBoxBounds::Independent { bounds }) => bounds.iter().copied().unzip(),
        _ => {
            return Err(GymnasiumError::ValueError(
                "unsupported action schema".to_owned(),
            ));
        }
    };
    Ok(ActionDomain::Box { low, high })
}

/// The resident path: construction, the asynchronous step and read, and the host copy's upkeep.
#[cfg(target_arch = "wasm32")]
mod resident_path {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::{
        ActionDomain, BTreeMap, GymnasiumError, GymnasiumResult, InfoValue, NativeEnvCatalog,
        ParamSchema, Policy, Resident, ResidentBatchState, Signals, Simulator, Swarm, admit,
        fill_resident_actions, record,
    };
    use crate::device::{Adapter, ResidentBatch, connect};

    struct ResidentActionsLease {
        swarm: Rc<RefCell<Swarm>>,
        buffer: Vec<f32>,
    }

    impl Drop for ResidentActionsLease {
        fn drop(&mut self) {
            if let Ok(mut swarm) = self.swarm.try_borrow_mut() {
                swarm.resident_actions = std::mem::take(&mut self.buffer);
            }
        }
    }

    pub(super) fn busy() -> GymnasiumError {
        GymnasiumError::EnvLifecycleError(
            "the CubeCL simulator is busy with a step; try again once it lands".to_owned(),
        )
    }

    pub(super) fn failed(cause: &str) -> GymnasiumError {
        GymnasiumError::EnvLifecycleError(format!(
            "resident device operation failed: {cause}; rebuild the swarm before retrying"
        ))
    }

    impl Resident {
        pub(super) fn check_failure(&self) -> GymnasiumResult<()> {
            if let ResidentBatchState::Failed(cause) = &self.batch {
                return Err(failed(cause));
            }
            if let Some(failure) = self.connection.failure() {
                return Err(failed(&failure));
            }
            Ok(())
        }

        fn batch(&mut self) -> GymnasiumResult<&mut ResidentBatch> {
            self.check_failure()?;
            match &mut self.batch {
                ResidentBatchState::Ready(batch) => Ok(batch),
                ResidentBatchState::Busy => Err(busy()),
                ResidentBatchState::Failed(_) => unreachable!("failure was checked above"),
            }
        }

        fn take_batch(&mut self) -> GymnasiumResult<Box<ResidentBatch>> {
            self.check_failure()?;
            if matches!(&self.batch, ResidentBatchState::Busy) {
                return Err(busy());
            }
            match std::mem::replace(&mut self.batch, ResidentBatchState::Busy) {
                ResidentBatchState::Ready(batch) => Ok(batch),
                ResidentBatchState::Busy | ResidentBatchState::Failed(_) => {
                    unreachable!("batch state was checked before taking")
                }
            }
        }

        fn fail_batch(&mut self, batch: Box<ResidentBatch>, error: &GymnasiumError) {
            drop(batch);
            self.batch = ResidentBatchState::Failed(error.to_string());
        }

        /// Reset every lane on the device; the host copy is read again before the next choice.
        pub(super) fn reset(&mut self) -> GymnasiumResult<()> {
            if let Err(error) = self.batch()?.reset() {
                self.batch = ResidentBatchState::Failed(error.to_string());
                return Err(error);
            }
            self.stale = true;
            self.ended.fill(false);
            Ok(())
        }

        /// Merge `maps[i]` into lane `i`'s values and install them all with one upload, or none.
        pub(super) fn write_lanes(
            &mut self,
            schema: ParamSchema,
            maps: &[BTreeMap<String, InfoValue>],
        ) -> GymnasiumResult<()> {
            let mut updates = Vec::with_capacity(maps.len());
            for (lane, map) in maps.iter().enumerate() {
                let mut values = self.params[lane].clone();
                schema.apply_map(&mut values, map, true)?;
                updates.push((lane, values));
            }
            if let Err(error) = self.batch()?.set_lanes_params(&updates) {
                self.batch = ResidentBatchState::Failed(error.to_string());
                return Err(error);
            }
            for (lane, values) in updates {
                self.params[lane] = values;
            }
            Ok(())
        }
    }

    impl Swarm {
        /// Build `lanes` resident lanes of `env` on `adapter`'s WebGPU device, seeded with `seed`
        /// (the device keys each lane's draws on seed, lane and episode), and read their starts.
        /// Random actions still come from lane `i`'s host stream, seeded `seed + i`.
        ///
        /// # Errors
        ///
        /// Fails like [`Swarm::new`] for an unknown `env`, an inadmissible `lanes`, or an error
        /// from the catalog, the heuristic or the editable policy. Returns
        /// [`GymnasiumError::EnvLifecycleError`] if `adapter` cannot be connected or the device
        /// reports a failure after the first read, and [`GymnasiumError::ValueError`] for a
        /// discrete row whose actions do not start at 0. Propagates errors from building the
        /// resident batch on the device and reading the lanes' starts.
        pub async fn new_resident(
            env: &str,
            lanes: usize,
            seed: u64,
            adapter: Adapter,
        ) -> GymnasiumResult<Self> {
            let (short_name, id) = admit(env, lanes)?;
            let catalog = NativeEnvCatalog::new()?;
            let descriptor = catalog.descriptor(id)?;
            let connection = connect(adapter)
                .await
                .map_err(GymnasiumError::EnvLifecycleError)?;
            let batch = ResidentBatch::new(short_name, lanes, seed, &connection.device)?;
            let observations = batch.observe().await?;
            if let Some(failure) = connection.failure() {
                return Err(GymnasiumError::EnvLifecycleError(failure));
            }
            let schema = descriptor.params_schema();
            let resident = Resident {
                width: batch.row_width(),
                batch: ResidentBatchState::Ready(Box::new(batch)),
                connection,
                adapter,
                observations,
                params: vec![schema.default_values(); lanes],
                stale: false,
                ended: vec![false; lanes],
                render_fps: descriptor.capabilities().render_fps(),
            };
            let swarm = Self::assemble(
                short_name,
                &descriptor,
                Simulator::Resident(Box::new(resident)),
                lanes,
                seed,
            )?;
            if let ActionDomain::Discrete { start, .. } = swarm.domain
                && start != 0
            {
                return Err(GymnasiumError::ValueError(format!(
                    "{} numbers its actions from {start}; resident actions start at 0",
                    swarm.env_id
                )));
            }
            Ok(swarm)
        }

        fn resident(&mut self) -> GymnasiumResult<&mut Resident> {
            match &mut self.sim {
                Simulator::Resident(resident) => Ok(resident),
                Simulator::Host(_) | Simulator::Scalar(_) => Err(GymnasiumError::ValueError(
                    "the host batch steps synchronously".to_owned(),
                )),
            }
        }

        /// Take the device batch for an asynchronous operation, after any device failure.
        fn take_batch(&mut self) -> GymnasiumResult<Box<ResidentBatch>> {
            let resident = self.resident()?;
            resident.take_batch()
        }

        /// Choose every lane's action, admissible for the strict resident admission: a manual
        /// action is checked like the host batch's, and a box action is clipped into the bounds
        /// as the host batch clips it.
        fn resident_actions(&mut self, policy: &Policy) -> GymnasiumResult<()> {
            if let Policy::Manual(action) = policy {
                self.check_manual(action)?;
            }
            self.check_pretrained(policy)?;
            self.fill_actions(policy)?;
            fill_resident_actions(&self.domain, &self.actions, &mut self.resident_actions)
        }

        fn finish_step(
            &mut self,
            batch: Box<ResidentBatch>,
            actions: &[f32],
            readback: GymnasiumResult<crate::device::Readback>,
        ) -> GymnasiumResult<()> {
            let width = match &self.domain {
                ActionDomain::Discrete { .. } => 1,
                ActionDomain::Box { low, .. } => low.len(),
            };
            let Self {
                sim, lanes, tally, ..
            } = self;
            let Simulator::Resident(resident) = sim else {
                unreachable!("only resident swarms take a device batch");
            };
            let readback = match readback {
                Ok(readback) => readback,
                Err(error) => {
                    resident.fail_batch(batch, &error);
                    return Err(error);
                }
            };
            resident.batch = ResidentBatchState::Ready(batch);
            record(
                lanes,
                tally,
                actions,
                width,
                &Signals {
                    rewards: &readback.rewards,
                    terminated: &readback.terminated,
                    truncated: &readback.truncated,
                    success: &[],
                    reset: Some(&readback.reset),
                },
            );
            for (ended, (terminated, truncated)) in resident
                .ended
                .iter_mut()
                .zip(readback.terminated.iter().zip(&readback.truncated))
            {
                *ended = *terminated || *truncated;
            }
            resident.observations = readback.observations;
            Ok(())
        }

        fn finish_read(
            &mut self,
            batch: Box<ResidentBatch>,
            observations: GymnasiumResult<Vec<f32>>,
        ) -> GymnasiumResult<()> {
            let resident = self.resident()?;
            resident.batch = ResidentBatchState::Ready(batch);
            resident.observations = observations?;
            resident.stale = false;
            Ok(())
        }
    }

    /// Read a resident swarm's state again if a reset moved it.
    pub(crate) async fn refresh(swarm: &Rc<RefCell<Swarm>>) -> GymnasiumResult<()> {
        let batch = {
            let mut guard = swarm.borrow_mut();
            let resident = guard.resident()?;
            resident.check_failure()?;
            if !resident.stale {
                return Ok(());
            }
            guard.take_batch()?
        };
        let observations = batch.observe().await;
        swarm.borrow_mut().finish_read(batch, observations)
    }

    /// Step a resident swarm once with actions from `policy`. No borrow of the swarm is held
    /// across an await, so the page can read the host copy while the device works; anything
    /// that needs the device meanwhile is refused as busy.
    pub(crate) async fn step_resident(
        swarm: &Rc<RefCell<Swarm>>,
        policy: &Policy,
    ) -> GymnasiumResult<()> {
        refresh(swarm).await?;
        let (mut batch, actions) = {
            let mut guard = swarm.borrow_mut();
            // A busy or failed device is refused before the choice, which advances the lanes'
            // random streams and controller memory.
            guard.resident()?.batch()?;
            guard.resident_actions(policy)?;
            let batch = guard.take_batch()?;
            let actions = ResidentActionsLease {
                swarm: Rc::clone(swarm),
                buffer: std::mem::take(&mut guard.resident_actions),
            };
            (batch, actions)
        };
        let readback = batch.step(&actions.buffer).await;
        let result = {
            swarm
                .borrow_mut()
                .finish_step(batch, &actions.buffer, readback)
        };
        drop(actions);
        result
    }
}

#[cfg(target_arch = "wasm32")]
pub(crate) use resident_path::{refresh, step_resident};

/// The refusal of a synchronous step on a resident swarm.
#[cfg(target_arch = "wasm32")]
fn asynchronous() -> GymnasiumError {
    GymnasiumError::ValueError("a resident swarm steps asynchronously".to_owned())
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "mapped actions and packed values are exact by construction"
)]
mod tests {
    use super::*;
    use crate::pack_scene;
    use gymnasium::envs::{ContinuousAction, DiscreteAction};
    use gymnasium::{TensorLike, VectorEnv};

    #[test]
    fn task_success_survives_same_step_autoreset_and_missing_stays_unknown() {
        let mut lane = Lane::new(3);
        let mut tally = Tally::default();
        record(
            std::slice::from_mut(&mut lane),
            &mut tally,
            &[0.0],
            1,
            &Signals {
                rewards: &[5.0],
                terminated: &[true],
                truncated: &[false],
                success: &[Some(true)],
                reset: None,
            },
        );
        assert_eq!(lane.episode_steps, 0);
        assert_eq!(lane.last.as_ref().and_then(|last| last.success), Some(true));

        record(
            std::slice::from_mut(&mut lane),
            &mut tally,
            &[0.0],
            1,
            &Signals {
                rewards: &[0.0],
                terminated: &[false],
                truncated: &[false],
                success: &[],
                reset: None,
            },
        );
        assert_eq!(lane.last.as_ref().and_then(|last| last.success), None);
    }

    #[test]
    fn the_controller_acts_exactly_where_it_claims_to() {
        for (short, _) in ENVIRONMENTS {
            let swarm = Swarm::new(short, 1, 7).unwrap();
            let mut action = Vec::new();
            let acted = controller::act(
                short,
                swarm.observation(0).unwrap(),
                &mut controller::Memory::default(),
                &mut controller::Scratch::default(),
                &mut action,
            );
            assert_eq!(acted, controller::covers(short), "{short}");
        }
        assert!(!controller::covers("constructor"));
    }

    #[test]
    fn every_environment_builds_steps_and_renders() {
        for (short, id) in ENVIRONMENTS {
            for policy in [Policy::Random, Policy::Controller, Policy::Editable] {
                let mut swarm = Swarm::new(short, 3, 7).unwrap();
                assert_eq!(swarm.env_id(), *id);
                for _ in 0..50 {
                    swarm.step(&policy).unwrap();
                }
                assert_eq!(swarm.total_steps(), 150);
                let mut packed = Vec::new();
                pack_scene(&swarm.scene(2).unwrap(), &mut packed);
                assert!(packed[0] >= 1.0, "{short} rendered no primitives");
                assert!(
                    swarm.render_fps().is_some_and(|fps| fps > 0),
                    "{short} has no rate"
                );
            }
        }
    }

    #[test]
    fn policy_settings_are_isolated_atomic_and_retained_by_reset() {
        let mut first = Swarm::new("cartpole", 1, 7).unwrap();
        let second = Swarm::new("cartpole", 1, 7).unwrap();
        let initial_observation = first.observation(0).unwrap().to_vec();
        let heuristic_defaults = first.heuristic_values().to_vec();
        let heuristic_info: serde_json::Value =
            serde_json::from_str(&first.heuristic_info()).unwrap();
        let parameter = &heuristic_info["parameters"][0];
        let low = parameter["min"].as_f64().unwrap() as f32;
        let high = parameter["max"].as_f64().unwrap() as f32;
        let mut heuristic_edit = heuristic_defaults.clone();
        heuristic_edit[0] = if heuristic_edit[0] == low { high } else { low };
        first.set_heuristic_values(&heuristic_edit).unwrap();
        assert_eq!(first.heuristic_values(), heuristic_edit);
        assert_eq!(second.heuristic_values(), heuristic_defaults);
        let heuristic_edited = first.heuristic_values().to_vec();
        let mut invalid_heuristic = heuristic_edited.clone();
        invalid_heuristic[0] = f32::NAN;
        assert!(first.set_heuristic_values(&invalid_heuristic).is_err());
        assert_eq!(first.heuristic_values(), heuristic_edited);
        assert_eq!(first.total_steps(), 0);
        assert_eq!(first.observation(0).unwrap(), initial_observation);
        first.reset().unwrap();
        assert_eq!(first.heuristic_values(), heuristic_edited);
        first.reset_heuristic().unwrap();
        assert_eq!(first.heuristic_values(), heuristic_defaults);

        let editable_defaults = first.editable_weights().to_vec();
        let editable_info: serde_json::Value =
            serde_json::from_str(&first.editable_policy_info()).unwrap();
        let low = editable_info["min"].as_f64().unwrap() as f32;
        let high = editable_info["max"].as_f64().unwrap() as f32;
        let mut editable_edit = editable_defaults.clone();
        editable_edit[0] = if editable_edit[0] == low { high } else { low };
        first.set_editable_weights(&editable_edit).unwrap();
        assert_eq!(first.editable_weights(), editable_edit);
        assert_eq!(second.editable_weights(), editable_defaults);
        let editable_edited = first.editable_weights().to_vec();
        let mut invalid_editable = editable_edited.clone();
        invalid_editable[0] = f32::INFINITY;
        assert!(first.set_editable_weights(&invalid_editable).is_err());
        assert_eq!(first.editable_weights(), editable_edited);
        first.reset().unwrap();
        assert_eq!(first.editable_weights(), editable_edited);
        first.reset_editable_policy().unwrap();
        assert_eq!(first.editable_weights(), editable_defaults);
    }

    #[test]
    fn flappy_temporal_history_is_lane_local_policy_agnostic_and_resettable() {
        use gymnasium::envs::FlappyFeaturesV1;

        let mut swarm = Swarm::new("flappy", 2, 0x51_7eed).unwrap();
        let initial = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        let mut expected = [FlappyFeaturesV1::new(), FlappyFeaturesV1::new()];

        let old_history = swarm.lanes[0].flappy_features.clone();
        let old_initialized = swarm.lanes[0].flappy_features_initialized;
        swarm.editable_scratch.clear();
        assert!(swarm.step(&Policy::Editable).is_err());
        assert_eq!(swarm.lanes[0].flappy_features, old_history);
        assert_eq!(swarm.lanes[0].flappy_features_initialized, old_initialized);
        swarm.editable_scratch = vec![0.0; swarm.editable.scratch_len()];

        swarm.step(&Policy::Random).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else {
                expected[lane].reset(&initial[lane]).unwrap();
                assert!(swarm.lanes[lane].flappy_features_initialized);
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }

        let after_random = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        let reset_before_controller = [
            swarm.lanes[0].episode_steps == 0,
            swarm.lanes[1].episode_steps == 0,
        ];
        swarm.step(&Policy::Controller).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else if reset_before_controller[lane] {
                expected[lane].reset(&after_random[lane]).unwrap();
            } else {
                expected[lane].observe(&after_random[lane]).unwrap();
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }

        swarm.reset().unwrap();
        assert!(
            swarm
                .lanes
                .iter()
                .all(|lane| !lane.flappy_features_initialized)
        );
        let reset_frames = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        swarm.step(&Policy::Random).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else {
                expected[lane].reset(&reset_frames[lane]).unwrap();
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }
    }

    #[test]
    fn flappy_controller_keeps_the_original_single_update_trajectory() {
        use gymnasium::Env;
        use gymnasium::envs::classic_control::flappy::{FlappyConfig, FlappyEnv};

        let seed = 0x51_7eed;
        let mut swarm = Swarm::new("flappy", 1, seed).unwrap();
        let mut env = FlappyEnv::new(FlappyConfig::default().with_seed(seed)).unwrap();
        let mut observation = env.reset().unwrap().observation.to_vec().unwrap();
        let config = controller::Config::new("flappy").unwrap();
        let mut memory = controller::Memory::default();
        let mut scratch = controller::Scratch::default();

        for step in 0..40 {
            assert_eq!(
                swarm.observation(0).unwrap(),
                observation,
                "state at {step}"
            );
            let mut expected_action = Vec::new();
            assert!(controller::act_configured(
                "flappy",
                &observation,
                &config,
                &mut memory,
                &mut scratch,
                &mut expected_action,
            ));
            swarm.step(&Policy::Controller).unwrap();
            let actual_action = &swarm.last_transition(0).unwrap().action;
            assert_eq!(actual_action, &expected_action, "action at {step}");
            let output = env
                .step(FlappyEnv::action(expected_action[0] as usize).unwrap())
                .unwrap();
            observation = output.observation.to_vec().unwrap();
            if output.terminated || output.truncated {
                observation = env.reset().unwrap().observation.to_vec().unwrap();
            }
            assert_eq!(
                swarm.observation(0).unwrap(),
                observation,
                "next state at {step}"
            );
        }
    }

    #[test]
    fn pretrained_policy_steps_its_shipped_environment_and_refuses_others() {
        if let Some((short, _)) = ENVIRONMENTS
            .iter()
            .find(|(short, _)| crate::pretrained::for_env(short).is_some())
        {
            let mut supported = Swarm::new(short, 3, 7).unwrap();
            for _ in 0..10 {
                supported.step(&Policy::Pretrained).unwrap();
            }
            assert_eq!(supported.total_steps(), 30);
        }

        if let Some((short, _)) = ENVIRONMENTS
            .iter()
            .find(|(short, _)| crate::pretrained::for_env(short).is_none())
        {
            let mut unsupported = Swarm::new(short, 2, 7).unwrap();
            let before = unsupported.observation(0).unwrap().to_vec();
            let error = unsupported.step(&Policy::Pretrained).unwrap_err();
            assert!(error.to_string().contains("no RL policy"));
            assert_eq!(unsupported.total_steps(), 0);
            assert_eq!(unsupported.observation(0).unwrap(), before.as_slice());
        }
    }

    #[test]
    fn pretrained_actions_map_discrete_offsets_and_box_bounds() {
        let mut discrete = [1.0];
        ActionDomain::Discrete { start: 4, n: 2 }
            .map_pretrained(&mut discrete)
            .unwrap();
        assert_eq!(discrete, [5.0]);

        let mut continuous = [-1.0, 0.0, 1.0];
        ActionDomain::Box {
            low: vec![-2.0, 1.0, 5.0],
            high: vec![2.0, 3.0, 9.0],
        }
        .map_pretrained(&mut continuous)
        .unwrap();
        assert_eq!(continuous, [-2.0, 2.0, 9.0]);
    }

    #[test]
    fn resident_action_validation_reuses_its_output_buffer() {
        let discrete = ActionDomain::Discrete { start: 0, n: 2 };
        let mut validated = Vec::with_capacity(4);
        let allocation = validated.as_ptr();
        fill_resident_actions(&discrete, &[0.0, 0.5, 1.0, 0.25], &mut validated).unwrap();
        assert_eq!(validated, [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(validated.as_ptr(), allocation);
        assert_eq!(validated.capacity(), 4);

        let error = fill_resident_actions(&discrete, &[0.0, 2.0], &mut validated).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Value error: discrete action must be an integer in 0..2, got 2"
        );
        assert_eq!(validated, [] as [f32; 0]);
        assert_eq!(validated.as_ptr(), allocation);
        fill_resident_actions(&discrete, &[1.0], &mut validated).unwrap();
        assert_eq!(validated, [1.0]);
        assert_eq!(validated.as_ptr(), allocation);

        let continuous = ActionDomain::Box {
            low: vec![-1.0, 2.0],
            high: vec![1.0, 4.0],
        };
        fill_resident_actions(&continuous, &[-2.0, 3.0, 0.5, 5.0], &mut validated).unwrap();
        assert_eq!(validated, [-1.0, 3.0, 0.5, 4.0]);
        assert_eq!(validated.as_ptr(), allocation);
        let error =
            fill_resident_actions(&continuous, &[f32::NAN, 3.0], &mut validated).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Value error: box action must be finite, got NaN"
        );
        assert_eq!(validated, [] as [f32; 0]);
        assert_eq!(validated.as_ptr(), allocation);
    }

    #[test]
    fn manual_actions_are_checked_before_any_lane_moves() {
        let mut swarm = Swarm::new("pointmass", 2, 1).unwrap();
        let before = swarm.observation(0).unwrap().to_vec();
        assert!(swarm.step(&Policy::Manual(vec![0.5])).is_err());
        assert_eq!(swarm.observation(0).unwrap(), before.as_slice());
        assert_eq!(swarm.total_steps(), 0);
        swarm.step(&Policy::Manual(vec![0.5, -0.5])).unwrap();
        assert_eq!(swarm.total_steps(), 2);
    }

    #[test]
    fn lane_counts_outside_the_budget_are_refused() {
        assert!(Swarm::new("cartpole", 0, 0).is_err());
        assert!(Swarm::new("cartpole", MAX_LANES + 1, 0).is_err());
        for env in ["lander", "landercontinuous", "reacher", "pusher"] {
            assert!(Swarm::new(env, RAPIER_MAX_LANES + 1, 0).is_err(), "{env}");
            assert_eq!(max_lanes(env).unwrap(), RAPIER_MAX_LANES, "{env}");
        }
        assert!(Swarm::new("no_such_env", 1, 0).is_err());
        assert_eq!(max_lanes("taxi").unwrap(), MAX_LANES);
    }

    #[test]
    fn all_rows_accept_valid_manual_steps_and_refuse_invalid_actions_atomically() {
        for (short, _) in ENVIRONMENTS {
            let mut swarm = Swarm::new(short, 2, 31).unwrap();
            let action = if swarm.discrete_actions() > 0 {
                vec![0.0]
            } else {
                swarm
                    .action_bounds()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bounds| f32::midpoint(bounds[0], bounds[1]))
                    .collect()
            };
            let before = (0..2)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect::<Vec<_>>();
            let invalid = if swarm.discrete_actions() > 0 {
                vec![f32::NAN]
            } else {
                let mut invalid = action.clone();
                invalid[0] = swarm.action_bounds()[1] + 1.0;
                invalid
            };
            assert!(swarm.step(&Policy::Manual(invalid)).is_err(), "{short}");
            assert_eq!(swarm.total_steps(), 0, "{short}");
            for (lane, before) in before.iter().enumerate() {
                assert_eq!(swarm.observation(lane).unwrap(), before, "{short}");
            }
            swarm
                .step(&Policy::Manual(action))
                .unwrap_or_else(|error| panic!("{short} rejected a valid manual action: {error}"));
            assert_eq!(swarm.total_steps(), 2, "{short}");
            assert!(swarm.last_transition(0).is_some(), "{short}");
            assert!(swarm.last_transition(1).is_some(), "{short}");
            assert!(swarm.scene(0).is_ok(), "{short}");
            swarm.reset().unwrap();
            assert_eq!(swarm.total_steps(), 0, "{short}");
            assert!(swarm.last_transition(0).is_none(), "{short}");
        }
    }

    #[test]
    fn default_randomization_works_for_every_row_at_ui_lane_counts() {
        for (short, _) in ENVIRONMENTS {
            for lanes in [1, 7] {
                for (spread, roll) in [(0.5, 3), (1.0, 29)] {
                    let mut swarm = Swarm::new(short, lanes, 41).unwrap();
                    swarm.randomize(spread, roll).unwrap_or_else(|error| {
                        panic!("{short} randomize spread={spread}, lanes={lanes}: {error}")
                    });
                    assert_eq!(swarm.lanes(), lanes, "{short}");
                    for lane in 0..lanes {
                        assert!(swarm.observation(lane).is_some(), "{short} lane {lane}");
                    }
                }
            }
        }
    }

    #[test]
    fn rapier_lane_ceiling_is_admitted_without_a_throughput_claim() {
        let swarm = Swarm::new("lander", RAPIER_MAX_LANES, 101).unwrap();
        assert_eq!(swarm.lanes(), RAPIER_MAX_LANES);
        assert!(swarm.observation(RAPIER_MAX_LANES - 1).is_some());
    }

    #[test]
    fn rapier_scalar_fallback_matches_catalog_same_step_traces_and_truncates() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let lanes = 2;
        let seeds = (0..lanes)
            .map(|lane| Some(73 + lane as u64))
            .collect::<Vec<_>>();
        let mut direct = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new("rs/physics/reacher", lanes)
                    .with_worker_seeds(seeds.clone())
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )
            .unwrap();
        let initial = direct.reset(gymnasium::VectorResetOptions::new()).unwrap();
        let mut swarm = Swarm::new("reacher", lanes, 73).unwrap();
        assert_eq!(
            initial.observations.to_vec().unwrap(),
            (0..lanes)
                .flat_map(|lane| swarm.observation(lane).unwrap().iter().copied())
                .collect::<Vec<_>>()
        );

        let actions = vec![0.0; lanes * 2];
        let mut saw_same_step_reset = false;
        let mut saw_registered_truncation = false;
        for _ in 0..205 {
            let input = ContinuousAction::from_shape_vec(&[lanes, 2][..], actions.clone()).unwrap();
            let output = direct.step(input).unwrap();
            swarm.step(&Policy::Manual(vec![0.0, 0.0])).unwrap();
            let observed = output.observations.to_vec().unwrap();
            for lane in 0..lanes {
                let transition = swarm.last_transition(lane).unwrap();
                assert_eq!(transition.reward, output.rewards[lane]);
                assert_eq!(transition.terminated, output.terminations[lane]);
                assert_eq!(transition.truncated, output.truncations[lane]);
                let start = lane * 14;
                assert_eq!(
                    swarm.observation(lane).unwrap(),
                    &observed[start..start + 14]
                );
                if output.final_observation_mask[lane] {
                    saw_same_step_reset = true;
                    assert!(transition.terminated || transition.truncated);
                    saw_registered_truncation |= transition.truncated;
                    let terminal = output
                        .final_observations
                        .as_ref()
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    assert_ne!(&observed[start..start + 14], &terminal[start..start + 14]);
                }
            }
        }
        assert!(
            saw_same_step_reset,
            "registered Reacher limit did not truncate"
        );
        assert!(saw_registered_truncation, "Reacher did not truncate");

        let mut pusher = Swarm::new("pusher", 1, 5).unwrap();
        let mut pusher_truncated = false;
        for _ in 0..900 {
            pusher.step(&Policy::Manual(vec![0.0, 0.0])).unwrap();
            if pusher.last_transition(0).is_some_and(|step| step.truncated) {
                pusher_truncated = true;
                break;
            }
        }
        assert!(pusher_truncated);
    }

    #[test]
    fn rapier_discrete_scalar_fallback_retains_terminal_signal_and_same_step_reset() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut direct = catalog
            .make_discrete_vector(
                NativeVectorEnvConfig::new("rs/physics/lander", 1)
                    .with_worker_seeds(vec![Some(31)])
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )
            .unwrap();
        direct.reset(gymnasium::VectorResetOptions::new()).unwrap();
        let mut swarm = Swarm::new("lander", 1, 31).unwrap();
        let mut saw_terminal_reset = false;
        for _ in 0..100 {
            let input = DiscreteAction::from_shape_vec(&[1, 1][..], vec![0]).unwrap();
            let output = direct.step(input).unwrap();
            swarm.step(&Policy::Manual(vec![0.0])).unwrap();
            let transition = swarm.last_transition(0).unwrap();
            assert_eq!(transition.reward, output.rewards[0]);
            assert_eq!(transition.terminated, output.terminations[0]);
            assert_eq!(transition.truncated, output.truncations[0]);
            assert_eq!(
                swarm.observation(0).unwrap(),
                output.observations.to_vec().unwrap().as_slice()
            );
            if output.final_observation_mask[0] {
                assert!(transition.terminated);
                assert!(!transition.truncated, "Lander terminated at its limit");
                let terminal = output
                    .final_observations
                    .as_ref()
                    .unwrap()
                    .to_vec()
                    .unwrap();
                assert_ne!(swarm.observation(0).unwrap(), &terminal);
                saw_terminal_reset = true;
                break;
            }
        }
        assert!(saw_terminal_reset, "zero-control Lander did not terminate");
    }

    #[test]
    fn rapier_fallback_reseeds_after_parameter_writes_and_refused_writes_are_atomic() {
        for short in ["lander", "landercontinuous", "reacher", "pusher"] {
            let mut swarm = Swarm::new(short, 2, 19).unwrap();
            let field = swarm.schema().searchable_fields().next().unwrap();
            let value = f64::midpoint(field.default_range.0, field.default_range.1);
            swarm.set_param(field.name, value).unwrap();
            let written_observations = (0..2)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect::<Vec<_>>();
            let params_before = (0..2)
                .map(|lane| swarm.param(lane, field.name).unwrap())
                .collect::<Vec<_>>();
            assert!(swarm.set_param(field.name, f64::NAN).is_err(), "{short}");
            assert_eq!(swarm.total_steps(), 0, "{short}");
            for (lane, previous) in params_before.iter().enumerate() {
                assert_eq!(swarm.param(lane, field.name).unwrap(), *previous);
            }

            let mut replay = Swarm::new(short, 2, 19).unwrap();
            replay.set_param(field.name, value).unwrap();
            assert_eq!(
                (0..2)
                    .map(|lane| replay.observation(lane).unwrap().to_vec())
                    .collect::<Vec<_>>(),
                written_observations,
                "{short} reset after parameter write"
            );

            swarm.step(&Policy::Random).unwrap();
            replay.step(&Policy::Random).unwrap();
            for lane in 0..2 {
                assert_eq!(
                    swarm.last_transition(lane),
                    replay.last_transition(lane),
                    "{short}"
                );
                assert_eq!(swarm.observation(lane), replay.observation(lane), "{short}");
            }
        }
    }

    #[test]
    fn rapier_fresh_rebuild_preserves_sequential_and_randomized_parameters() {
        for short in ["lander", "landercontinuous", "reacher", "pusher"] {
            let mut swarm = Swarm::new(short, 3, 53).unwrap();
            let fields: Vec<_> = swarm.schema().searchable_fields().collect();
            assert!(fields.len() >= 2, "{short}");
            let first = fields[0];
            let second = fields[1];
            let first_value = f64::midpoint(first.default_range.0, first.default_range.1);
            let second_value = f64::midpoint(second.default_range.0, second.default_range.1);
            swarm.set_param(first.name, first_value).unwrap();
            swarm.set_param(second.name, second_value).unwrap();
            for lane in 0..swarm.lanes() {
                assert_eq!(swarm.param(lane, first.name), Some(first_value), "{short}");
                assert_eq!(
                    swarm.param(lane, second.name),
                    Some(second_value),
                    "{short}"
                );
            }

            swarm.randomize(0.7, 91).unwrap();
            let overridden = fields[0];
            let kept: Vec<Vec<f64>> = (0..swarm.lanes())
                .map(|lane| {
                    fields
                        .iter()
                        .map(|field| swarm.param(lane, field.name).unwrap())
                        .collect()
                })
                .collect();
            swarm
                .set_param(overridden.name, overridden.default)
                .unwrap();
            for (lane, lane_kept) in kept.iter().enumerate() {
                for (index, field) in fields.iter().enumerate() {
                    let expected = if field.name == overridden.name {
                        overridden.default
                    } else {
                        lane_kept[index]
                    };
                    assert_eq!(swarm.param(lane, field.name), Some(expected), "{short}");
                }
            }

            swarm.reset().unwrap();
            let mut replay = Swarm::new(short, 3, 53).unwrap();
            replay.randomize(0.7, 91).unwrap();
            replay
                .set_param(overridden.name, overridden.default)
                .unwrap();
            replay.reset().unwrap();
            for lane in 0..swarm.lanes() {
                assert_eq!(swarm.observation(lane), replay.observation(lane), "{short}");
            }
        }
    }

    #[test]
    fn parameter_writes_reach_every_lane_and_randomize_stays_in_range() {
        let mut swarm = Swarm::new("cartpole", 4, 3).unwrap();
        swarm.set_param("length", 0.9).unwrap();
        for lane in 0..4 {
            assert_eq!(swarm.param(lane, "length"), Some(0.9));
        }
        swarm.randomize(1.0, 0).unwrap();
        let field = swarm
            .schema()
            .fields()
            .iter()
            .find(|field| field.name == "length")
            .unwrap();
        for lane in 0..4 {
            let value = swarm.param(lane, "length").unwrap();
            assert!((field.default_range.0..=field.default_range.1).contains(&value));
        }
        swarm.randomize(0.0, 5).unwrap();
        assert_eq!(swarm.param(0, "length"), Some(field.default));
        assert!(swarm.set_param("no_such_param", 1.0).is_err());
    }

    #[test]
    fn randomize_rolls_are_reproducible_and_distinct() {
        let lengths = |swarm: &Swarm| -> Vec<f64> {
            (0..4)
                .map(|lane| swarm.param(lane, "length").unwrap())
                .collect()
        };
        let mut a = Swarm::new("cartpole", 4, 11).unwrap();
        let mut b = Swarm::new("cartpole", 4, 11).unwrap();
        a.randomize(1.0, 3).unwrap();
        b.randomize(1.0, 1).unwrap();
        assert_ne!(lengths(&a), lengths(&b));
        b.randomize(1.0, 3).unwrap();
        assert_eq!(lengths(&a), lengths(&b));
        // Stepping with random actions does not disturb later parameter draws.
        for _ in 0..10 {
            a.step(&Policy::Random).unwrap();
        }
        let before = lengths(&a);
        a.randomize(1.0, 3).unwrap();
        assert_eq!(lengths(&a), before);
    }

    #[test]
    fn sweep_lays_out_a_grid_and_tracks_lane_statistics() {
        let mut swarm = Swarm::new("mountaincar", 16, 5).unwrap();
        swarm.randomize(1.0, 2).unwrap();
        let x = SweepAxis {
            name: "force",
            low: 0.0005,
            high: 0.005,
        };
        let y = SweepAxis {
            name: "gravity",
            low: 0.001,
            high: 0.005,
        };
        assert_eq!(swarm.sweep(&x, &y, 4).unwrap(), 4);
        // `force` is log-scale: cell centres are geometric; `gravity` is linear.
        let force = |lane| swarm.param(lane, "force").unwrap();
        let gravity = |lane| swarm.param(lane, "gravity").unwrap();
        let ratio = (0.005_f64 / 0.0005).powf(1.0 / 4.0);
        assert!((force(0) - 0.0005 * ratio.sqrt()).abs() < 1e-12);
        assert!((force(1) / force(0) - ratio).abs() < 1e-9);
        assert_eq!(force(4).to_bits(), force(0).to_bits());
        assert!((gravity(0) - 0.0015).abs() < 1e-12);
        assert!((gravity(15) - 0.0045).abs() < 1e-12);
        assert_eq!(gravity(3).to_bits(), gravity(0).to_bits());
        // Fields off the axes return to their defaults.
        let goal = swarm
            .schema()
            .fields()
            .iter()
            .find(|field| field.name == "goal_position")
            .unwrap()
            .default;
        assert!((0..16).all(|lane| swarm.param(lane, "goal_position") == Some(goal)));

        assert!(swarm.lane_mean_returns().all(|mean| mean.is_none()));
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        for _ in 0..limit {
            swarm.step(&Policy::Controller).unwrap();
        }
        assert!(swarm.lane_episodes().all(|episodes| episodes >= 1));
        let means: Vec<f32> = swarm.lane_mean_returns().map(Option::unwrap).collect();
        assert!(means.iter().all(|mean| (-200.0..0.0).contains(mean)));
        // Strong engine, weak gravity escapes faster than weak engine, strong gravity.
        assert!(means[3] > means[12], "{means:?}");
        swarm.reset().unwrap();
        assert!(swarm.lane_episodes().all(|episodes| episodes == 0));
    }

    #[test]
    fn sweep_refuses_bad_axes() {
        let mut square = Swarm::new("pendulum", 4, 0).unwrap();
        let axis = |name, low, high| SweepAxis { name, low, high };
        let mass = axis("mass", 0.5, 2.0);
        assert!(square.sweep(&mass, &mass, 2).is_err());
        assert!(square.sweep(&mass, &axis("no_such", 0.0, 1.0), 2).is_err());
        assert!(square.sweep(&mass, &axis("length", 2.0, 1.0), 2).is_err());
        assert!(
            square.sweep(&mass, &axis("length", 0.0, 1.0), 2).is_err(),
            "log axis at zero"
        );
        assert!(
            square
                .sweep(&mass, &axis("length", 0.5, f64::NAN), 2)
                .is_err()
        );
        assert!(square.sweep(&mass, &axis("gravity", 5.0, 15.0), 2).is_ok());
        let gravity = axis("gravity", 5.0, 15.0);
        let mut oblong = Swarm::new("pendulum", 6, 0).unwrap();
        assert!(
            oblong.sweep(&mass, &gravity, 4).is_err(),
            "6 lanes in 4 columns"
        );
        assert!(oblong.sweep(&mass, &gravity, 0).is_err(), "no columns");
        assert_eq!(oblong.sweep(&mass, &gravity, 3).unwrap(), 2);
        let mut cartpole = Swarm::new("cartpole", 4, 0).unwrap();
        let length = axis("length", 0.25, 1.0);
        assert!(
            cartpole
                .sweep(&length, &axis("sutton_barto_reward", 0.0, 1.0), 2)
                .is_err(),
            "bool fields are not sweepable"
        );
    }

    #[test]
    fn sweep_takes_unequal_axis_resolutions() {
        let mut swarm = Swarm::new("pendulum", 8, 0).unwrap();
        let mass = SweepAxis {
            name: "mass",
            low: 0.5,
            high: 2.0,
        };
        let gravity = SweepAxis {
            name: "gravity",
            low: 4.0,
            high: 12.0,
        };
        // Four mass cells across, two gravity cells down.
        assert_eq!(swarm.sweep(&mass, &gravity, 4).unwrap(), 2);
        let gravity_of = |lane| swarm.param(lane, "gravity").unwrap();
        assert!((gravity_of(0) - 6.0).abs() < 1e-12);
        assert!((gravity_of(3) - 6.0).abs() < 1e-12);
        assert!((gravity_of(4) - 10.0).abs() < 1e-12);
        let masses: Vec<f64> = (0..4)
            .map(|lane| swarm.param(lane, "mass").unwrap())
            .collect();
        assert!(
            masses.windows(2).all(|pair| pair[0] < pair[1]),
            "{masses:?}"
        );
        assert_eq!(
            swarm.param(5, "mass").unwrap().to_bits(),
            masses[1].to_bits()
        );
        // One column is a single vertical strip.
        assert_eq!(swarm.sweep(&mass, &gravity, 1).unwrap(), 8);
        assert!((0..8).all(|lane| swarm.param(lane, "mass") == swarm.param(0, "mass")));
    }

    #[test]
    fn last_transition_reports_each_lanes_step_through_its_reset() {
        let mut swarm = Swarm::new("cartpole", 2, 4).unwrap();
        assert!(swarm.last_transition(0).is_none());
        swarm.step(&Policy::Manual(vec![1.0])).unwrap();
        let first = swarm.last_transition(0).unwrap().clone();
        assert_eq!(first.action, vec![1.0]);
        assert_eq!(first.reward.to_bits(), 1.0_f32.to_bits());
        assert_eq!(first.episode_step, 1);
        assert!(!first.terminated && !first.truncated);
        // Pushing one way until the pole falls ends the episode; the transition still says so
        // after the lane has reset.
        let mut steps = 1;
        while !swarm.last_transition(0).unwrap().terminated {
            swarm.step(&Policy::Manual(vec![1.0])).unwrap();
            steps += 1;
            assert!(steps < 500, "the pole never fell");
        }
        let fell = swarm.last_transition(0).unwrap();
        assert_eq!(fell.episode_step, steps);
        assert!(swarm.fresh(0).unwrap(), "the lane reset after terminating");
        swarm.step(&Policy::Manual(vec![0.0])).unwrap();
        assert_eq!(swarm.last_transition(0).unwrap().episode_step, 1);
        assert!(swarm.last_transition(2).is_none());
        swarm.reset().unwrap();
        assert!(swarm.last_transition(0).is_none());
    }

    #[test]
    fn lanes_are_fresh_until_their_episode_takes_a_step() {
        let mut swarm = Swarm::new("mountaincar", 4, 3).unwrap();
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(true)));
        swarm.step(&Policy::Random).unwrap();
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(false)));
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        for _ in 1..limit {
            swarm.step(&Policy::Random).unwrap();
        }
        // Random actions never reach MountainCar's flag, so every lane truncates on this step.
        assert_eq!(swarm.episodes(), 4);
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(true)));
        assert_eq!(swarm.fresh(4), None);
    }

    /// Mean completed return over 16 default Flappy lanes in `steps` controller steps, with
    /// `interrupt` applied every 40 steps.
    fn flappy_mean_with(steps: usize, interrupt: impl Fn(&mut Swarm)) -> f32 {
        let mut swarm = Swarm::new("flappy", 16, 9).unwrap();
        for step in 1..=steps {
            if step % 40 == 0 {
                interrupt(&mut swarm);
            } else {
                swarm.step(&Policy::Controller).unwrap();
            }
        }
        let means: Vec<f32> = swarm.lane_mean_returns().flatten().collect();
        assert!(!means.is_empty(), "no Flappy episode finished");
        means.iter().sum::<f32>() / means.len() as f32
    }

    #[test]
    fn the_flappy_controller_takes_over_mid_episode() {
        // A step another policy chooses reaches the controller's memory: handing it the very
        // action the controller would have chosen leaves the trajectory unchanged. A manual
        // action covers every lane, so each seed runs alone.
        for seed in 9..25 {
            let mut plain = Swarm::new("flappy", 1, seed).unwrap();
            let mut handed = Swarm::new("flappy", 1, seed).unwrap();
            for step in 1..=1500 {
                plain.step(&Policy::Controller).unwrap();
                if step % 40 == 0 {
                    let lane = &handed.lanes[0];
                    let mut memory = lane.memory.clone();
                    let mut flap = Vec::new();
                    let scratch = &mut controller::Scratch::default();
                    assert!(controller::act(
                        "flappy",
                        handed.observation(0).unwrap(),
                        &mut memory,
                        scratch,
                        &mut flap
                    ));
                    handed.step(&Policy::Manual(flap)).unwrap();
                } else {
                    handed.step(&Policy::Controller).unwrap();
                }
                assert_eq!(plain.observation(0), handed.observation(0), "seed {seed}");
            }
        }
        // A real disturbance costs some episodes, but the fit survives it. Without that memory,
        // these score about 120 and 80.
        let mean = flappy_mean_with(2000, |swarm| {
            swarm.step(&Policy::Manual(vec![0.0])).unwrap();
        });
        assert!(mean > 200.0, "mean {mean} after manual steps");
        let mean = flappy_mean_with(2000, |swarm| {
            swarm.step(&Policy::Random).unwrap();
        });
        assert!(mean > 150.0, "mean {mean} after random steps");
    }

    #[test]
    fn a_refused_write_leaves_every_lane_as_it_was() {
        let span = |swarm: &Swarm| -> Vec<f64> {
            (0..swarm.lanes())
                .map(|lane| swarm.param(lane, "gap_draw_span").unwrap())
                .collect()
        };
        let mut swarm = Swarm::new("flappy", 16, 2).unwrap();
        swarm.randomize(1.0, 0).unwrap();
        let before = span(&swarm);
        // With gap_draw_low drawn from 2-4, a span of 12.25 fits some lanes and not others; the
        // first lane accepts it, so the refusal comes after a write that must be rolled back.
        let fits = |lane: usize| swarm.param(lane, "gap_draw_low").unwrap() + 12.25 <= 16.0;
        assert!(fits(0) && !(0..swarm.lanes()).all(fits));
        assert!(swarm.set_param("gap_draw_span", 12.25).is_err());
        assert_eq!(span(&swarm), before);

        // A sweep whose late cells are refused changes no lane and resets nothing.
        for _ in 0..600 {
            swarm.step(&Policy::Controller).unwrap();
        }
        let (episodes, means): (Vec<u32>, Vec<Option<f32>>) = (
            swarm.lane_episodes().collect(),
            swarm.lane_mean_returns().collect(),
        );
        let low = SweepAxis {
            name: "gap_draw_low",
            low: 2.0,
            high: 8.0,
        };
        let wide = SweepAxis {
            name: "gap_draw_span",
            low: 6.0,
            high: 12.0,
        };
        assert!(swarm.sweep(&low, &wide, 4).is_err());
        assert_eq!(span(&swarm), before);
        assert_eq!(swarm.lane_episodes().collect::<Vec<_>>(), episodes);
        assert_eq!(swarm.lane_mean_returns().collect::<Vec<_>>(), means);
        assert!(swarm.total_steps() > 0);

        // An accepted write clears the returns, which describe the old parameters.
        swarm.set_param("gravity", 0.6).unwrap();
        assert!(swarm.lane_episodes().all(|episodes| episodes == 0));
        assert_eq!(swarm.recent_returns().len(), 0);
    }

    #[test]
    fn writes_resolve_aliases_and_skip_episodes_that_straddle_them() {
        let mut flappy = Swarm::new("flappy", 4, 3).unwrap();
        flappy.set_param("g", 0.75).unwrap();
        assert!((0..4).all(|lane| flappy.param(lane, "gravity") == Some(0.75)));

        let mut swarm = Swarm::new("cartpole", 1, 0).unwrap();
        swarm.step(&Policy::Random).unwrap();
        swarm.set_param("gravity", 9.0).unwrap();
        // The episode in flight began under the old gravity: it ends unrecorded.
        while swarm.episodes() == 0 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.recent_returns().len(), 0);
        assert_eq!(swarm.lane_episodes().next(), Some(0));
        while swarm.episodes() == 1 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.recent_returns().len(), 1);
        assert_eq!(swarm.lane_episodes().next(), Some(1));
    }

    #[test]
    fn clearing_policy_returns_preserves_host_and_scalar_trajectories() {
        for env in ["cartpole", "reacher", "flappy"] {
            let policy = if env == "flappy" {
                Policy::Controller
            } else {
                Policy::Random
            };
            let mut cleared = Swarm::new(env, 2, 91).unwrap();
            let mut control = Swarm::new(env, 2, 91).unwrap();
            for _ in 0..7 {
                cleared.step(&policy).unwrap();
                control.step(&policy).unwrap();
            }
            let observations = (0..2)
                .map(|lane| cleared.observation(lane).unwrap().to_vec())
                .collect::<Vec<_>>();
            let returns = (0..2)
                .map(|lane| cleared.episode_return(lane).unwrap())
                .collect::<Vec<_>>();
            let last = (0..2)
                .map(|lane| cleared.last_transition(lane).unwrap().clone())
                .collect::<Vec<_>>();
            let (total_steps, episodes) = (cleared.total_steps(), cleared.episodes());

            cleared.clear_policy_returns().unwrap();
            cleared.clear_policy_returns().unwrap();
            assert_eq!(cleared.total_steps(), total_steps);
            assert_eq!(cleared.episodes(), episodes);
            assert_eq!(cleared.recent_returns().len(), 0);
            assert!(cleared.lane_episodes().all(|count| count == 0));
            assert!(cleared.lane_mean_returns().all(|mean| mean.is_none()));
            for lane in 0..2 {
                assert_eq!(
                    cleared.observation(lane).unwrap(),
                    observations[lane].as_slice()
                );
                assert_eq!(cleared.episode_return(lane), Some(returns[lane]));
                assert_eq!(cleared.last_transition(lane), Some(&last[lane]));
                assert!(cleared.lanes[lane].straddles_write);
            }

            for _ in 0..200 {
                cleared.step(&policy).unwrap();
                control.step(&policy).unwrap();
                assert_eq!(cleared.total_steps(), control.total_steps(), "{env}");
                assert_eq!(cleared.episodes(), control.episodes(), "{env}");
                for lane in 0..2 {
                    assert_eq!(
                        cleared.observation(lane),
                        control.observation(lane),
                        "{env}, lane {lane}"
                    );
                    assert_eq!(
                        cleared.last_transition(lane),
                        control.last_transition(lane),
                        "{env}, lane {lane}"
                    );
                    assert_eq!(
                        cleared.episode_return(lane),
                        control.episode_return(lane),
                        "{env}, lane {lane}"
                    );
                }
            }
        }
    }

    #[test]
    fn pusher_editable_clone_matches_the_immutable_actor() {
        let mut shipped = Swarm::new("pusher", 1, 73).unwrap();
        let mut editable = Swarm::new("pusher", 1, 73).unwrap();
        // The editable SAC actor retains the two mean outputs; the shipped actor also
        // stores two log-standard-deviation outputs that inference does not use.
        assert_eq!(editable.editable_weights().len(), 10 * 32 + 32 + 32 * 2 + 2);
        for step in 0..64 {
            shipped.step(&Policy::Pretrained).unwrap();
            editable.step(&Policy::Editable).unwrap();
            assert_eq!(
                editable.last_transition(0).unwrap(),
                shipped.last_transition(0).unwrap(),
                "transition {step}"
            );
            assert_eq!(
                editable.observation(0),
                shipped.observation(0),
                "observation {step}"
            );
        }
    }

    #[test]
    fn clearing_policy_returns_skips_mixed_episode_then_records_next_whole_episode() {
        let mut swarm = Swarm::new("mountaincar", 1, 37).unwrap();
        for _ in 0..25 {
            swarm.step(&Policy::Random).unwrap();
        }
        let lifetime_steps = swarm.total_steps();
        swarm.clear_policy_returns().unwrap();
        assert_eq!(swarm.lanes[0].episode_steps, 25);
        assert!(swarm.lanes[0].straddles_write);

        while swarm.episodes() == 0 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.total_steps(), lifetime_steps + 175);
        assert_eq!(swarm.recent_returns().len(), 0);
        assert_eq!(swarm.lane_episodes().next(), Some(0));

        for _ in 0..200 {
            swarm.step(&Policy::Random).unwrap();
        }
        assert_eq!(swarm.episodes(), 2);
        assert_eq!(swarm.recent_returns().len(), 1);
        assert_eq!(swarm.lane_episodes().next(), Some(1));
    }

    #[test]
    fn clearing_policy_returns_keeps_fresh_and_ended_lanes_eligible() {
        let mut fresh = Swarm::new("mountaincar", 2, 41).unwrap();
        fresh.clear_policy_returns().unwrap();
        assert!((0..2).all(|lane| !fresh.lanes[lane].straddles_write));
        for _ in 0..200 {
            fresh.step(&Policy::Random).unwrap();
        }
        assert_eq!(fresh.episodes(), 2);
        assert_eq!(fresh.lane_episodes().collect::<Vec<_>>(), [1, 1]);
        assert_eq!(fresh.recent_returns().len(), 2);

        // A lane that has just ended has already begun a fresh episode for bookkeeping.
        let mut ended = Swarm::new("mountaincar", 1, 43).unwrap();
        for _ in 0..200 {
            ended.step(&Policy::Random).unwrap();
        }
        assert_eq!(ended.episodes(), 1);
        assert_eq!(ended.lane_episodes().next(), Some(1));
        assert_eq!(ended.recent_returns().len(), 1);
        assert_eq!(ended.lanes[0].episode_steps, 0);
        assert!(ended.fresh(0).unwrap());
        ended.clear_policy_returns().unwrap();
        assert_eq!(ended.episodes(), 1);
        assert_eq!(ended.lane_episodes().next(), Some(0));
        assert_eq!(ended.recent_returns().len(), 0);
        assert!(!ended.lanes[0].straddles_write);
        for _ in 0..200 {
            ended.step(&Policy::Random).unwrap();
        }
        assert_eq!(ended.episodes(), 2);
        assert_eq!(ended.lane_episodes().next(), Some(1));
        assert_eq!(ended.recent_returns().len(), 1);
    }

    #[test]
    fn parameter_values_are_refused_rather_than_converted() {
        let mut swarm = Swarm::new("cartpole", 2, 0).unwrap();
        for bad in [f64::NAN, 0.5, 2.0, f64::INFINITY] {
            assert!(
                swarm.set_param("sutton_barto_reward", bad).is_err(),
                "{bad}"
            );
        }
        assert!(swarm.set_param("length", f64::NAN).is_err());
        swarm.set_param("sutton_barto_reward", 1.0).unwrap();
        assert_eq!(swarm.param(1, "sutton_barto_reward"), Some(1.0));
    }

    #[test]
    fn lanes_draw_random_actions_from_their_own_streams() {
        // Lane 1 of a swarm seeded 4 is seeded 5, so it replays a lone lane seeded 5 only if no
        // other lane's draws reach its stream.
        let mut pair = Swarm::new("pointmass", 2, 4).unwrap();
        let mut alone = Swarm::new("pointmass", 1, 5).unwrap();
        for _ in 0..20 {
            pair.step(&Policy::Random).unwrap();
            alone.step(&Policy::Random).unwrap();
            assert_eq!(pair.observation(1), alone.observation(0));
        }
        assert_ne!(pair.observation(0), pair.observation(1));
    }

    #[test]
    fn a_reset_swarm_replays_a_new_one() {
        for (short, _) in ENVIRONMENTS {
            let mut used = Swarm::new(short, 3, 8).unwrap();
            for _ in 0..30 {
                used.step(&Policy::Random).unwrap();
            }
            used.reset().unwrap();
            let mut fresh = Swarm::new(short, 3, 8).unwrap();
            for _ in 0..30 {
                for lane in 0..3 {
                    assert_eq!(used.observation(lane), fresh.observation(lane), "{short}");
                }
                used.step(&Policy::Random).unwrap();
                fresh.step(&Policy::Random).unwrap();
            }
        }
    }

    /// Worst and average per-lane mean return once every lane has finished an episode, so each
    /// lane counts once and none hides behind a faster one.
    fn lane_returns(short: &str, policy: &Policy) -> (f32, f32) {
        let mut swarm = Swarm::new(short, 8, 11).unwrap();
        for _ in 0..10_000 {
            if swarm.lane_episodes().all(|done| done > 0) {
                break;
            }
            swarm.step(policy).unwrap();
        }
        let lanes: Vec<f32> = swarm
            .lane_mean_returns()
            .map(|mean| mean.expect("every lane finishes an episode"))
            .collect();
        let worst = lanes.iter().copied().fold(f32::INFINITY, f32::min);
        (worst, lanes.iter().sum::<f32>() / lanes.len() as f32)
    }

    #[test]
    fn the_flappy_controller_fits_randomized_physics() {
        // Under the lab's full randomization many worlds are hard or impossible, so the bar is a
        // margin over random play rather than the episode limit. Each world counts once: a
        // world that ends episodes fast would otherwise dominate the recent returns. Two
        // episode limits give every lane at least two episodes.
        let mean = |policy: &Policy| {
            let mut swarm = Swarm::new("flappy", 64, 5).unwrap();
            swarm.randomize(1.0, 0).unwrap();
            for _ in 0..1000 {
                swarm.step(policy).unwrap();
            }
            let lanes: Vec<f32> = swarm.lane_mean_returns().map(Option::unwrap).collect();
            lanes.iter().sum::<f32>() / lanes.len() as f32
        };
        let (controlled, random) = (mean(&Policy::Controller), mean(&Policy::Random));
        println!("flappy, randomized: controller {controlled:.1}, random {random:.1}");
        assert!(
            controlled > 5.0 * random,
            "{controlled} <= 5 x random {random}"
        );
    }

    #[test]
    fn controllers_beat_random_and_reach_their_goals() {
        // Minimum mean return of every lane. Episode-limit returns are CartPole and Flappy 500,
        // MountainCar -200 and Acrobot -500, so beating those bounds means every lane reached the
        // goal.
        for (short, minimum) in [
            ("cartpole", 475.0),
            ("mountaincar", -200.0),
            ("acrobot", -500.0),
            ("pendulum", -400.0),
            ("flappy", 400.0),
            ("pointmass", f32::NEG_INFINITY),
        ] {
            let (worst, controlled) = lane_returns(short, &Policy::Controller);
            let (_, random) = lane_returns(short, &Policy::Random);
            println!(
                "{short}: controller {controlled:.1} (worst lane {worst:.1}), random {random:.1}"
            );
            assert!(worst > minimum, "{short}: worst lane {worst} <= {minimum}");
            assert!(
                controlled > random,
                "{short}: {controlled} <= random {random}"
            );
        }
    }

    #[test]
    fn a_refused_manual_action_moves_no_lane() {
        for (short, bad) in [
            ("flappy", vec![2.0]),
            ("flappy", vec![f32::NAN]),
            ("flappy", vec![0.5]),
            ("cartpole", vec![-1.0]),
            ("pendulum", vec![5.0]),
            ("pendulum", vec![f32::INFINITY]),
            ("pointmass", vec![0.0]),
        ] {
            let mut swarm = Swarm::new(short, 3, 4).unwrap();
            let before: Vec<Vec<f32>> = (0..3)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect();
            assert!(
                swarm.step(&Policy::Manual(bad.clone())).is_err(),
                "{short} {bad:?}"
            );
            assert_eq!(swarm.total_steps(), 0, "{short} {bad:?}");
            for (lane, before) in before.iter().enumerate() {
                assert_eq!(
                    swarm.observation(lane).unwrap(),
                    before.as_slice(),
                    "{short} {bad:?}"
                );
            }
        }
    }

    #[test]
    fn a_write_before_the_first_step_redraws_the_start() {
        // Flappy draws its first gap at reset, so a write that moves the gap must redraw lanes
        // that have not stepped; a new swarm written to then matches one reset afterwards.
        let write = |swarm: &mut Swarm| {
            swarm.set_param("gap_draw_span", 0.0).unwrap();
            swarm.set_param("gap_draw_low", 3.0).unwrap();
        };
        let mut written = Swarm::new("flappy", 4, 9).unwrap();
        let untouched: Vec<Vec<f32>> = (0..4)
            .map(|lane| written.observation(lane).unwrap().to_vec())
            .collect();
        write(&mut written);
        let mut reset = Swarm::new("flappy", 4, 9).unwrap();
        write(&mut reset);
        reset.reset().unwrap();
        for lane in 0..4 {
            assert_eq!(
                written.observation(lane),
                reset.observation(lane),
                "lane {lane}"
            );
        }
        assert!(
            (0..4).any(|lane| written.observation(lane).unwrap() != untouched[lane].as_slice())
        );
        assert_eq!(written.param(0, "g"), written.param(0, "gravity"));
        assert_eq!(written.set_param("g", 0.5).unwrap(), "gravity");
        assert!(written.param(0, "g").is_some());
    }
}
