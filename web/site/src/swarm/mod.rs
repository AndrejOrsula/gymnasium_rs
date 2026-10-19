//! The batch of lanes the page steps, its catalog, and its action policies.
//!
//! [`Swarm`] owns the simulator and every lane's bookkeeping. Its concerns live in submodules:
//! `lanes` the catalog rows, their lane budgets and the all-or-nothing per-lane parameter writes;
//! `policy` the action policies and how each lane's action is chosen; `action` the action space's
//! admission, mapping and sampling rules; `stats` each lane's last transition and the episode
//! statistics; `resident` (browser builds only) the resident (CubeCL) bridge: its construction,
//! asynchronous step and read, and device-failure state.

use gymnasium::envs::{
    AnyNativeBatchEnv, NativeEnvCatalog, NativeEnvDescriptor, NativeSpaceSchema,
    NativeVectorEnvConfig,
};
use gymnasium::{GymnasiumError, GymnasiumResult, ParamSchema, Scene, VectorAutoResetMode};

use crate::controller;
use crate::host_adapter::HostVector;
use crate::lane::Lane;
use crate::rng::SplitMix64;

mod action;
mod lanes;
mod policy;
#[cfg(target_arch = "wasm32")]
mod resident;
mod stats;

use action::{ActionDomain, action_domain};
use lanes::{admit, uses_scalar_vector};
#[cfg(target_arch = "wasm32")]
use resident::{Resident, asynchronous};
use stats::{Signals, Tally, record};

pub use lanes::{ENVIRONMENTS, MAX_LANES, SweepAxis, max_lanes};
pub use policy::Policy;
#[cfg(target_arch = "wasm32")]
pub(crate) use resident::{refresh, step_resident};
pub use stats::Transition;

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
        let action_dim = domain.width();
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

    pub fn observation(&self, lane: usize) -> Option<&[f32]> {
        self.sim.observation(lane)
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
            self.domain.check_manual(&self.env_id, action)?;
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
                let width = self.domain.width();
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
}
