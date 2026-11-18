//! The swarm simulator and public lane API.

use std::fmt;

#[cfg(target_arch = "wasm32")]
use gymnasium::envs;
use gymnasium::envs::{
    AnyNativeBatchEnv, NativeEnvCatalog, NativeEnvDescriptor, NativeSpaceSchema,
    NativeVectorEnvConfig,
};
use gymnasium::{GymnasiumError, GymnasiumResult, ParamSchema, Scene, VectorAutoResetMode};

use super::action::{self, ActionDomain};
#[cfg(target_arch = "wasm32")]
use super::resident::{self, Resident};
use super::stats::{self, Signals, Tally};
use super::{DemoEnvironment, Policy, lanes};
#[cfg(target_arch = "wasm32")]
use crate::device::Adapter;
use crate::editable::{ActionKind, EditablePolicy};
use crate::host_vector::HostVector;
use crate::lane::Lane;
use crate::rng::SplitMix64;
use crate::{controller, pretrained};

/// What steps a swarm's lanes.
pub(super) enum Simulator {
    /// The host batch: the native environments, stepped on the CPU in this WASM module.
    Host(Box<AnyNativeBatchEnv>),
    /// Catalog scalar fallback for the four Rapier rows without batch factories, all box-action.
    Scalar(HostVector),
    /// The resident (CubeCL) twins on a WebGPU adapter, with a host copy of what the page reads.
    #[cfg(target_arch = "wasm32")]
    Resident(Box<Resident>),
}

impl Simulator {
    pub(super) fn observation(&self, lane: usize) -> Option<&[f32]> {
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
    pub(super) short_name: &'static str,
    /// The public catalog row ID from [`super::ENVIRONMENTS`]; the simulator builds and draws the
    /// row's default combination.
    pub(super) env_id: &'static str,
    identity: gymnasium::EnvIdentity,
    pub(super) domain: ActionDomain,
    pub(super) schema: ParamSchema,
    /// Every lane's environment, stepped together; lane `i` of the simulator is `lanes[i]`.
    pub(super) sim: Simulator,
    pub(super) lanes: Vec<Lane>,
    pub(super) seed: u64,
    pub(super) tally: Tally,
    /// The action [`Swarm::choose`] picked last, refilled in place by every policy.
    pub(super) action: Vec<f32>,
    /// Every lane's action for the step in progress, lane-major.
    pub(super) actions: Vec<f32>,
    /// `actions` as indices, for a discrete row.
    pub(super) indices: Vec<usize>,
    /// Validated resident actions kept alive across asynchronous device steps.
    #[cfg(target_arch = "wasm32")]
    pub(super) resident_actions: Vec<f32>,
    /// The controllers' working storage, shared by the lanes.
    pub(super) scratch: controller::Scratch,
    /// The swarm's validated heuristic settings.
    pub(super) heuristic: controller::Config,
    /// The swarm's editable neural policy and shared inference storage.
    pub(super) editable: EditablePolicy,
    pub(super) editable_scratch: Vec<f32>,
    /// The pretrained policy's working storage, shared by the lanes.
    pub(super) pretrained_scratch: Vec<f32>,
}

impl fmt::Debug for Swarm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Swarm")
            .field("env_id", &self.env_id)
            .field("options", self.identity.options())
            .field("lanes", &self.lanes.len())
            .field("seed", &self.seed)
            .finish_non_exhaustive()
    }
}

impl Swarm {
    /// Build `lanes` environments of `env` on the host simulator, seeding lane `i` and its random
    /// actions with `seed + i`, and reset them all. `env` is a short name or canonical ID from
    /// [`super::ENVIRONMENTS`]; registry aliases are not resolved.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `env` is not in [`super::ENVIRONMENTS`], if
    /// `lanes` is zero or above [`super::max_lanes`] for it, or if the row's action space is neither
    /// discrete nor a bounded box. Propagates errors from the native catalog while building its
    /// descriptor, its batch (or, for a Rapier row, its scalar lanes) and resetting the lanes, and
    /// from building the row's heuristic ([`controller::Config::new`]) and editable policy.
    pub fn try_new(env: &str, lanes: usize, seed: u64) -> GymnasiumResult<Self> {
        let DemoEnvironment {
            short: short_name,
            id,
        } = lanes::admit(env, lanes)?;
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(id)?;
        // Lane `i` and its random actions are seeded `seed + i`. The batch resets a lane in the
        // step that ends its episode, at termination or at the registered episode limit.
        let seeds: Vec<Option<u64>> = (0..lanes)
            .map(|lane| Some(seed.wrapping_add(lane as u64)))
            .collect();
        let sim = if lanes::uses_scalar_vector(id) {
            Simulator::Scalar(HostVector::try_new(&descriptor, seeds)?)
        } else {
            let mut batch = catalog.make_batch(
                NativeVectorEnvConfig::new(descriptor.id().to_owned(), lanes)
                    .with_worker_seeds(seeds)
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )?;
            batch.reset()?;
            Simulator::Host(Box::new(batch))
        };
        Self::assemble(short_name, id, &descriptor, sim, lanes, seed)
    }

    pub(super) fn assemble(
        short_name: &'static str,
        env_id: &'static str,
        descriptor: &NativeEnvDescriptor<'_>,
        sim: Simulator,
        lanes: usize,
        seed: u64,
    ) -> GymnasiumResult<Self> {
        let heuristic = controller::Config::new(short_name)?;
        let action_schema = descriptor.action_schema();
        let editable = EditablePolicy::try_new(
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
            if action_schema.is_box() {
                ActionKind::Continuous
            } else {
                ActionKind::Discrete
            },
        )?;
        let editable_scratch = vec![0.0; editable.scratch_len()];
        let domain = action::action_domain(descriptor.action_schema())?;
        #[cfg(target_arch = "wasm32")]
        let action_dim = domain.width();
        Ok(Self {
            short_name,
            env_id,
            identity: descriptor.identity().clone(),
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
            pretrained_scratch: pretrained::for_env(short_name)
                .map(|policy| vec![0.0; policy.scratch_len()])
                .unwrap_or_default(),
        })
    }

    /// Short page-facing name of the environment.
    #[must_use]
    pub fn short_name(&self) -> &'static str {
        self.short_name
    }

    /// Canonical Gymnasium ID of the environment.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.env_id
    }

    /// Public catalog row and complete resolved options.
    #[must_use]
    pub const fn identity(&self) -> &gymnasium::EnvIdentity {
        &self.identity
    }

    /// Number of independent environment lanes in the swarm.
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.lanes.len()
    }

    /// What steps the lanes: `"rust"`, `"cubecl-gpu"` or `"cubecl-cpu"`.
    #[must_use]
    pub fn simulator(&self) -> &'static str {
        match &self.sim {
            Simulator::Host(_) => "rust",
            Simulator::Scalar(_) => "rust",
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => match resident.adapter {
                Adapter::Gpu => "cubecl-gpu",
                Adapter::Cpu => "cubecl-cpu",
            },
        }
    }

    /// The WebGPU adapter's self-description for a resident swarm; empty otherwise or when the
    /// browser withholds it.
    #[must_use]
    pub fn adapter_label(&self) -> &str {
        match &self.sim {
            Simulator::Host(_) => "",
            Simulator::Scalar(_) => "",
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => &resident.connection.label,
        }
    }

    /// Current observation for `lane`, or `None` when the lane index is out of range.
    #[must_use]
    pub fn observation(&self, lane: usize) -> Option<&[f32]> {
        self.sim.observation(lane)
    }

    /// Whether `lane`'s episode has not taken a step yet: its frame does not continue the
    /// previous one. A resident lane that just ended still shows its final frame (it resets on
    /// the next step), which continues the previous one.
    #[must_use]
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
            return Err(resident::asynchronous());
        }
        if let Policy::Manual(action) = policy {
            self.domain.check_manual(self.env_id, action)?;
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
                // Scalar lanes hold box-action rows only (`HostVector::try_new` refuses others).
                let width = self.domain.width();
                let signals = vector.step_continuous(&self.actions, width)?;
                stats::record(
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
            Simulator::Resident(_) => return Err(resident::asynchronous()),
        };
        match self.domain {
            ActionDomain::Discrete { .. } => {
                batch.step_discrete(&self.indices)?;
            }
            ActionDomain::Box { .. } => batch.step_continuous(&self.actions)?,
        }
        let width = batch.action_dim();
        stats::record(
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
            Simulator::Scalar(vector) => vector.scene(lane),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => {
                let row = self.sim.observation(lane).unwrap_or_default();
                envs::scene_from_identity(&self.identity, row, Some(&resident.params[lane]))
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
    #[must_use]
    pub fn render_fps(&self) -> Option<u32> {
        match &self.sim {
            Simulator::Host(batch) => batch.lane_frame_rate(0).ok(),
            Simulator::Scalar(vector) => vector.render_fps(),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(resident) => resident.render_fps,
        }
    }

    /// Discrete action count, or 0 for a box action space.
    #[must_use]
    pub fn discrete_actions(&self) -> usize {
        match &self.domain {
            ActionDomain::Discrete { n, .. } => *n,
            ActionDomain::Box { .. } => 0,
        }
    }

    /// Box action bounds as `[low0, high0, low1, high1, ...]`, empty for discrete spaces.
    #[must_use]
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
    pub(super) fn host_batch(&self) -> &AnyNativeBatchEnv {
        match &self.sim {
            Simulator::Host(batch) => batch,
            Simulator::Scalar(_) => unreachable!("batch-only tests use batch-backed swarms"),
            #[cfg(target_arch = "wasm32")]
            Simulator::Resident(_) => unreachable!("tests build host swarms"),
        }
    }
}
