//! Multi-agent swarm rows: many point-mass agents controlled together, with per-agent
//! observations and rewards, on one generic [`SwarmEnv`] over a [`SwarmTask`].
//!
//! # Multi-agent layout
//!
//! A row with `N` agents takes a `Box([N, 2])` action in `[-1, 1]` (each agent's planar
//! acceleration command; values outside are clipped) and publishes a `Box([N, K])` observation in
//! `[-1, 1]` whose row `i` is agent `i`'s egocentric view: its own position and velocity, then its
//! nearest neighbours (and, where the task has them, targets) relative to itself. Rows are
//! homogeneous, so one policy can be shared across agents by applying it to every row (parameter
//! sharing), and a vector or host batch carries `num_envs x N` agents in one contiguous buffer.
//!
//! The scalar reward is the mean of the agents' rewards; every scalar step `Info` lists the
//! individual rewards under `agent_rewards` (in agent order) beside the task's swarm metrics.
//!
//! # Dynamics
//!
//! Agents are double integrators: each fixed `0.1 s` step applies the clipped command times
//! `max_accel` and linear drag to the velocity (semi-implicit Euler), limits the speed to
//! `max_speed`, then moves the agent. State lives in structure-of-arrays `f32` buffers and every
//! step uses only `+`, `-`, `*`, `/` and `sqrt`, which IEEE 754 rounds exactly, so trajectories
//! are bit-identical across targets. Neighbour queries bucket agents into a uniform grid of cells
//! no smaller than the sensing radius with one counting sort (`CellList`), so a query scans the
//! 3 x 3 block of cells around an agent instead of the whole swarm.

pub mod flocking;
pub mod target_tracking;

pub use flocking::{
    FLOCKING_AGENTS, FLOCKING_ID, Flocking, FlockingConfig, FlockingEnv, FlockingParams,
    FlockingState,
};
pub use target_tracking::{
    TARGET_TRACKING_AGENTS, TARGET_TRACKING_ID, TARGET_TRACKING_TARGETS, TargetTracking,
    TargetTrackingConfig, TargetTrackingEnv, TargetTrackingParams, TargetTrackingState,
};

use std::fmt::Debug;
use std::marker::PhantomData;
use std::time::Duration;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    Env, EnvConfig, EnvParams, EnvSpec, GymnasiumError, GymnasiumResult, Info, InfoValue,
    ParameterizedEnv, Registry, RenderMode, RenderOutput, ResetOptions, ResetReturn, Scene,
    StepReturn,
};
use rand::rngs::StdRng;

use crate::classic_control::contract::{self, ClassicState};
use crate::classic_control::lanes::{self, LaneDynamics, LaneStep};
use crate::classic_control::{
    self, ClassicConfig, ContinuousAction, Observation, RenderSize, needs_reset_text,
    scene_before_reset, step_before_reset,
};
use crate::task_params::ResetState;

/// Info key of the per-agent rewards.
pub const AGENT_REWARDS_KEY: &str = "agent_rewards";
/// Fixed decision interval of every swarm row, in seconds.
pub const SWARM_DT: f32 = 0.1;
/// [`SWARM_DT`] in whole milliseconds: the published decision interval, exact where the `f32`
/// step is not.
const SWARM_STEP_MS: u64 = 100;

/// One swarm row: its agents' dynamics, reset distribution, observation and rewards.
pub trait SwarmTask: Debug + Send + Sync + 'static {
    /// The row's parameter set.
    type Params: EnvParams + Copy + PartialEq + Debug + Default + Send + Sync;
    /// The swarm's state; it also records the agents' rewards of the step that produced it.
    type State: ResetState<Params = Self::Params>;

    /// Registration ID.
    const ID: &'static str;
    /// Name used in messages and text frames.
    const NAME: &'static str;
    /// Controlled agents.
    const AGENTS: usize;
    /// Observation values per agent.
    const FEATURES: usize;
    /// The observation shape, `[AGENTS, FEATURES]`.
    const OBSERVATION_SHAPE: &'static [usize];
    /// The action shape, `[AGENTS, 2]`.
    const ACTION_SHAPE: &'static [usize];
    /// Registered episode limit.
    const MAX_EPISODE_STEPS: u64;
    /// Nominal serial cost of one lane-step at the default parameters, in nanoseconds.
    const LANE_STEP_NS: u64;
    /// Raster size of the `Image` render.
    const RENDER_SIZE: (usize, usize);
    /// Bounds of the team reward at the schema defaults (every agent penalized by every other
    /// agent and paying the largest command, against the best shared term).
    const REWARD_RANGE: (f64, f64);

    /// Draw a reset state.
    fn sample(params: &Self::Params, rng: &mut StdRng) -> Self::State;

    /// Advance one step under the agents' raw commands (`2 * AGENTS` finite values, agent-major;
    /// the task clips them): the next state, which records each agent's reward, and the mean
    /// reward. Must not fail: a host batch draws `rng` on worker threads.
    fn advance(
        params: &Self::Params,
        state: &Self::State,
        commands: &[f32],
        rng: &mut StdRng,
    ) -> (Self::State, f64);

    /// The agents' rewards recorded by the step that produced `state` (zero after a reset).
    fn agent_rewards(state: &Self::State) -> &[f32];

    /// Whether the swarm has reached a terminal configuration.
    fn terminated(_params: &Self::Params, _state: &Self::State) -> bool {
        false
    }

    /// Write the `AGENTS * FEATURES` observation values, agent-major, each in `[-1, 1]`.
    fn write_observation(params: &Self::Params, state: &Self::State, out: &mut [f32]);

    /// Swarm metrics for the scalar info.
    fn info(params: &Self::Params, state: &Self::State, info: &mut Info);

    /// The text frame.
    fn text(params: &Self::Params, state: &Self::State) -> String;

    /// Draw the scene an observation shows; `None` for a malformed observation. The environment
    /// renders its own observation through this same function.
    fn scene_from_observation(params: &Self::Params, observation: &[f32]) -> Option<Scene>;
}

/// Seed, rendering, initial-state and parameter choices for a [`SwarmEnv`].
#[derive(Clone, Debug)]
pub struct SwarmConfig<T: SwarmTask> {
    /// Seed for the environment's reproducible reset stream.
    pub seed: Option<u64>,
    /// Output mode used by [`Env::render`].
    pub render_mode: RenderMode,
    /// Optional state used on construction and ordinary reset.
    pub initial_state: Option<T::State>,
    /// Task parameters.
    pub params: T::Params,
    task: PhantomData<T>,
}

impl<T: SwarmTask> Default for SwarmConfig<T> {
    fn default() -> Self {
        Self {
            seed: None,
            render_mode: RenderMode::None,
            initial_state: None,
            params: T::Params::default(),
            task: PhantomData,
        }
    }
}

impl<T: SwarmTask> SwarmConfig<T> {
    #[must_use]
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    #[must_use]
    pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
        self.render_mode = render_mode;
        self
    }

    /// Pin every reset to this exact state instead of drawing one; validated when the
    /// environment is built.
    #[must_use]
    pub fn with_initial_state(mut self, state: T::State) -> Self {
        self.initial_state = Some(state);
        self
    }

    /// Replace the task parameters.
    #[must_use]
    pub fn with_params(mut self, params: T::Params) -> Self {
        self.params = params;
        self
    }
}

impl<T: SwarmTask> EnvConfig for SwarmConfig<T> {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}

impl<T: SwarmTask> ClassicConfig for SwarmConfig<T> {
    type Params = T::Params;

    fn from_seed_render(seed: Option<u64>, render_mode: RenderMode) -> Self {
        let cfg = Self::default().with_render_mode(render_mode);
        match seed {
            Some(seed) => cfg.with_seed(seed),
            None => cfg,
        }
    }

    fn params_mut(&mut self) -> &mut T::Params {
        &mut self.params
    }
}

/// A swarm row: `Box([T::AGENTS, 2])` actions and a `Box([T::AGENTS, T::FEATURES])`
/// observation (see the [module documentation](self)).
#[derive(Debug)]
pub struct SwarmEnv<T: SwarmTask> {
    /// Boxed with the state below: a pinned swarm state is kilobytes.
    cfg: Box<SwarmConfig<T>>,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    rng: StdRng,
    /// Boxed: a swarm state is a kilobyte or more, and the erased catalog enums hold
    /// environments inline.
    state: Option<Box<T::State>>,
}

impl<T: SwarmTask> SwarmEnv<T> {
    /// Copy of the current state, or `None` before the first successful reset.
    #[must_use]
    pub fn state(&self) -> Option<T::State> {
        self.state.as_deref().copied()
    }

    /// Build the `[AGENTS, 2]` action tensor from agent-major commands.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::NdarrayShapeError`] if `commands` does not hold exactly
    /// `2 * AGENTS` values. Values are not checked here; [`Env::step`] refuses non-finite ones
    /// and clips the rest.
    pub fn action(commands: Vec<f32>) -> GymnasiumResult<ContinuousAction> {
        TensorLike::from_shape_vec(T::ACTION_SHAPE, commands)
    }

    /// The registration spec: canonical ID, episode limit and declared metadata, with the reward
    /// bounds [`SwarmTask::REWARD_RANGE`] holds at the schema defaults.
    ///
    /// # Errors
    ///
    /// Propagates the [`EnvSpec`] builders' errors; the fixed inputs satisfy them.
    pub fn spec() -> GymnasiumResult<EnvSpec> {
        EnvSpec::new_rs(T::ID, std::any::type_name::<Self>())?
            .with_max_episode_steps(T::MAX_EPISODE_STEPS)?
            .with_decision_interval(Duration::from_millis(SWARM_STEP_MS))?
            .with_reward_range(Some(T::REWARD_RANGE.0), Some(T::REWARD_RANGE.1))
            .map(classic_control::finish_spec)
    }

    /// Draw the scene an observation shows, or `None` for a malformed observation or
    /// parameters the schema refuses.
    #[must_use]
    pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
        let params = match params {
            Some(values) => T::Params::from_values_checked(values).ok()?,
            None => T::Params::default(),
        };
        if observation.len() != T::AGENTS * T::FEATURES
            || observation
                .iter()
                .any(|value| !value.is_finite() || value.abs() > 1.0)
        {
            return None;
        }
        T::scene_from_observation(&params, observation)
    }

    fn observation_values(params: &T::Params, state: &T::State) -> Vec<f32> {
        let mut values = vec![0.0; T::AGENTS * T::FEATURES];
        T::write_observation(params, state, &mut values);
        values
    }

    fn observation_of(params: &T::Params, state: &T::State) -> GymnasiumResult<Observation> {
        TensorLike::from_shape_vec(
            T::OBSERVATION_SHAPE,
            Self::observation_values(params, state),
        )
    }

    fn info_of(params: &T::Params, state: &T::State, mut info: Info) -> Info {
        info.insert(
            AGENT_REWARDS_KEY,
            InfoValue::List(
                T::agent_rewards(state)
                    .iter()
                    .map(|reward| InfoValue::F64(f64::from(*reward)))
                    .collect(),
            ),
        );
        T::info(params, state, &mut info);
        info
    }

    fn reset_core_with(
        &mut self,
        pinned: Option<T::State>,
        tag: Option<&str>,
    ) -> GymnasiumResult<ResetReturn<Self>> {
        let state = match pinned {
            Some(state) => {
                ResetState::validate(&state, &self.cfg.params)?;
                state
            }
            None => self
                .cfg
                .initial_state
                .unwrap_or_else(|| T::sample(&self.cfg.params, &mut self.rng)),
        };
        self.store(state);
        Ok(ResetReturn {
            observation: Self::observation_of(&self.cfg.params, &state)?,
            info: Self::info_of(
                &self.cfg.params,
                &state,
                contract::reset_info(&self.cfg.params, tag),
            ),
        })
    }

    /// Replace the current state, reusing its box.
    fn store(&mut self, state: T::State) {
        match &mut self.state {
            Some(slot) => **slot = state,
            None => self.state = Some(Box::new(state)),
        }
    }

    fn extract_commands(&self, action: &ContinuousAction) -> GymnasiumResult<Vec<f32>> {
        if action.shape() != T::ACTION_SHAPE {
            return Err(GymnasiumError::ValueError(format!(
                "{} action must have shape {:?}, got {:?}",
                T::NAME,
                T::ACTION_SHAPE,
                action.shape()
            )));
        }
        if action.as_slice_memory_order().is_none() {
            return Err(GymnasiumError::ValueError(format!(
                "{} action must be contiguous",
                T::NAME
            )));
        }
        // Logical order, so a transposed or reversed view still reads agent-major.
        let commands: Vec<f32> = action.iter().copied().collect();
        <Self as LaneDynamics>::admit_action(&self.cfg.params, &commands)?;
        Ok(commands)
    }
}

impl<T: SwarmTask> Env for SwarmEnv<T> {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = f32;
    type ActionTensorLike = ContinuousAction;
    type Config = SwarmConfig<T>;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self> {
        contract::validate_params_and_state(&cfg.params, cfg.initial_state)?;
        Ok(Self {
            rng: classic_control::seeded_rng(cfg.seed),
            cfg: Box::new(cfg),
            action_space: BoxSpace::new_identical_bounds(T::ACTION_SHAPE.to_vec(), -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(
                T::OBSERVATION_SHAPE.to_vec(),
                -1.0,
                1.0,
            )?,
            state: None,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        let commands = self.extract_commands(&action)?;
        let state = self.state().ok_or_else(|| step_before_reset(T::NAME))?;
        let step = Self::step_lane(&self.cfg.params, state, &mut (), &commands, &mut self.rng)?;
        self.store(step.state);
        Ok(StepReturn {
            observation: Self::observation_of(&self.cfg.params, &step.state)?,
            reward: step.reward,
            terminated: step.terminated,
            truncated: false,
            info: Self::info_of(&self.cfg.params, &step.state, Info::new()),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_core_with(None, None)
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        contract::decode_reset_request::<Self, T::State>(self, options).map(|_| ())
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        let (pinned, tag) = contract::decode_reset_request::<Self, T::State>(self, &options)?
            .commit(&mut self.rng, &mut self.cfg.params);
        self.reset_core_with(pinned, tag)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        let (width, height) = T::RENDER_SIZE;
        classic_control::render_frame(
            &self.cfg.render_mode,
            T::NAME,
            RenderSize::Fixed { width, height },
            || match self.state() {
                Some(state) => T::text(&self.cfg.params, &state),
                None => needs_reset_text(T::NAME),
            },
            || {
                let state = self.state().ok_or_else(|| scene_before_reset(T::NAME))?;
                let observation = Self::observation_values(&self.cfg.params, &state);
                T::scene_from_observation(&self.cfg.params, &observation).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "{} could not draw its own observation",
                        T::NAME
                    ))
                })
            },
        )
    }

    fn render_fps(&self) -> Option<u32> {
        Some((1.0 / SWARM_DT).round() as u32)
    }
}

impl<T: SwarmTask> ParameterizedEnv for SwarmEnv<T> {
    type Params = T::Params;

    fn params(&self) -> &Self::Params {
        &self.cfg.params
    }

    fn validate_reset_candidate(
        &self,
        params: &Self::Params,
        initial_state: Option<&[f64]>,
    ) -> GymnasiumResult<()> {
        self.validate_params(params)?;
        match initial_state {
            Some(values) => T::State::validate_values(Some(values), params),
            None => self
                .cfg
                .initial_state
                .map_or(Ok(()), |state| ResetState::validate(&state, params)),
        }
    }

    fn set_params(&mut self, params: Self::Params) -> GymnasiumResult<()> {
        self.validate_params(&params)?;
        self.cfg.params = params;
        Ok(())
    }
}

impl<T: SwarmTask> LaneDynamics for SwarmEnv<T> {
    type Params = T::Params;
    type State = T::State;
    type Memory = ();
    type ActionElem = f32;

    const ENV_NAME: &'static str = T::NAME;
    const ACTION_DIM: usize = 2 * T::AGENTS;
    const OBSERVATION_SHAPE: &'static [usize] = T::OBSERVATION_SHAPE;
    const OBSERVATION_LEN: usize = T::AGENTS * T::FEATURES;
    const LANE_STEP_NS: u64 = T::LANE_STEP_NS;

    fn validate_construction(params: &T::Params) -> GymnasiumResult<()> {
        contract::validate_params_and_state::<T::State>(params, None)
    }

    fn admit_action(_params: &T::Params, action: &[f32]) -> GymnasiumResult<()> {
        lanes::admit_finite(T::NAME, 2 * T::AGENTS, action)
    }

    fn sample_state(params: &T::Params, rng: &mut StdRng) -> T::State {
        T::sample(params, rng)
    }

    fn step_lane(
        params: &T::Params,
        state: T::State,
        _memory: &mut (),
        action: &[f32],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<T::State>> {
        let (next, reward) = T::advance(params, &state, action, rng);
        Ok(LaneStep {
            terminated: T::terminated(params, &next),
            state: next,
            reward: reward as f32,
        })
    }

    fn write_observation(params: &T::Params, state: &T::State, out: &mut [f32]) {
        T::write_observation(params, state, out);
    }

    fn scene(params: &T::Params, state: &T::State) -> Scene {
        let observation = Self::observation_values(params, state);
        T::scene_from_observation(params, &observation).unwrap_or(Scene {
            primitives: Vec::new(),
            aspect_ratio: 1.0,
        })
    }

    fn frame_rate(_params: &T::Params) -> u32 {
        (1.0 / SWARM_DT).round() as u32
    }
}

/// Register the swarm row `T` in `registry` under [`SwarmEnv::spec`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register_task<T: SwarmTask>(registry: &mut Registry) -> GymnasiumResult<()> {
    registry.register::<SwarmEnv<T>>(SwarmEnv::<T>::spec()?)
}

/// Shared double-integrator constants of one step.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Motion {
    pub(crate) max_accel: f32,
    pub(crate) max_speed: f32,
    pub(crate) drag: f32,
}

impl Motion {
    /// One semi-implicit Euler step of an agent's velocity under a raw command, then its
    /// displacement: `(vx, vy, dx, dy)`. Returns the clipped command's squared norm as well.
    pub(crate) fn step(self, vx: f32, vy: f32, command: [f32; 2]) -> ([f32; 4], f32) {
        let (cx, cy) = (command[0].clamp(-1.0, 1.0), command[1].clamp(-1.0, 1.0));
        let mut vx = vx + (cx * self.max_accel - self.drag * vx) * SWARM_DT;
        let mut vy = vy + (cy * self.max_accel - self.drag * vy) * SWARM_DT;
        let speed = (vx * vx + vy * vy).sqrt();
        if speed > self.max_speed {
            let scale = self.max_speed / speed;
            vx *= scale;
            vy *= scale;
        }
        ([vx, vy, vx * SWARM_DT, vy * SWARM_DT], cx * cx + cy * cy)
    }
}

/// A uniform unit direction drawn without trigonometry: a point of `[-1, 1]^2` is redrawn until
/// it lies in the unit disc (normalizing the square itself would favour diagonals), then
/// normalized. Two draws per attempt.
pub(crate) fn unit_direction(rng: &mut StdRng) -> (f32, f32) {
    use rand::RngExt;

    loop {
        let x = rng.random_range(-1.0..1.0_f64) as f32;
        let y = rng.random_range(-1.0..1.0_f64) as f32;
        let squared = x * x + y * y;
        if (1.0e-12..=1.0).contains(&squared) {
            let norm = squared.sqrt();
            return (x / norm, y / norm);
        }
    }
}

/// The `K` nearest candidates seen so far, nearest first (ties keep the earlier candidate).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nearest<const K: usize> {
    distances: [f32; K],
    indices: [u16; K],
    len: usize,
}

impl<const K: usize> Nearest<K> {
    pub(crate) const fn new() -> Self {
        Self {
            distances: [f32::INFINITY; K],
            indices: [0; K],
            len: 0,
        }
    }

    /// Offer candidate `index` at squared distance `distance`.
    pub(crate) fn offer(&mut self, index: usize, distance: f32) {
        if self.len == K && distance >= self.distances[K - 1] {
            return;
        }
        let mut slot = self.len.min(K - 1);
        while slot > 0 && self.distances[slot - 1] > distance {
            self.distances[slot] = self.distances[slot - 1];
            self.indices[slot] = self.indices[slot - 1];
            slot -= 1;
        }
        self.distances[slot] = distance;
        self.indices[slot] = index as u16;
        self.len = (self.len + 1).min(K);
    }

    /// The kept candidates, nearest first.
    pub(crate) fn indices(&self) -> impl Iterator<Item = usize> + '_ {
        self.indices[..self.len]
            .iter()
            .map(|index| usize::from(*index))
    }
}

/// Most cells per axis of a [`CellList`].
const MAX_SIDE: usize = 16;

/// Agents bucketed into a uniform periodic grid by one counting sort, with their positions and
/// velocities copied into cell order: each cell's agents are contiguous (in index order) in
/// structure-of-arrays buffers, and so are the agents of three horizontally adjacent cells, so a
/// 3 x 3 neighbourhood query reads at most six contiguous runs of `f32`s. Allocation-free.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CellList<const N: usize> {
    side: usize,
    cell_size: f32,
    /// `start[c]..start[c + 1]` indexes cell `c`'s agents in the sorted buffers.
    start: [u16; MAX_SIDE * MAX_SIDE + 1],
    /// Each sorted slot's agent index.
    pub(crate) members: [u16; N],
    /// Positions and velocities in sorted order.
    pub(crate) x: [f32; N],
    pub(crate) y: [f32; N],
    pub(crate) vx: [f32; N],
    pub(crate) vy: [f32; N],
}

impl<const N: usize> CellList<N> {
    /// Bucket agents at `x`, `y` in `[0, extent)` into cells at least `radius` wide.
    pub(crate) fn build(
        x: &[f32; N],
        y: &[f32; N],
        vx: &[f32; N],
        vy: &[f32; N],
        extent: f32,
        radius: f32,
    ) -> Self {
        let side = ((extent / radius) as usize).clamp(1, MAX_SIDE);
        let cell_size = extent / side as f32;
        let mut list = Self {
            side,
            cell_size,
            start: [0; MAX_SIDE * MAX_SIDE + 1],
            members: [0; N],
            x: [0.0; N],
            y: [0.0; N],
            vx: [0.0; N],
            vy: [0.0; N],
        };
        let mut cells = [0_u16; N];
        let mut counts = [0_u16; MAX_SIDE * MAX_SIDE + 1];
        for agent in 0..N {
            let cell = list.cell_of(x[agent], y[agent]);
            cells[agent] = cell as u16;
            counts[cell + 1] += 1;
        }
        for cell in 0..side * side {
            counts[cell + 1] += counts[cell];
        }
        list.start = counts;
        let mut cursor = counts;
        for agent in 0..N {
            let cell = usize::from(cells[agent]);
            let slot = usize::from(cursor[cell]);
            list.members[slot] = agent as u16;
            list.x[slot] = x[agent];
            list.y[slot] = y[agent];
            list.vx[slot] = vx[agent];
            list.vy[slot] = vy[agent];
            cursor[cell] += 1;
        }
        list
    }

    fn cell_of(&self, x: f32, y: f32) -> usize {
        let column = ((x / self.cell_size) as usize).min(self.side - 1);
        let row = ((y / self.cell_size) as usize).min(self.side - 1);
        row * self.side + column
    }

    /// Visit, as contiguous sorted-slot ranges, every agent that could lie within one cell
    /// width of `(x, y)` on the torus: the 3 x 3 block of cells around it (or every agent, once,
    /// when the grid is narrower than three cells).
    pub(crate) fn for_ranges(&self, x: f32, y: f32, mut visit: impl FnMut(std::ops::Range<usize>)) {
        if self.side < 3 {
            visit(0..N);
            return;
        }
        let side = self.side;
        let cell = self.cell_of(x, y);
        let (row, column) = (cell / side, cell % side);
        let span = |first: usize, last: usize| {
            usize::from(self.start[first])..usize::from(self.start[last + 1])
        };
        for dr in [side - 1, 0, 1] {
            let base = ((row + dr) % side) * side;
            if column == 0 {
                visit(span(base, base + 1));
                visit(span(base + side - 1, base + side - 1));
            } else if column == side - 1 {
                visit(span(base + side - 2, base + side - 1));
                visit(span(base, base));
            } else {
                visit(span(base + column - 1, base + column + 1));
            }
        }
    }
}

/// Clamp an observation value into the published `[-1, 1]` box.
pub(crate) fn unit(value: f32) -> f32 {
    value.clamp(-1.0, 1.0)
}

/// One agent-name field per agent and coordinate, `<prefix>_<index>_<field>`.
macro_rules! agent_fields {
    ($prefix:literal; $($index:literal)*) => {
        [$(
            concat!($prefix, "_", $index, "_x"),
            concat!($prefix, "_", $index, "_y"),
            concat!($prefix, "_", $index, "_vx"),
            concat!($prefix, "_", $index, "_vy"),
        )*]
    };
}
pub(crate) use agent_fields;

/// Decode `4 * count` reset-option values `x, y, vx, vy` per entity into SoA arrays.
pub(crate) fn decode_entities<const C: usize>(values: &[f64]) -> Option<[[f32; C]; 4]> {
    if values.len() != 4 * C {
        return None;
    }
    let mut out = [[0.0; C]; 4];
    for entity in 0..C {
        for (field, array) in out.iter_mut().enumerate() {
            array[entity] = values[4 * entity + field] as f32;
        }
    }
    // A value that does not survive narrowing to `f32` decodes as NaN, which validation names.
    for entity in 0..C {
        for (field, array) in out.iter_mut().enumerate() {
            if f64::from(array[entity]) != values[4 * entity + field] {
                array[entity] = f32::NAN;
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_keeps_the_k_closest_in_order() {
        let mut nearest = Nearest::<3>::new();
        for (index, distance) in [(0, 5.0), (1, 1.0), (2, 3.0), (3, 0.5), (4, 3.0), (5, 9.0)] {
            nearest.offer(index, distance);
        }
        assert_eq!(nearest.indices().collect::<Vec<_>>(), vec![3, 1, 2]);
    }

    #[test]
    fn the_cell_list_visits_every_agent_within_a_cell_width() {
        use rand::{RngExt, SeedableRng};

        const N: usize = 50;
        let mut rng = StdRng::seed_from_u64(4);
        let extent = 10.0_f32;
        let radius = 1.5_f32;
        let x: [f32; N] = std::array::from_fn(|_| rng.random_range(0.0..extent));
        let y: [f32; N] = std::array::from_fn(|_| rng.random_range(0.0..extent));
        let list = CellList::build(&x, &y, &x, &y, extent, radius);
        let wrap = |d: f32| d - extent * (d / extent).round();
        for slot in 0..N {
            let agent = usize::from(list.members[slot]);
            assert_eq!((list.x[slot], list.y[slot]), (x[agent], y[agent]));
        }
        for agent in 0..N {
            let mut seen = [0_u8; N];
            list.for_ranges(x[agent], y[agent], |range| {
                for slot in range {
                    seen[usize::from(list.members[slot])] += 1;
                }
            });
            for other in 0..N {
                let (dx, dy) = (wrap(x[other] - x[agent]), wrap(y[other] - y[agent]));
                if dx.hypot(dy) <= radius {
                    assert_eq!(seen[other], 1, "{agent} misses {other}");
                }
                assert!(seen[other] <= 1);
            }
        }
    }
}
