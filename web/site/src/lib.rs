//! Browser bridge for the `gymnasium_rs` demo site.
//!
//! [`Swarm`] owns a batch of independent host environments of one catalog row,
//! built through [`NativeEnvCatalog`]. Each step it chooses actions from a
//! [`Policy`], steps every lane, auto-resets finished lanes at the registered
//! episode limit, and keeps small episode statistics for the page. Frames come
//! from each environment's own `render()` in Scene mode, so parameter writes are
//! drawn with the parameters the lane simulates.
//!
//! The site only needs a handful of numbers per frame, so the JavaScript surface
//! ([`WebSwarm`]) exchanges flat `f32` buffers rather than structured values.
//! Scene packing is documented on [`pack_scene`]. Nothing here is public API of
//! any `gymnasium_rs` crate.

pub mod controller;

use std::collections::{BTreeMap, VecDeque};
use std::fmt::Write as _;

use gymnasium::envs::{
    AnyNativeContinuousEnv, AnyNativeEnv, NativeActionKind, NativeBoxBounds, NativeEnvCatalog,
    NativeEnvConfig, NativeSpaceSchema,
};
use gymnasium::{
    Env, GymnasiumError, GymnasiumResult, InfoValue, ParamKind, ParamSchema, Primitive, RenderMode,
    RenderOutput, ResetOptions, Scene,
};
use wasm_bindgen::prelude::*;

/// Most lanes one swarm may hold (a 128 x 128 map, or the lab's largest swarm); bounds
/// per-frame work and memory.
pub const MAX_LANES: usize = 16_384;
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
];

/// How a swarm chooses its actions.
#[derive(Clone, Debug, PartialEq)]
pub enum Policy {
    /// Uniform samples from the action space.
    Random,
    /// The hand-written heuristic in [`controller`] for this environment.
    Controller,
    /// One externally supplied action, applied to every lane.
    Manual(Vec<f32>),
}

#[derive(Clone, Debug, PartialEq)]
enum ActionDomain {
    Discrete { start: usize, n: usize },
    Box { low: Vec<f32>, high: Vec<f32> },
}

enum LaneEnv {
    Discrete(AnyNativeEnv),
    Continuous(AnyNativeContinuousEnv),
}

struct Lane {
    env: LaneEnv,
    /// Seed of the environment and of the lane's random actions, restored by [`Swarm::reset`].
    seed: u64,
    rng: SplitMix64,
    obs: Vec<f32>,
    episode_return: f32,
    episode_steps: u64,
    /// Completed episodes and the sum of their returns since the last swarm reset or parameter
    /// write.
    completed: u32,
    return_sum: f64,
    /// The episode in flight had already stepped when a parameter write landed, so its return
    /// describes neither parameter set and is not recorded.
    straddles_write: bool,
    /// [`controller::act`]'s state for this lane, kept through other policies' steps by
    /// [`controller::follow`] and cleared when the episode ends.
    memory: controller::Memory,
    /// The lane's most recent step since construction or the last [`Swarm::reset`].
    last: Option<Transition>,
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

/// A batch of independent environments of one catalog row.
pub struct Swarm {
    short_name: &'static str,
    env_id: String,
    domain: ActionDomain,
    schema: ParamSchema,
    max_episode_steps: Option<u64>,
    lanes: Vec<Lane>,
    seed: u64,
    total_steps: u64,
    episodes: u64,
    recent_returns: VecDeque<f32>,
    /// The action [`Swarm::choose`] picked last, refilled in place by every policy.
    action: Vec<f32>,
    /// The controllers' working storage, shared by the lanes.
    scratch: controller::Scratch,
}

impl Swarm {
    /// Build `lanes` environments of `env` (short name, canonical ID or alias), seeding lane `i`
    /// and its random actions with `seed + i`, and reset them all.
    pub fn new(env: &str, lanes: usize, seed: u64) -> GymnasiumResult<Self> {
        if lanes == 0 || lanes > MAX_LANES {
            return Err(GymnasiumError::ValueError(format!(
                "lane count must be in 1..={MAX_LANES}, got {lanes}"
            )));
        }
        let (short_name, id) = resolve(env)?;
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(id)?;
        let env_id = descriptor.id().to_owned();
        let domain = action_domain(descriptor.action_schema())?;
        let kind = descriptor.action_kind();
        let mut built = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let lane_seed = seed.wrapping_add(lane as u64);
            // The swarm applies the registered episode limit itself (see `step`), so the lanes
            // carry no `TimeLimit` of their own.
            let cfg = NativeEnvConfig::new(env_id.clone())
                .with_seed(lane_seed)
                .with_render_mode(RenderMode::Scene)
                .without_time_limit();
            let env = match kind {
                NativeActionKind::Discrete => LaneEnv::Discrete(catalog.make_discrete(cfg)?),
                NativeActionKind::Continuous => LaneEnv::Continuous(catalog.make_continuous(cfg)?),
                other => {
                    return Err(GymnasiumError::ValueError(format!(
                        "unsupported action kind {other:?} for {env_id}"
                    )));
                }
            };
            let mut lane = Lane {
                env,
                seed: lane_seed,
                rng: SplitMix64::for_actions(lane_seed),
                obs: Vec::new(),
                episode_return: 0.0,
                episode_steps: 0,
                completed: 0,
                return_sum: 0.0,
                straddles_write: false,
                memory: controller::Memory::Empty,
                last: None,
            };
            lane.reset(None)?;
            built.push(lane);
        }
        Ok(Self {
            short_name,
            max_episode_steps: descriptor.spec().max_episode_steps(),
            schema: descriptor.params_schema(),
            env_id,
            domain,
            lanes: built,
            seed,
            total_steps: 0,
            episodes: 0,
            recent_returns: VecDeque::with_capacity(RECENT_RETURNS),
            action: Vec::new(),
            scratch: controller::Scratch::default(),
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

    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }

    pub fn episodes(&self) -> u64 {
        self.episodes
    }

    pub fn recent_returns(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.recent_returns.iter().copied()
    }

    pub fn observation(&self, lane: usize) -> Option<&[f32]> {
        self.lanes.get(lane).map(|lane| lane.obs.as_slice())
    }

    pub fn episode_return(&self, lane: usize) -> Option<f32> {
        self.lanes.get(lane).map(|lane| lane.episode_return)
    }

    /// `lane`'s most recent step, or `None` before its first since construction or the last reset.
    pub fn last_transition(&self, lane: usize) -> Option<&Transition> {
        self.lanes.get(lane)?.last.as_ref()
    }

    /// Whether `lane` has not stepped since its episode began, so its frame does not continue the
    /// one before its last step.
    pub fn fresh(&self, lane: usize) -> Option<bool> {
        self.lanes.get(lane).map(|lane| lane.episode_steps == 0)
    }

    /// Step every lane once. Lanes that terminate, or reach the registered episode limit, record
    /// their return and reset before the call returns.
    pub fn step(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        if let Policy::Manual(action) = policy {
            self.check_manual(action)?;
        }
        for index in 0..self.lanes.len() {
            self.choose(index, policy);
            let lane = &mut self.lanes[index];
            let (reward, terminated) = lane.step(&self.action)?;
            lane.episode_return += reward;
            lane.episode_steps += 1;
            self.total_steps += 1;
            let truncated = self
                .max_episode_steps
                .is_some_and(|limit| lane.episode_steps >= limit);
            let last = lane.last.get_or_insert_with(Transition::default);
            last.action.clear();
            last.action.extend_from_slice(&self.action);
            last.reward = reward;
            last.terminated = terminated;
            last.truncated = truncated;
            last.episode_step = lane.episode_steps;
            if terminated || truncated {
                if !lane.straddles_write {
                    if self.recent_returns.len() == RECENT_RETURNS {
                        self.recent_returns.pop_front();
                    }
                    self.recent_returns.push_back(lane.episode_return);
                    lane.completed += 1;
                    lane.return_sum += f64::from(lane.episode_return);
                }
                self.episodes += 1;
                lane.reset(None)?;
            }
        }
        Ok(())
    }

    /// Reseed every lane and its random actions with its construction seed, reset it, and clear
    /// the statistics, so a reset swarm replays what a new one with the same parameters would.
    pub fn reset(&mut self) -> GymnasiumResult<()> {
        for lane in &mut self.lanes {
            lane.reset(Some(lane.seed))?;
            lane.rng = SplitMix64::for_actions(lane.seed);
            lane.last = None;
        }
        self.total_steps = 0;
        self.episodes = 0;
        self.clear_returns();
        Ok(())
    }

    /// Forget completed-episode returns, overall and per lane.
    fn clear_returns(&mut self) {
        for lane in &mut self.lanes {
            lane.completed = 0;
            lane.return_sum = 0.0;
        }
        self.recent_returns.clear();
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
    pub fn set_param(&mut self, name: &str, value: f64) -> GymnasiumResult<&'static str> {
        let (name, value) = param_value(self.schema, name, value)?;
        let map = BTreeMap::from([(name.to_owned(), value)]);
        self.write_lanes(&vec![map; self.lanes.len()])?;
        Ok(name)
    }

    /// Apply `maps[i]` to lane `i` for every lane, or roll the lanes already written back to
    /// their previous values of the written fields and return the refusal. Keys must be canonical
    /// names, which is how the previous values are read back. Each lane validates its whole map
    /// before storing any of it, and a lane's previous values passed that check, so the rollback
    /// is not expected to be refused; if it is, every lane is still tried and the error names
    /// the lanes left changed.
    fn write_lanes(&mut self, maps: &[BTreeMap<String, InfoValue>]) -> GymnasiumResult<()> {
        let mut previous = Vec::with_capacity(maps.len());
        for (index, map) in maps.iter().enumerate() {
            let lane = &mut self.lanes[index];
            let current = lane.params_map();
            let before: BTreeMap<String, InfoValue> = map
                .keys()
                .filter_map(|name| Some((name.clone(), current.get(name)?.clone())))
                .collect();
            if let Err(error) = lane.set_params(map) {
                let stuck: Vec<String> = self
                    .lanes
                    .iter_mut()
                    .zip(&previous)
                    .enumerate()
                    .filter_map(|(index, (lane, before))| {
                        lane.set_params(before)
                            .err()
                            .map(|rollback| format!("lane {index}: {rollback}"))
                    })
                    .collect();
                if stuck.is_empty() {
                    return Err(error);
                }
                return Err(GymnasiumError::ValueError(format!(
                    "{error}; restoring the earlier lanes then failed for {}",
                    stuck.join("; ")
                )));
            }
            previous.push(before);
        }
        // Before anything has stepped, the redraw starts from each lane's construction seed, so
        // a reset swarm still replays a new one written the same way.
        let untouched = self.total_steps == 0;
        for lane in &mut self.lanes {
            if lane.episode_steps == 0 {
                // Its start was drawn under the old parameters; draw it again under the new ones.
                lane.reset(untouched.then_some(lane.seed))?;
            } else {
                lane.memory.retune();
                lane.straddles_write = true;
            }
        }
        self.clear_returns();
        Ok(())
    }

    /// Give each lane its own values for every Dynamic `F64` field, drawn uniformly from the
    /// schema's default randomization range. `spread` in `[0, 1]` shrinks that range around the
    /// default, so 0 restores the defaults. Draws depend only on the swarm seed and `roll`, so a
    /// `(spread, roll)` pair always reproduces the same lanes. All lanes change or none do.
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
                    .collect()
            })
            .collect::<Vec<_>>();
        self.write_lanes(&maps)
    }

    /// Lay the lanes out as a grid `columns` cells wide over two Dynamic `F64` parameters: lane
    /// `i` takes the centre of x cell `i % columns` and y cell `i / columns`, spaced
    /// geometrically for log-scale fields. The axes may have different cell counts. Every other
    /// searchable parameter returns to its default, then all lanes and statistics reset. If any
    /// lane refuses its cell, no lane changes and nothing resets. Returns the row count.
    pub fn sweep(
        &mut self,
        x: &SweepAxis,
        y: &SweepAxis,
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
    fn sweep_axis_is_log(&self, axis: &SweepAxis) -> GymnasiumResult<bool> {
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

    /// Mean completed-episode return of each lane since the last reset or accepted parameter
    /// write; `None` before a lane's first such episode ends.
    pub fn lane_mean_returns(&self) -> impl ExactSizeIterator<Item = Option<f32>> + '_ {
        self.lanes.iter().map(|lane| {
            (lane.completed > 0).then(|| (lane.return_sum / f64::from(lane.completed)) as f32)
        })
    }

    /// Completed episodes of each lane since the last reset or accepted parameter write.
    pub fn lane_episodes(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.lanes.iter().map(|lane| lane.completed)
    }

    /// Current value of one parameter on one lane, by canonical name or alias.
    pub fn param(&self, lane: usize, name: &str) -> Option<f64> {
        let map = self.lanes.get(lane)?.params_map();
        let name = self.schema.field(name).map_or(name, |field| field.name);
        match map.get(name)? {
            InfoValue::F64(value) => Some(*value),
            InfoValue::I64(value) => Some(*value as f64),
            InfoValue::U64(value) => Some(*value as f64),
            InfoValue::Bool(value) => Some(f64::from(u8::from(*value))),
            _ => None,
        }
    }

    /// Render one lane's current frame.
    pub fn scene(&mut self, lane: usize) -> GymnasiumResult<Scene> {
        let lane = self
            .lanes
            .get_mut(lane)
            .ok_or_else(|| GymnasiumError::ValueError(format!("lane {lane} is out of range")))?;
        match lane.render()? {
            RenderOutput::Scene(scene) => Ok(scene),
            other => Err(GymnasiumError::ValueError(format!(
                "expected a scene frame, got {}",
                other.kind_name()
            ))),
        }
    }

    /// Frames per second the environment declares for real-time display (its control rate).
    pub fn render_fps(&self) -> Option<u32> {
        self.lanes.first().and_then(Lane::render_fps)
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
    fn choose(&mut self, lane: usize, policy: &Policy) -> &[f32] {
        self.action.clear();
        let Self {
            lanes,
            action,
            scratch,
            domain,
            short_name,
            ..
        } = self;
        let lane = &mut lanes[lane];
        match policy {
            Policy::Manual(manual) => action.extend_from_slice(manual),
            Policy::Controller => {
                if controller::act(short_name, &lane.obs, &mut lane.memory, scratch, action) {
                    return &self.action;
                }
                sample_action(domain, &mut lane.rng, action);
            }
            Policy::Random => sample_action(domain, &mut lane.rng, action),
        }
        controller::follow(short_name, &lane.obs, action, &mut lane.memory);
        &self.action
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

impl Lane {
    /// Start a new episode, reseeding the environment first when `seed` is given.
    fn reset(&mut self, seed: Option<u64>) -> GymnasiumResult<()> {
        let observation = match (&mut self.env, seed) {
            (LaneEnv::Discrete(env), None) => env.reset()?.observation,
            (LaneEnv::Discrete(env), Some(seed)) => {
                env.reset_with(ResetOptions::new().with_seed(seed))?
                    .observation
            }
            (LaneEnv::Continuous(env), None) => env.reset()?.observation,
            (LaneEnv::Continuous(env), Some(seed)) => {
                env.reset_with(ResetOptions::new().with_seed(seed))?
                    .observation
            }
        };
        self.obs.clear();
        self.obs.extend(observation.iter().copied());
        self.episode_return = 0.0;
        self.episode_steps = 0;
        self.straddles_write = false;
        self.memory.clear();
        Ok(())
    }

    fn step(&mut self, action: &[f32]) -> GymnasiumResult<(f32, bool)> {
        let (observation, reward, terminated) = match &mut self.env {
            LaneEnv::Discrete(env) => {
                let value = action.first().copied().unwrap_or(0.0);
                if !(value.is_finite() && value >= 0.0) {
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be a non-negative integer, got {value}"
                    )));
                }
                let step = env.step(env.discrete_action(value.round() as usize)?)?;
                (step.observation, step.reward, step.terminated)
            }
            LaneEnv::Continuous(env) => {
                let step = env.step(env.continuous_action_values(action.to_vec())?)?;
                (step.observation, step.reward, step.terminated)
            }
        };
        self.obs.clear();
        self.obs.extend(observation.iter().copied());
        Ok((reward, terminated))
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.env {
            LaneEnv::Discrete(env) => env.render(),
            LaneEnv::Continuous(env) => env.render(),
        }
    }

    fn render_fps(&self) -> Option<u32> {
        match &self.env {
            LaneEnv::Discrete(env) => Env::render_fps(env),
            LaneEnv::Continuous(env) => Env::render_fps(env),
        }
    }

    fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match &self.env {
            LaneEnv::Discrete(env) => env.params_map(),
            LaneEnv::Continuous(env) => env.params_map(),
        }
    }

    fn set_params(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.env {
            LaneEnv::Discrete(env) => env.set_params_map(map),
            LaneEnv::Continuous(env) => env.set_params_map(map),
        }
    }
}

/// Centre of `cell` out of `cells` cells along `axis`.
fn axis_value(axis: &SweepAxis, log: bool, cell: usize, cells: usize) -> f64 {
    let t = (cell as f64 + 0.5) / cells as f64;
    if log {
        (axis.low.ln() + t * (axis.high / axis.low).ln()).exp()
    } else {
        axis.low + t * (axis.high - axis.low)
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

/// The canonical name of `name` (which may be an alias) and its typed value for a JavaScript
/// number. Integer fields take integers and boolean fields 0 or 1; anything else, NaN included,
/// is refused rather than converted.
fn param_value(
    schema: ParamSchema,
    name: &str,
    value: f64,
) -> GymnasiumResult<(&'static str, InfoValue)> {
    let field = schema
        .field(name)
        .ok_or_else(|| GymnasiumError::ValueError(format!("unknown parameter {name:?}")))?;
    let kind = field.kind;
    let refuse = || {
        GymnasiumError::ValueError(format!(
            "{name} takes {} values, got {value}",
            kind.as_str()
        ))
    };
    let value = match kind {
        ParamKind::I64 if value.fract() == 0.0 && value.abs() < 9_007_199_254_740_992.0 => {
            InfoValue::I64(value as i64)
        }
        ParamKind::Bool if value.fract() == 0.0 && (0.0..=1.0).contains(&value) => {
            InfoValue::Bool(value > 0.0)
        }
        ParamKind::F64 if value.is_finite() => InfoValue::F64(value),
        _ => return Err(refuse()),
    };
    Ok((field.name, value))
}

/// Packed primitive tags; see [`pack_scene`].
pub const TAG_LINE: f32 = 0.0;
pub const TAG_CIRCLE: f32 = 1.0;
pub const TAG_RECT: f32 = 2.0;
pub const TAG_POLYGON: f32 = 3.0;

/// Append `scene` to `out` as `[count, primitive...]`, where each primitive is its tag followed by
/// its fields and then its RGBA colour as four `0..=255` values:
///
/// - line: `0, x1, y1, x2, y2, width, r, g, b, a`
/// - circle: `1, x, y, radius, r, g, b, a`
/// - rect: `2, x, y, width, height, r, g, b, a` (centre and full size)
/// - polygon: `3, n, x1, y1, ..., xn, yn, r, g, b, a` (possibly concave)
///
/// Coordinates stay in the Scene's normalized `[-1, 1]` space with +y up.
pub fn pack_scene(scene: &Scene, out: &mut Vec<f32>) {
    out.push(scene.primitives.len() as f32);
    for primitive in &scene.primitives {
        let color = match primitive {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => {
                out.extend([TAG_LINE, *x1, *y1, *x2, *y2, *width]);
                color
            }
            Primitive::Circle {
                x,
                y,
                radius,
                color,
            } => {
                out.extend([TAG_CIRCLE, *x, *y, *radius]);
                color
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                color,
            } => {
                out.extend([TAG_RECT, *x, *y, *width, *height]);
                color
            }
            Primitive::Polygon { points, color } => {
                out.extend([TAG_POLYGON, points.len() as f32]);
                out.extend(points.iter().flat_map(|(x, y)| [*x, *y]));
                color
            }
        };
        out.extend(color.map(f32::from));
    }
}

/// Deterministic, dependency-free generator for random actions and parameter draws.
#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    /// The random-action stream of the lane seeded with `seed`.
    fn for_actions(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

fn js_error(error: &GymnasiumError) -> JsError {
    JsError::new(&error.to_string())
}

fn json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ch if u32::from(ch) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(ch));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

fn json_number(out: &mut String, value: f64) {
    if value.is_finite() {
        let _ = write!(out, "{value}");
    } else {
        out.push_str("null");
    }
}

/// The published parameter schema as JSON for the page's controls.
pub fn schema_json(schema: ParamSchema) -> String {
    let mut out = String::from("[");
    for (index, field) in schema.fields().iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        json_string(&mut out, field.name);
        out.push_str(",\"kind\":");
        json_string(&mut out, field.kind.as_str());
        out.push_str(",\"mutability\":");
        json_string(&mut out, field.mutability.as_str());
        out.push_str(",\"scale\":");
        json_string(&mut out, field.scale.as_str());
        out.push_str(",\"doc\":");
        json_string(&mut out, field.doc);
        for (key, value) in [
            ("default", field.default),
            ("domain_low", field.domain.0),
            ("domain_high", field.domain.1),
            ("range_low", field.default_range.0),
            ("range_high", field.default_range.1),
        ] {
            let _ = write!(out, ",\"{key}\":");
            json_number(&mut out, value);
        }
        out.push('}');
    }
    out.push(']');
    out
}

#[wasm_bindgen(start)]
pub fn start() {
    console_error_panic_hook::set_once();
}

/// Short names of the environments this build can construct, in page order.
#[wasm_bindgen(js_name = environmentIds)]
pub fn environment_ids() -> Vec<String> {
    ENVIRONMENTS
        .iter()
        .map(|(short, _)| (*short).to_owned())
        .collect()
}

/// JavaScript handle for a [`Swarm`].
#[wasm_bindgen(js_name = Swarm)]
pub struct WebSwarm {
    inner: Swarm,
    packed: Vec<f32>,
}

#[wasm_bindgen(js_class = Swarm)]
impl WebSwarm {
    #[wasm_bindgen(constructor)]
    pub fn new(env: &str, lanes: u32, seed: u32) -> Result<WebSwarm, JsError> {
        let inner = Swarm::new(env, lanes as usize, u64::from(seed)).map_err(|e| js_error(&e))?;
        Ok(Self {
            inner,
            packed: Vec::new(),
        })
    }

    /// Step every lane `repeat` times. `policy` is `"random"`, `"controller"` or `"manual"`; a
    /// manual step applies `action` to every lane.
    pub fn step(&mut self, policy: &str, action: &[f32], repeat: u32) -> Result<(), JsError> {
        let policy = match policy {
            "random" => Policy::Random,
            "controller" => Policy::Controller,
            "manual" => Policy::Manual(action.to_vec()),
            other => return Err(JsError::new(&format!("unknown policy {other:?}"))),
        };
        for _ in 0..repeat {
            self.inner.step(&policy).map_err(|e| js_error(&e))?;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), JsError> {
        self.inner.reset().map_err(|e| js_error(&e))
    }

    /// The first `max_lanes` lanes' current frames, each packed by `pack_scene`, preceded by the
    /// number of lanes packed.
    pub fn scenes(&mut self, max_lanes: u32) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }

    /// [`WebSwarm::scenes`] written over the start of `out` when it is long enough, else into a
    /// new array, so a caller painting every frame can reuse its buffers. Returns the array
    /// written, which may run past the frames it holds.
    #[wasm_bindgen(js_name = scenesInto)]
    pub fn scenes_into(
        &mut self,
        max_lanes: u32,
        out: Option<js_sys::Float32Array>,
    ) -> Result<js_sys::Float32Array, JsError> {
        self.pack_scenes(max_lanes)?;
        let len = self.packed.len() as u32;
        match out {
            Some(out) if out.length() >= len => {
                out.subarray(0, len).copy_from(&self.packed);
                Ok(out)
            }
            _ => Ok(js_sys::Float32Array::from(self.packed.as_slice())),
        }
    }

    /// Aspect ratio (width / height) of lane 0's frame.
    #[wasm_bindgen(js_name = aspectRatio)]
    pub fn aspect_ratio(&mut self) -> Result<f32, JsError> {
        Ok(self.inner.scene(0).map_err(|e| js_error(&e))?.aspect_ratio)
    }

    pub fn observation(&self, lane: u32) -> Vec<f32> {
        self.inner
            .observation(lane as usize)
            .map(<[f32]>::to_vec)
            .unwrap_or_default()
    }

    #[wasm_bindgen(js_name = episodeReturn)]
    pub fn episode_return(&self, lane: u32) -> f32 {
        self.inner.episode_return(lane as usize).unwrap_or(0.0)
    }

    /// `lane`'s last step as `[reward, terminated, truncated, episode step, action...]`, flags as
    /// 0 or 1; empty before its first step since construction or the last reset.
    #[wasm_bindgen(js_name = lastTransition)]
    pub fn last_transition(&self, lane: u32) -> Vec<f64> {
        let Some(last) = self.inner.last_transition(lane as usize) else {
            return Vec::new();
        };
        let mut out = vec![
            f64::from(last.reward),
            f64::from(u8::from(last.terminated)),
            f64::from(u8::from(last.truncated)),
            last.episode_step as f64,
        ];
        out.extend(last.action.iter().copied().map(f64::from));
        out
    }

    /// One byte per lane, for the first `max_lanes` lanes: 1 when [`Swarm::fresh`] holds.
    #[wasm_bindgen(js_name = freshLanes)]
    pub fn fresh_lanes(&self, max_lanes: u32) -> Vec<u8> {
        let lanes = self.inner.lanes().min(max_lanes as usize);
        (0..lanes)
            .map(|lane| u8::from(self.inner.fresh(lane).unwrap_or(true)))
            .collect()
    }

    #[wasm_bindgen(js_name = recentReturns)]
    pub fn recent_returns(&self) -> Vec<f32> {
        self.inner.recent_returns().collect()
    }

    /// Environment steps taken since construction or the last reset. `f64` keeps it exact in JS.
    #[wasm_bindgen(js_name = totalSteps)]
    pub fn total_steps(&self) -> f64 {
        self.inner.total_steps() as f64
    }

    pub fn episodes(&self) -> f64 {
        self.inner.episodes() as f64
    }

    pub fn lanes(&self) -> u32 {
        self.inner.lanes() as u32
    }

    #[wasm_bindgen(js_name = envId)]
    pub fn env_id(&self) -> String {
        self.inner.env_id().to_owned()
    }

    /// Declared real-time rate, or 0 when the environment declares none.
    #[wasm_bindgen(js_name = renderFps)]
    pub fn render_fps(&self) -> u32 {
        self.inner.render_fps().unwrap_or(0)
    }

    #[wasm_bindgen(js_name = discreteActions)]
    pub fn discrete_actions(&self) -> u32 {
        self.inner.discrete_actions() as u32
    }

    #[wasm_bindgen(js_name = actionBounds)]
    pub fn action_bounds(&self) -> Vec<f32> {
        self.inner.action_bounds()
    }

    #[wasm_bindgen(js_name = schemaJson)]
    pub fn schema_json(&self) -> String {
        schema_json(self.inner.schema())
    }

    /// See [`Swarm::set_param`]; returns the canonical name, so an alias is recorded once.
    #[wasm_bindgen(js_name = setParam)]
    pub fn set_param(&mut self, name: &str, value: f64) -> Result<String, JsError> {
        self.inner
            .set_param(name, value)
            .map(str::to_owned)
            .map_err(|e| js_error(&e))
    }

    /// See [`Swarm::randomize`]; `spread` is a finite number, clamped to `[0, 1]`, and `roll` a
    /// JavaScript integer below 2^53.
    pub fn randomize(&mut self, spread: f64, roll: f64) -> Result<(), JsError> {
        if !spread.is_finite() {
            return Err(JsError::new(&format!(
                "spread must be a finite number, got {spread}"
            )));
        }
        if !(roll.is_finite()
            && roll >= 0.0
            && roll.fract() == 0.0
            && roll < 9_007_199_254_740_992.0)
        {
            return Err(JsError::new(&format!(
                "roll must be a non-negative integer, got {roll}"
            )));
        }
        self.inner
            .randomize(spread, roll as u64)
            .map_err(|e| js_error(&e))
    }

    /// Lane 0's current value of `name`, or NaN when unknown.
    pub fn param(&self, name: &str) -> f64 {
        self.inner.param(0, name).unwrap_or(f64::NAN)
    }

    /// `lane`'s current value of `name`, or NaN when unknown.
    #[wasm_bindgen(js_name = laneParam)]
    pub fn lane_param(&self, lane: u32, name: &str) -> f64 {
        self.inner.param(lane as usize, name).unwrap_or(f64::NAN)
    }

    /// Grid the lanes `columns` cells wide over two parameters; see [`Swarm::sweep`]. Returns
    /// the row count.
    #[allow(clippy::too_many_arguments)]
    pub fn sweep(
        &mut self,
        x: &str,
        x_low: f64,
        x_high: f64,
        y: &str,
        y_low: f64,
        y_high: f64,
        columns: u32,
    ) -> Result<u32, JsError> {
        let rows = self
            .inner
            .sweep(
                &SweepAxis {
                    name: x,
                    low: x_low,
                    high: x_high,
                },
                &SweepAxis {
                    name: y,
                    low: y_low,
                    high: y_high,
                },
                columns as usize,
            )
            .map_err(|e| js_error(&e))?;
        Ok(rows as u32)
    }

    /// Each lane's mean completed-episode return since the last reset or accepted parameter
    /// write, NaN before its first.
    #[wasm_bindgen(js_name = laneMeanReturns)]
    pub fn lane_mean_returns(&self) -> Vec<f32> {
        self.inner
            .lane_mean_returns()
            .map(|mean| mean.unwrap_or(f32::NAN))
            .collect()
    }

    /// Each lane's completed episodes since the last reset or accepted parameter write.
    #[wasm_bindgen(js_name = laneEpisodes)]
    pub fn lane_episodes(&self) -> Vec<u32> {
        self.inner.lane_episodes().collect()
    }

    /// One lane's current frame, packed like [`WebSwarm::scenes`] with a count of 1.
    #[wasm_bindgen(js_name = sceneOf)]
    pub fn scene_of(&mut self, lane: u32) -> Result<js_sys::Float32Array, JsError> {
        self.packed.clear();
        self.packed.push(1.0);
        let scene = self.inner.scene(lane as usize).map_err(|e| js_error(&e))?;
        pack_scene(&scene, &mut self.packed);
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
    }
}

impl WebSwarm {
    /// Pack the first `max_lanes` lanes' frames into `self.packed`, preceded by their count.
    fn pack_scenes(&mut self, max_lanes: u32) -> Result<(), JsError> {
        self.packed.clear();
        let lanes = self.inner.lanes().min(max_lanes as usize);
        self.packed.push(lanes as f32);
        for lane in 0..lanes {
            let scene = self.inner.scene(lane).map_err(|e| js_error(&e))?;
            pack_scene(&scene, &mut self.packed);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_environment_builds_steps_and_renders() {
        for (short, id) in ENVIRONMENTS {
            for policy in [Policy::Random, Policy::Controller] {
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
        assert!(Swarm::new("no_such_env", 1, 0).is_err());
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
        let limit = swarm.max_episode_steps.unwrap();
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
        let limit = swarm.max_episode_steps.unwrap();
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
                        &lane.obs,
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

    #[test]
    fn schema_json_is_well_formed_for_every_environment() {
        for (short, _) in ENVIRONMENTS {
            let swarm = Swarm::new(short, 1, 0).unwrap();
            let json = schema_json(swarm.schema());
            assert!(json.starts_with('[') && json.ends_with(']'), "{json}");
            assert_eq!(
                json.matches("\"name\":").count(),
                swarm.schema().len(),
                "{short}"
            );
        }
    }

    /// Mirrors the Rust snippet shown on the page, so the page cannot advertise code that stops
    /// compiling.
    #[test]
    fn page_rust_snippet_runs() -> GymnasiumResult<()> {
        use gymnasium::envs::{CartPoleConfig, CartPoleEnv};

        let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(42))?;
        let _reset = env.reset()?;
        let step = env.step(CartPoleEnv::action(1)?)?;
        assert!(step.reward > 0.0 && !step.terminated);
        Ok(())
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
        // MountainCar -200 and Acrobot -500, so beating those bounds means every lane reached
        // the goal.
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
