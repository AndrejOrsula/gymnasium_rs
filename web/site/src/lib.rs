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
    RenderOutput, Scene,
};
use wasm_bindgen::prelude::*;

/// Most lanes one swarm may hold; bounds per-frame work and memory.
pub const MAX_LANES: usize = 1024;
/// Completed-episode returns retained for the page's statistics.
const RECENT_RETURNS: usize = 128;

/// Short catalog names the page uses, with their canonical IDs.
pub const ENVIRONMENTS: &[(&str, &str)] = &[
    ("cartpole", "rs/classic_control/cart_pole"),
    ("mountaincar", "rs/classic_control/mountain_car"),
    ("acrobot", "rs/classic_control/acrobot"),
    ("pendulum", "rs/classic_control/pendulum"),
    (
        "mountaincarcontinuous",
        "rs/classic_control/mountain_car_continuous",
    ),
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
    obs: Vec<f32>,
    episode_return: f32,
    episode_steps: u64,
}

/// A batch of independent environments of one catalog row.
pub struct Swarm {
    short_name: &'static str,
    env_id: String,
    domain: ActionDomain,
    schema: ParamSchema,
    max_episode_steps: Option<u64>,
    lanes: Vec<Lane>,
    rng: SplitMix64,
    total_steps: u64,
    episodes: u64,
    recent_returns: VecDeque<f32>,
    scratch: Vec<f32>,
}

impl Swarm {
    /// Build `lanes` environments of `env` (short name, canonical ID or alias), seeding lane `i`
    /// with `seed + i`, and reset them all.
    pub fn new(env: &str, lanes: usize, seed: u64) -> GymnasiumResult<Self> {
        if lanes == 0 || lanes > MAX_LANES {
            return Err(GymnasiumError::ValueError(format!(
                "lane count must be in 1..={MAX_LANES}, got {lanes}"
            )));
        }
        let (short_name, _) = resolve(env)?;
        let catalog = NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor(resolve(env)?.1)?;
        let env_id = descriptor.id().to_owned();
        let domain = action_domain(descriptor.action_schema())?;
        let kind = descriptor.action_kind();
        let mut built = Vec::with_capacity(lanes);
        for lane in 0..lanes {
            let cfg = NativeEnvConfig::new(env_id.clone())
                .with_seed(seed.wrapping_add(lane as u64))
                .with_render_mode(RenderMode::Scene);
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
                obs: Vec::new(),
                episode_return: 0.0,
                episode_steps: 0,
            };
            lane.reset()?;
            built.push(lane);
        }
        Ok(Self {
            short_name,
            max_episode_steps: descriptor.spec().max_episode_steps(),
            schema: descriptor.params_schema(),
            env_id,
            domain,
            lanes: built,
            rng: SplitMix64(seed ^ 0x9E37_79B9_7F4A_7C15),
            total_steps: 0,
            episodes: 0,
            recent_returns: VecDeque::with_capacity(RECENT_RETURNS),
            scratch: Vec::new(),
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

    /// Step every lane once. Lanes that terminate, or reach the registered episode limit, record
    /// their return and reset before the call returns.
    pub fn step(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        if let Policy::Manual(action) = policy {
            self.check_manual(action)?;
        }
        for index in 0..self.lanes.len() {
            let action = self.choose(index, policy);
            let lane = &mut self.lanes[index];
            let (reward, terminated) = lane.step(&action)?;
            lane.episode_return += reward;
            lane.episode_steps += 1;
            self.total_steps += 1;
            let truncated = self
                .max_episode_steps
                .is_some_and(|limit| lane.episode_steps >= limit);
            if terminated || truncated {
                if self.recent_returns.len() == RECENT_RETURNS {
                    self.recent_returns.pop_front();
                }
                self.recent_returns.push_back(lane.episode_return);
                self.episodes += 1;
                lane.reset()?;
            }
        }
        Ok(())
    }

    /// Reset every lane and clear the statistics.
    pub fn reset(&mut self) -> GymnasiumResult<()> {
        for lane in &mut self.lanes {
            lane.reset()?;
        }
        self.total_steps = 0;
        self.episodes = 0;
        self.recent_returns.clear();
        Ok(())
    }

    /// The environment's published parameter schema.
    pub fn schema(&self) -> ParamSchema {
        self.schema
    }

    /// Write one parameter on every lane. The environments validate the value and refuse Static
    /// fields; nothing is clamped here.
    pub fn set_param(&mut self, name: &str, value: f64) -> GymnasiumResult<()> {
        let map = BTreeMap::from([(name.to_owned(), param_value(self.schema, name, value)?)]);
        for lane in &mut self.lanes {
            lane.set_params(&map)?;
        }
        Ok(())
    }

    /// Give each lane its own values for every Dynamic `F64` field, drawn uniformly from the
    /// schema's default randomization range. `spread` in `[0, 1]` shrinks that range around the
    /// default, so 0 restores the defaults.
    pub fn randomize(&mut self, spread: f64) -> GymnasiumResult<()> {
        let spread = spread.clamp(0.0, 1.0);
        for index in 0..self.lanes.len() {
            let mut map = BTreeMap::new();
            for field in self.schema.searchable_fields() {
                let (low, high) = field.default_range;
                let low = field.default + (low - field.default) * spread;
                let high = field.default + (high - field.default) * spread;
                let value = low + (high - low) * self.rng.unit();
                map.insert(field.name.to_owned(), InfoValue::F64(value));
            }
            self.lanes[index].set_params(&map)?;
        }
        Ok(())
    }

    /// Current value of one parameter on one lane.
    pub fn param(&self, lane: usize, name: &str) -> Option<f64> {
        let map = self.lanes.get(lane)?.params_map();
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

    fn check_manual(&self, action: &[f32]) -> GymnasiumResult<()> {
        let expected = match &self.domain {
            ActionDomain::Discrete { .. } => 1,
            ActionDomain::Box { low, .. } => low.len(),
        };
        if action.len() == expected {
            Ok(())
        } else {
            Err(GymnasiumError::ValueError(format!(
                "{} expects {expected} action value(s), got {}",
                self.env_id,
                action.len()
            )))
        }
    }

    fn choose(&mut self, lane: usize, policy: &Policy) -> Vec<f32> {
        match policy {
            Policy::Manual(action) => action.clone(),
            Policy::Controller => controller::act(self.short_name, &self.lanes[lane].obs)
                .unwrap_or_else(|| {
                    self.scratch.clear();
                    self.sample_into_scratch();
                    self.scratch.clone()
                }),
            Policy::Random => {
                self.scratch.clear();
                self.sample_into_scratch();
                self.scratch.clone()
            }
        }
    }

    fn sample_into_scratch(&mut self) {
        match &self.domain {
            ActionDomain::Discrete { start, n } => {
                let pick = start + ((self.rng.next() % (*n as u64)) as usize);
                self.scratch.push(pick as f32);
            }
            ActionDomain::Box { low, high } => {
                for (low, high) in low.iter().zip(high) {
                    let unit = self.rng.unit() as f32;
                    self.scratch.push(low + (high - low) * unit);
                }
            }
        }
    }
}

impl Lane {
    fn reset(&mut self) -> GymnasiumResult<()> {
        let observation = match &mut self.env {
            LaneEnv::Discrete(env) => env.reset()?.observation,
            LaneEnv::Continuous(env) => env.reset()?.observation,
        };
        self.obs.clear();
        self.obs.extend(observation.iter().copied());
        self.episode_return = 0.0;
        self.episode_steps = 0;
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

fn param_value(schema: ParamSchema, name: &str, value: f64) -> GymnasiumResult<InfoValue> {
    let index = schema
        .index_of(name)
        .ok_or_else(|| GymnasiumError::ValueError(format!("unknown parameter {name:?}")))?;
    Ok(match schema.fields()[index].kind {
        ParamKind::I64 => InfoValue::I64(value.round() as i64),
        ParamKind::Bool => InfoValue::Bool(value >= 0.5),
        ParamKind::F64 => InfoValue::F64(value),
    })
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
struct SplitMix64(u64);

impl SplitMix64 {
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

/// Canonical IDs of the environments this build can construct, in page order.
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

    /// Every lane's current frame, each packed by `pack_scene`, preceded by the lane count.
    pub fn scenes(&mut self, max_lanes: u32) -> Result<js_sys::Float32Array, JsError> {
        self.packed.clear();
        let lanes = self.inner.lanes().min(max_lanes as usize);
        self.packed.push(lanes as f32);
        for lane in 0..lanes {
            let scene = self.inner.scene(lane).map_err(|e| js_error(&e))?;
            pack_scene(&scene, &mut self.packed);
        }
        Ok(js_sys::Float32Array::from(self.packed.as_slice()))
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

    #[wasm_bindgen(js_name = setParam)]
    pub fn set_param(&mut self, name: &str, value: f64) -> Result<(), JsError> {
        self.inner.set_param(name, value).map_err(|e| js_error(&e))
    }

    pub fn randomize(&mut self, spread: f64) -> Result<(), JsError> {
        self.inner.randomize(spread).map_err(|e| js_error(&e))
    }

    /// Lane 0's current value of `name`, or NaN when unknown.
    pub fn param(&self, name: &str) -> f64 {
        self.inner.param(0, name).unwrap_or(f64::NAN)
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
        swarm.randomize(1.0).unwrap();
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
        swarm.randomize(0.0).unwrap();
        assert_eq!(swarm.param(0, "length"), Some(field.default));
        assert!(swarm.set_param("no_such_param", 1.0).is_err());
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

    fn mean_return(short: &str, policy: &Policy) -> f32 {
        let mut swarm = Swarm::new(short, 8, 11).unwrap();
        while swarm.episodes() < 8 {
            swarm.step(policy).unwrap();
        }
        let returns: Vec<f32> = swarm.recent_returns().collect();
        returns.iter().sum::<f32>() / returns.len() as f32
    }

    #[test]
    fn controllers_beat_random_and_reach_their_goals() {
        // Minimum mean return per environment. Episode-limit returns are CartPole 500,
        // MountainCar -200 and Acrobot -500, so beating those bounds means the goal was reached.
        for (short, minimum) in [
            ("cartpole", 475.0),
            ("mountaincar", -200.0),
            ("acrobot", -500.0),
            ("pendulum", -400.0),
            ("mountaincarcontinuous", 50.0),
            ("pointmass", f32::NEG_INFINITY),
        ] {
            let controlled = mean_return(short, &Policy::Controller);
            let random = mean_return(short, &Policy::Random);
            println!("{short}: controller {controlled:.1}, random {random:.1}");
            assert!(controlled > minimum, "{short}: {controlled} <= {minimum}");
            assert!(
                controlled > random,
                "{short}: {controlled} <= random {random}"
            );
        }
    }
}
