//! Device-task rows: single-agent environments written for lane-parallel hardware. Each row's
//! whole episode state is one flat `f32` row in the layout its resident CubeCL kernels hold, and
//! every random draw is a counter hash of the episode key, so the host implementation here is a
//! scalar transcription of the device step over the same values.
//!
//! # Rows
//!
//! - `rs/maze/beacon`, `rs/maze/keys`, `rs/maze/recall` ([`maze`]): first-person navigation of
//!   a procedural maze generated from the episode key, observed as a raycast `[3, 32, 32]` image:
//!   reach a glowing goal; collect a key and then the exit; or remember a colour cue shown at the
//!   start to pick the matching one of two goals.
//! - `rs/fields/fluid_herding` ([`fluid_herding`]): steer a jet in a 2D incompressible fluid to
//!   herd a cloud of tracer particles into a target zone.
//! - `rs/fields/wildfire` ([`wildfire`]): move a crew that clears firebreaks while a stochastic,
//!   wind-driven fire spreads through a fuel grid.
//! - `rs/fields/pattern_sculpting` ([`pattern_sculpting`]): brush reagent into a Gray-Scott
//!   reaction-diffusion medium to grow a target shape.
//! - `rs/fields/cell_garden` ([`cell_garden`]): plant and clear cells of a Life-like automaton
//!   to keep a garden region alive while weeds seed themselves around it.
//! - `rs/fields/echo_locate` ([`echo_locate`]): emit pings into a 2D wave field and listen with
//!   four microphones to find a hidden reflector.
//! - `rs/swarm/shepherd` ([`shepherd`]): drive a flock of 48 sheep into a pen with one dog.
//! - `rs/meta/hidden_lander` ([`hidden_lander`]): land a craft whose gravity, wind and thrust
//!   are redrawn, unobserved, every episode.
//!
//! # Layout and randomness
//!
//! Every state row starts with the same header: [`TERMINAL`] (1 once the episode reached a
//! terminal state), the episode key's low and high 16 bits ([`KEY_LOW`], [`KEY_HIGH`], exact in
//! `f32`) and the step index [`STEP`]. An episode is a pure function of its key, its parameters
//! and its actions: the start state comes from [`DeviceTask::spawn`] and each in-episode draw
//! from [`hash3`] of the key, the step and a draw index. The host samples a key per episode from
//! the environment's stream (pinnable through the `key` reset field); the resident kernels derive
//! it from the seed, lane and episode counter as [`resident_key`] does.
//!
//! The arithmetic is `f32` throughout (WGSL has no `f64`), so host and device agree to rounding,
//! not bit for bit: GPU compilers may fuse multiplies and adds, and `sin`, `cos`, `exp` and
//! `sqrt` are not correctly rounded on every device.

pub mod cell_garden;
pub mod echo_locate;
pub mod fluid_herding;
pub mod hidden_lander;
pub mod maze;
pub mod pattern_sculpting;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod resident;
pub mod shepherd;
pub mod wildfire;

pub use cell_garden::{
    CELL_GARDEN_ID, CellGarden, CellGardenConfig, CellGardenEnv, CellGardenParams, CellGardenState,
};
pub use echo_locate::{
    ECHO_LOCATE_ID, EchoLocate, EchoLocateConfig, EchoLocateEnv, EchoLocateParams, EchoLocateState,
};
pub use fluid_herding::{
    FLUID_HERDING_ID, FluidHerding, FluidHerdingConfig, FluidHerdingEnv, FluidHerdingParams,
    FluidHerdingState,
};
pub use hidden_lander::{
    HIDDEN_LANDER_ID, HiddenLander, HiddenLanderConfig, HiddenLanderEnv, HiddenLanderParams,
    HiddenLanderState,
};
pub use maze::{
    MAZE_BEACON_ID, MAZE_KEYS_ID, MAZE_RECALL_ID, MazeBeacon, MazeBeaconConfig, MazeBeaconEnv,
    MazeBeaconParams, MazeBeaconState, MazeKeys, MazeKeysConfig, MazeKeysEnv, MazeKeysParams,
    MazeKeysState, MazeRecall, MazeRecallConfig, MazeRecallEnv, MazeRecallParams, MazeRecallState,
};
pub use pattern_sculpting::{
    PATTERN_SCULPTING_ID, PatternSculpting, PatternSculptingConfig, PatternSculptingEnv,
    PatternSculptingParams, PatternSculptingState,
};
pub use shepherd::{
    SHEPHERD_ID, Shepherd, ShepherdConfig, ShepherdEnv, ShepherdParams, ShepherdState,
};
pub use wildfire::{
    WILDFIRE_ID, Wildfire, WildfireConfig, WildfireEnv, WildfireParams, WildfireState,
};

use std::fmt::Debug;
use std::marker::PhantomData;

use gymnasium_core::{
    EnvParams, GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Scene,
};
use rand::RngExt;
use rand::rngs::StdRng;

use crate::task_env::{HostTask, HostTaskActions};
use crate::task_params::ResetState;

/// State slot: 1 once the episode reached a terminal state, else 0.
pub const TERMINAL: usize = 0;
/// State slot: the episode key's low 16 bits.
pub const KEY_LOW: usize = 1;
/// State slot: the episode key's high 16 bits.
pub const KEY_HIGH: usize = 2;
/// State slot: the number of steps taken in the episode.
pub const STEP: usize = 3;
/// Slots every state row starts with.
pub const HEADER: usize = 4;

/// The resident kernels' murmur3 finalizer (`hash_draw`'s mixing, without the draw).
#[must_use]
pub const fn mix(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

/// The 32-bit counter hash every in-episode draw uses: `mix(key ^ mix(a · φ ^ b))`.
#[must_use]
pub const fn hash3(key: u32, a: u32, b: u32) -> u32 {
    mix(key ^ mix(a.wrapping_mul(0x9e37_79b9) ^ b))
}

/// A uniform draw in `[lo, lo + span)` from a hashed counter: the host twin of the resident
/// kernels' `hash_draw`, operation for operation (24 retained bits).
#[must_use]
pub fn draw(counter: u32, lo: f32, span: f32) -> f32 {
    let masked = mix(counter) & 0x00ff_ffff;
    lo + (masked as f32 / 16_777_216.0) * span
}

/// A uniform draw in `[0, 1)` from an already mixed hash (24 retained bits).
#[must_use]
pub fn unit(hash: u32) -> f32 {
    (hash & 0x00ff_ffff) as f32 / 16_777_216.0
}

/// The episode key the resident kernels give lane `lane`'s `episode`-th episode under the folded
/// `u32` seed `seed`: the same base every resident row derives its reset draws from.
#[must_use]
pub const fn resident_key(seed: u32, lane: u32, episode: u32) -> u32 {
    seed ^ lane.wrapping_mul(2_654_435_761) ^ episode.wrapping_mul(40_503)
}

/// The key stored in a state row's header.
#[must_use]
pub fn key_of(state: &[f32]) -> u32 {
    (state[KEY_LOW] as u32) | ((state[KEY_HIGH] as u32) << 16)
}

/// Write the header of a fresh episode with `key` and return the rest of the row zeroed.
pub fn start_row(key: u32, state: &mut [f32]) {
    state.fill(0.0);
    state[KEY_LOW] = (key & 0xffff) as f32;
    state[KEY_HIGH] = (key >> 16) as f32;
}

/// `value` clamped into `[low, high]`, NaN to `low` (the kernels' nested `select` clamp).
#[must_use]
pub fn clamp(value: f32, low: f32, high: f32) -> f32 {
    if value > high {
        high
    } else if value >= low {
        value
    } else {
        low
    }
}

/// A row's action elements as the kernels read them: one `f32` per element (a discrete action
/// is its index).
pub trait LaneAction: Copy {
    /// The element as an `f32`.
    fn lane_value(self) -> f32;
}

impl LaneAction for usize {
    fn lane_value(self) -> f32 {
        self as f32
    }
}

impl LaneAction for f32 {
    fn lane_value(self) -> f32 {
        self
    }
}

/// One device-task row: a flat `f32` state row, its key-driven start, its step and its
/// observation, each a scalar transcription of the row's resident kernel.
///
/// The trait is public so it can bound the public environment type, but callers name the
/// concrete row types (`FluidHerdingEnv`, ...), never implement or call it.
pub trait DeviceTask: Copy + Debug + PartialEq + Send + Sync + 'static {
    /// The row's parameters; the kernels read them as one `f32` row in schema order.
    type Params: EnvParams + Copy + PartialEq + Debug + Default + Send + Sync;
    /// The row's action kind.
    type Actions: HostTaskActions<Elem: LaneAction>;
    /// The state row's width, header included.
    const STATE_DIM: usize;

    /// Registration ID.
    const ID: &'static str;
    /// Display name, prefixing every message.
    const NAME: &'static str;
    /// Per-step observation shape.
    const OBSERVATION_SHAPE: &'static [usize];
    /// Values in one observation.
    const OBSERVATION_LEN: usize;
    /// Inclusive bounds of every observation value.
    const OBSERVATION_BOUNDS: (f32, f32);
    /// Registered episode limit.
    const MAX_EPISODE_STEPS: u64;
    /// Nominal serial cost of one host lane-step at the default parameters, in nanoseconds.
    const LANE_STEP_NS: u64;
    /// Inclusive reward bounds, when known.
    const REWARD_RANGE: (Option<f64>, Option<f64>);
    /// Decisions per second of simulated time.
    const FRAME_RATE: u32;
    /// Rendered frame size, `(width, height)`.
    const RENDER_SIZE: (usize, usize);

    /// Fill `state` (`STATE_DIM` values) with the start of the episode keyed `key`.
    fn spawn(key: u32, state: &mut [f32]);

    /// Advance one decision: read `state`, write the next row to `next` (which holds a copy of
    /// `state` on entry) and return the reward. `params` is the parameter row in schema order;
    /// `action` holds one value per action element.
    fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32;

    /// Write the observation of `state` (`OBSERVATION_LEN` values).
    fn observe(state: &[f32], out: &mut [f32]);

    /// Task-specific info keys of `state`.
    fn info(state: &[f32], info: &mut Info);

    /// A plain-text description of `state`.
    fn text(state: &[f32]) -> String;

    /// The scene of an observation that passed the layer's shape, finiteness and bound checks.
    fn scene_from_observation(params: &Self::Params, observation: &[f32]) -> Option<Scene>;

    /// Why a finite pinned state row cannot be stepped (a coordinate the step indexes the grid
    /// with is out of range), or `None` when it can. Spawned rows always pass.
    fn invalid(_state: &[f32]) -> Option<&'static str> {
        None
    }
}

/// Whether `state[slot]` is a whole number in `[0, high]`: a grid index the step uses.
pub(crate) fn whole_in(state: &[f32], slot: usize, high: usize) -> bool {
    let value = state[slot];
    value.fract() == 0.0 && (0.0..=high as f32).contains(&value)
}

/// The episode state of a device-task row: its flat `f32` row, `S` = [`DeviceTask::STATE_DIM`]
/// values.
///
/// Its only reset field is `key`: an episode starts as a pure function of its key.
pub struct DeviceState<T, const S: usize> {
    /// The state row, laid out as the row's resident kernel holds it.
    pub values: [f32; S],
    task: PhantomData<T>,
}

impl<T, const S: usize> DeviceState<T, S> {
    /// The state row of the episode keyed `key`.
    #[must_use]
    pub fn spawned(key: u32) -> Self
    where
        T: DeviceTask,
    {
        let mut values = [0.0; S];
        T::spawn(key, &mut values);
        Self {
            values,
            task: PhantomData,
        }
    }

    /// The episode key.
    #[must_use]
    pub fn key(&self) -> u32 {
        key_of(&self.values)
    }

    /// The steps taken in the episode.
    #[must_use]
    pub fn steps(&self) -> u32 {
        self.values[STEP] as u32
    }
}

impl<T, const S: usize> Clone for DeviceState<T, S> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T, const S: usize> Copy for DeviceState<T, S> {}

impl<T, const S: usize> PartialEq for DeviceState<T, S> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<T, const S: usize> Debug for DeviceState<T, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceState")
            .field("key", &key_of(&self.values))
            .field("terminal", &(self.values[TERMINAL] > 0.5))
            .field("steps", &self.values[STEP])
            .field("values", &&self.values[HEADER..])
            .finish()
    }
}

/// Glue between a device-task row and the host engine; implemented once per row through
/// the crate-private `device_row!` macro.
pub trait DeviceRow: DeviceTask {
    /// The row's episode state type.
    type State: ResetState<Params = Self::Params> + AsRef<[f32]> + AsMut<[f32]>;
}

impl<T: DeviceTask, const S: usize> AsRef<[f32]> for DeviceState<T, S> {
    fn as_ref(&self) -> &[f32] {
        &self.values
    }
}

impl<T: DeviceTask, const S: usize> AsMut<[f32]> for DeviceState<T, S> {
    fn as_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }
}

impl<T: DeviceTask, const S: usize> ResetState for DeviceState<T, S> {
    type Params = T::Params;
    const ENV_NAME: &'static str = T::NAME;
    const FIELD_NAMES: &'static [&'static str] = &["key"];

    fn from_fields(values: &[f64]) -> Option<Self> {
        let [key] = *values else {
            return None;
        };
        if key.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&key) {
            Some(Self::spawned(key as u32))
        } else {
            None
        }
    }

    fn validate(&self, _params: &T::Params) -> GymnasiumResult<()> {
        if !self.values.iter().all(|value| value.is_finite()) {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "{}: state values must be finite",
                T::NAME
            )));
        }
        match T::invalid(&self.values) {
            None => Ok(()),
            Some(reason) => Err(GymnasiumError::InvalidConfigError(format!(
                "{}: {reason}",
                T::NAME
            ))),
        }
    }
}

/// The host engine's view of a device-task row (see the [module documentation](self)).
#[derive(Debug)]
pub struct Device<T>(PhantomData<T>);

impl<T: DeviceRow> HostTask for Device<T> {
    type Params = T::Params;
    type State = T::State;
    type Actions = T::Actions;

    const ID: &'static str = T::ID;
    const NAME: &'static str = T::NAME;
    const OBSERVATION_SHAPE: &'static [usize] = T::OBSERVATION_SHAPE;
    const OBSERVATION_LEN: usize = T::OBSERVATION_LEN;
    const OBSERVATION_BOUNDS: (f32, f32) = T::OBSERVATION_BOUNDS;
    const MAX_EPISODE_STEPS: u64 = T::MAX_EPISODE_STEPS;
    const LANE_STEP_NS: u64 = T::LANE_STEP_NS;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = T::REWARD_RANGE;
    const FRAME_RATE: u32 = T::FRAME_RATE;
    const RENDER_SIZE: (usize, usize) = T::RENDER_SIZE;

    fn sample(_params: &T::Params, rng: &mut StdRng) -> T::State {
        let key: u32 = rng.random();
        T::State::from_fields(&[f64::from(key)]).expect("every u32 is a key")
    }

    fn advance(
        params: &T::Params,
        state: &T::State,
        action: &[<T::Actions as HostTaskActions>::Elem],
        _rng: &mut StdRng,
    ) -> (T::State, f64) {
        let row = params.to_f32_values();
        let action: Vec<f32> = action.iter().map(|value| value.lane_value()).collect();
        let mut next = *state;
        let reward = T::advance(&row, state.as_ref(), &action, next.as_mut());
        (next, f64::from(reward))
    }

    fn terminated(_params: &T::Params, state: &T::State) -> bool {
        state.as_ref()[TERMINAL] > 0.5
    }

    fn write_observation(_params: &T::Params, state: &T::State, out: &mut [f32]) {
        T::observe(state.as_ref(), out);
    }

    fn info(_params: &T::Params, state: &T::State, info: &mut Info) {
        let values = state.as_ref();
        info.insert("key", InfoValue::I64(i64::from(key_of(values))));
        T::info(values, info);
    }

    fn text(_params: &T::Params, state: &T::State) -> String {
        T::text(state.as_ref())
    }

    fn scene_from_observation(params: &T::Params, observation: &[f32]) -> Option<Scene> {
        T::scene_from_observation(params, observation)
    }
}

/// Declare a device-task row's public aliases: `$env` = the host environment, `$config` its
/// options, `$state` its episode state.
macro_rules! device_row {
    ($task:ty, $env:ident, $config:ident, $state:ident) => {
        /// Episode state of this row.
        pub type $state = $crate::device_tasks::DeviceState<
            $task,
            { <$task as $crate::device_tasks::DeviceTask>::STATE_DIM },
        >;
        /// Registered environment of this row.
        pub type $env = $crate::task_env::HostTaskEnv<$crate::device_tasks::Device<$task>>;
        /// Construction options for this row.
        pub type $config = $crate::task_env::HostTaskConfig<$crate::device_tasks::Device<$task>>;

        impl $crate::device_tasks::DeviceRow for $task {
            type State = $state;
        }
    };
}
pub(crate) use device_row;

/// Draw a `[3, h, w]` RGB observation in `[0, 1]` as a scene of `h · w` cells, row zero at the
/// top, filling a frame of aspect `w / h`.
#[must_use]
pub fn rgb_scene(observation: &[f32], h: usize, w: usize) -> Option<Scene> {
    if observation.len() != 3 * h * w {
        return None;
    }
    let aspect = w as f32 / h as f32;
    let (cell_w, cell_h) = (2.0 / w as f32, 2.0 / h as f32);
    let mut primitives = Vec::with_capacity(h * w);
    for row in 0..h {
        for col in 0..w {
            let at = |channel: usize| {
                (observation[channel * h * w + row * w + col].clamp(0.0, 1.0) * 255.0).round() as u8
            };
            primitives.push(Primitive::Rect {
                x: -1.0 + cell_w * (col as f32 + 0.5),
                y: 1.0 - cell_h * (row as f32 + 0.5),
                // A hair wider than the cell so neighbours leave no seam.
                width: cell_w * 1.01,
                height: cell_h * 1.01,
                color: [at(0), at(1), at(2), 255],
            });
        }
    }
    Some(Scene {
        primitives,
        aspect_ratio: aspect,
    })
}

/// An `f32` parameter row slot as a count (for `u32` fields).
#[must_use]
pub fn row_count(value: f32) -> u32 {
    if value >= 0.0 { value as u32 } else { 0 }
}
