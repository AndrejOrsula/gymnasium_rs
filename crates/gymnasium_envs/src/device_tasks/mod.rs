//! Device-task rows: single-agent environments written for lane-parallel hardware. Each row's
//! whole episode state is one flat `f32` row in the layout its resident CubeCL kernels hold, and
//! every random draw is a counter hash of the episode key, so the host implementation here is a
//! scalar transcription of the device step over the same values.
//!
//! # Rows
//!
//! - `rs/maze/maze` with `task=beacon`, `keys` or `recall` ([`maze`]): first-person navigation of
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
//! - `rs/physics/lander` with `dynamics=hidden` ([`hidden_lander`]): land a craft whose gravity, wind and thrust
//!   are redrawn, unobserved, every episode.
//!
//! # Layout and randomness
//!
//! Every state row starts with the same header: [`TERMINAL`] (1 once the episode reached a
//! terminal state), the episode key's low and high 16 bits ([`KEY_LOW`], [`KEY_HIGH`], exact in
//! `f32`) and the step index [`STEP`]. An episode is a pure function of its key, its parameters
//! and its actions: the start state comes from [`DeviceTask::spawn`] and each in-episode draw
//! from [`hash3()`] of the key, the step and a draw index. The host samples a key per episode from
//! the environment's stream (pinnable through the `key` reset field); the resident kernels derive
//! it from the seed, lane and episode counter as [`resident_key`] does.
//!
//! The arithmetic is `f32` throughout (WGSL has no `f64`), so host and device agree to rounding,
//! not bit for bit: GPU compilers may fuse multiplies and adds, and `sin`, `cos`, `exp` and
//! `sqrt` are not correctly rounded on every device.

use std::marker::PhantomData;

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
    MAZE_ID, MazeBeacon, MazeBeaconConfig, MazeBeaconEnv, MazeBeaconParams, MazeBeaconState,
    MazeKeys, MazeKeysConfig, MazeKeysEnv, MazeKeysParams, MazeKeysState, MazeRecall,
    MazeRecallConfig, MazeRecallEnv, MazeRecallParams, MazeRecallState,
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

mod device;
mod device_state;
mod device_task;
mod hash3;
mod rgb_scene;

pub use device_state::DeviceState;
pub use device_task::{DeviceRow, DeviceTask, LaneAction};
pub(crate) use hash3::whole_in;
pub use hash3::{
    HEADER, KEY_HIGH, KEY_LOW, STEP, TERMINAL, clamp, draw, hash3, key_of, mix, resident_key,
    row_count, start_row, unit,
};
pub use rgb_scene::rgb_scene;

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

// Defined here rather than in `device`: `any::type_name` of `HostTaskEnv<Device<_>>` is each
// row's published `EnvSpec::entry_point`, so this path must stay `device_tasks::Device`. Its
// `HostTask` implementation lives in `device`.
/// The host engine's view of a device-task row (see the [module documentation](crate::device_tasks)).
#[derive(Debug)]
pub struct Device<T>(PhantomData<T>);
