//! Device-task and host-row contracts.

use std::fmt::Debug;

use gymnasium_core::{EnvParams, Info, Scene};

use crate::task_env::HostTaskActions;
use crate::task_params::ResetState;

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
    #[must_use]
    fn invalid(_state: &[f32]) -> Option<&'static str> {
        None
    }
}

/// Glue between a device-task row and the host engine; implemented once per row through
/// the crate-private `device_row!` macro.
pub trait DeviceRow: DeviceTask {
    /// The row's episode state type.
    type State: ResetState<Params = Self::Params> + AsRef<[f32]> + AsMut<[f32]>;
}
