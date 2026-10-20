//! Per-lane dynamics shared by each classic-control scalar environment and its host batch.
//!
//! Every family implements [`LaneDynamics`] once, next to its scalar environment, and that
//! environment's `Env::step` calls [`LaneDynamics::step_lane`] itself. A
//! [`HostBatchEnv`](super::batch::HostBatchEnv) therefore advances each lane through the very
//! function the scalar oracle uses, so the two cannot drift apart.
//!
//! The trait is public so it can bound the public batch type, but it lives in a private module:
//! callers can name the implementing environments, never implement or call the trait.

use gymnasium_core::{EnvParams, GymnasiumError, GymnasiumResult, Scene};
use rand::rngs::StdRng;

/// One step of one lane: the next state, the reward, and whether the step terminated.
#[derive(Clone, Copy, Debug)]
pub struct LaneStep<S> {
    pub state: S,
    pub reward: f32,
    pub terminated: bool,
}

/// The dynamics of one classic-control family, evaluated one lane at a time.
///
/// The associated types are plain data shared with, or sent to, the scoped threads of a host
/// batch's dynamics pass, hence their `Send` and `Sync` bounds.
pub trait LaneDynamics {
    /// The family's parameter set.
    type Params: EnvParams + Copy + PartialEq + std::fmt::Debug + Sync;
    /// One lane's simulation state.
    type State: Copy + PartialEq + std::fmt::Debug + Send + Sync;
    /// Per-episode bookkeeping beyond the state, cleared by every reset (CartPole's count of
    /// steps taken after termination).
    type Memory: Copy + Default + std::fmt::Debug + Send + Sync;
    /// One action element: `usize` for discrete rows, `f32` for continuous rows.
    type ActionElem: Copy + PartialEq + std::fmt::Debug + Sync;

    /// The family name used in error messages.
    const ENV_NAME: &'static str;
    /// Action elements per lane.
    const ACTION_DIM: usize;
    /// One lane's observation shape.
    const OBSERVATION_SHAPE: &'static [usize];
    /// One lane's flattened observation length, the product of [`Self::OBSERVATION_SHAPE`].
    const OBSERVATION_LEN: usize;
    /// Nominal serial cost of one lane-step in nanoseconds, which sizes a host batch's dynamics
    /// split (`crate::threading`) and nothing else: the reference host's release build on one
    /// P-core, with two alternating discrete actions or zero continuous actions over 4,096 lanes.
    const LANE_STEP_NS: u64;

    /// Every check the scalar environment's constructor applies to these parameters.
    fn validate_construction(params: &Self::Params) -> GymnasiumResult<()>;

    /// Refuse one lane's action exactly where the scalar environment refuses it; continuous
    /// actions inside the domain but outside the bounds are clipped by the step, not refused.
    fn admit_action(params: &Self::Params, action: &[Self::ActionElem]) -> GymnasiumResult<()>;

    /// Draw a reset state, consuming the same draws as the scalar environment's reset.
    fn sample_state(params: &Self::Params, rng: &mut StdRng) -> Self::State;

    /// Advance one lane by an admitted action.
    ///
    /// On error neither `memory` nor anything the caller owns has changed. An implementation
    /// that draws from `rng` must be infallible, so a failed step never consumes a draw. The
    /// step reads only its arguments: a host batch may run different lanes on different threads.
    fn step_lane(
        params: &Self::Params,
        state: Self::State,
        memory: &mut Self::Memory,
        action: &[Self::ActionElem],
        rng: &mut StdRng,
    ) -> GymnasiumResult<LaneStep<Self::State>>;

    /// Write the observation of `state`, exactly the values the scalar environment publishes,
    /// into `out` (length [`Self::OBSERVATION_LEN`]).
    fn write_observation(params: &Self::Params, state: &Self::State, out: &mut [f32]);

    /// The drawable scene of `state`, as the scalar environment renders it.
    fn scene(params: &Self::Params, state: &Self::State) -> Scene;

    /// Frames per second for real-time display under `params`, the scalar environment's
    /// `render_fps`.
    fn frame_rate(params: &Self::Params) -> u32;
}

/// The shared discrete admission: one element inside `0..n`.
pub(crate) fn admit_discrete(env: &str, n: usize, action: &[usize]) -> GymnasiumResult<()> {
    match action {
        [value] if *value < n => Ok(()),
        [value] => Err(GymnasiumError::ValueError(format!(
            "{env} action {value} is outside the action space 0..{n}"
        ))),
        _ => Err(GymnasiumError::ValueError(format!(
            "{env} action must have 1 element, got {}",
            action.len()
        ))),
    }
}

/// The shared continuous admission: `dim` finite elements.
pub(crate) fn admit_finite(env: &str, dim: usize, action: &[f32]) -> GymnasiumResult<()> {
    if action.len() != dim {
        return Err(GymnasiumError::ValueError(format!(
            "{env} action must have {dim} element(s), got {}",
            action.len()
        )));
    }
    for (dimension, value) in action.iter().enumerate() {
        if !value.is_finite() {
            return Err(GymnasiumError::ValueError(format!(
                "{env} action must be finite, got {value} at dimension {dimension}"
            )));
        }
    }
    Ok(())
}
