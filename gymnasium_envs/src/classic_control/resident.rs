//! Shared surface for the GPU-resident "wedge" environments (feature `cubecl-wgpu`): the
//! [`ResidentPixelEnv`] and [`ResidentContinuousEnv`] traits every on-device env implements, the
//! env-agnostic [`DeviceStep`] transition signals, and the small on-device/host-side helpers every
//! resident env's kernels and constructors share ([`hash_draw`], [`cube_grid`],
//! [`fresh_u32_flag_buffer`]).
//!
//! A resident env holds its whole state as device tensors and exposes an on-device observation
//! (a pixel render for [`ResidentPixelEnv`], a packed state vector for [`ResidentContinuousEnv`])
//! plus a fully-on-device step (action handle in → reward/terminated/first handles out). Nothing
//! crosses to the host between steps, so a consumer (e.g. oniro's conv-DQN or continuous
//! actor-critic collector) can observe → act → step entirely on the GPU. Generic trainers are
//! written once over a trait and monomorphized per env: pixel envs over [`ResidentPixelEnv`]
//! ([`super::cart_pole_cubecl::WgpuResidentCartPole`], [`super::flappy_cubecl::WgpuResidentFlappy`]),
//! continuous-action envs over [`ResidentContinuousEnv`]
//! ([`super::pendulum_cubecl::WgpuResidentPendulum`],
//! [`super::mountain_car_continuous_cubecl::WgpuResidentMountainCarContinuous`]).
//!
//! [`cube_grid`] is also used by [`super::cart_pole_cubecl`]'s `cubecl-cpu` physics backend, so
//! this module compiles under EITHER `cubecl-cpu` or `cubecl-wgpu` (see its two-armed `pub mod
//! resident` declaration in `mod.rs`) — but everything else here (the traits, [`DeviceStep`],
//! [`hash_draw`], [`fresh_u32_flag_buffer`]) is `cubecl-wgpu`-only, matching the pre-refactor
//! reachability exactly (no dead-code surface added to a `cubecl-cpu`-only build).

use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;

/// The per-transition device signals from a resident env's [`ResidentPixelEnv::step_device`]:
/// reward, terminated, and episode-start (`first`) handles, each `[N]`. Kept on-device;
/// batch-read at the end of a rollout (one host sync).
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Clone)]
pub struct DeviceStep {
    /// `[N]` reward (env-defined; e.g. 1.0 on a live step, 0.0 on a reset step).
    pub reward: Handle,
    /// `[N]` termination flags (u32 0/1).
    pub terminated: Handle,
    /// `[N]` episode-start flags (u32 0/1, set on a reset step).
    pub first: Handle,
}

/// Split `num_cubes` into a (possibly 2D) cube grid so no dimension exceeds wgpu's 65535 max
/// cubes-per-dimension — a 1D grid overflows for the large element counts the pixel render
/// produces (`N·C·H·W / block`). `ABSOLUTE_POS` linearizes across the whole grid, so the
/// kernels' `ABSOLUTE_POS < len` guard still covers the rounded-up excess. Shared by every
/// resident env's kernel launches, plus [`super::cart_pole_cubecl`]'s `cubecl-cpu` physics
/// backend (hence the `cubecl-cpu` arm of the cfg below).
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub(super) fn cube_grid(num_cubes: u32) -> CubeCount {
    const MAX: u32 = 65_535;
    if num_cubes <= MAX {
        CubeCount::Static(num_cubes, 1, 1)
    } else {
        // A 2D grid covers up to MAX*MAX cubes; beyond that a dimension would exceed MAX.
        // Unreachable in practice (MAX^2 cubes ≈ 2.7e11 elements) but assert rather than emit
        // an out-of-range grid the driver would reject cryptically. Would need a 3D grid.
        assert!(
            num_cubes <= MAX * MAX,
            "cube count {num_cubes} exceeds the 2D grid capacity (65535^2)"
        );
        let cy = num_cubes.div_ceil(MAX);
        let cx = num_cubes.div_ceil(cy);
        CubeCount::Static(cx, cy, 1)
    }
}

/// A uniform draw in `[lo, lo+span)` from a hashed counter — the in-kernel murmur3 PRNG (u32-only;
/// WGSL has no u64), drawing a fresh on-device init/respawn value at each episode reset (or, for
/// [`super::flappy_cubecl`], each pipe respawn). The ONE canonical finalizer shared by every
/// resident env's autoreset kernel, each mapping its own draw onto this same hash: CartPole's
/// `[-0.05, 0.05)` init state, Pendulum's `θ ∈ [-π, π)` / `θ̇ ∈ [-1, 1)` init state,
/// MountainCarContinuous's `position ∈ [-0.6, -0.4)` init state, and Flappy's `[3, 13)` pipe-gap
/// centre.
#[cfg(feature = "cubecl-wgpu")]
#[cube]
pub(super) fn hash_draw(counter: u32, lo: f32, span: f32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    lo + (f32::cast_from(masked) / 16777216.0f32) * span
}

/// Allocate a fresh `[num_envs]` device `u32` buffer filled with `value` — the shared shape
/// behind every resident env's `done`/`episode`/`step_count` flag buffers: `done` starts all-1s
/// (`value = 1`, so the very first step is an all-lanes autoreset), `episode`/`step_count` start
/// all-0s (`value = 0`). Used by every resident env's `new()`, `reset()` / `reset_device()` (and
/// Flappy's `reset_env()`). Written against the concrete wgpu client (all four resident envs are
/// wgpu-only today; no second backend to justify a generic `Runtime` bound).
#[cfg(feature = "cubecl-wgpu")]
pub(super) fn fresh_u32_flag_buffer(
    client: &ComputeClient<WgpuRuntime>,
    num_envs: usize,
    value: u32,
) -> Handle {
    let flags: Vec<u32> = vec![value; num_envs];
    client.create_from_slice(u32::as_bytes(&flags))
}

/// A GPU-resident environment whose observation is an on-device pixel render, drivable fully
/// on-device. Implemented by each wedge env so a single generic trainer (see oniro's pixel DQN)
/// can be monomorphized over any of them. Associated consts describe the fixed render + action
/// shapes so the consumer can size its replay buffer and conv net without a host round-trip.
#[cfg(feature = "cubecl-wgpu")]
pub trait ResidentPixelEnv {
    /// Discrete action count (logits width of a policy over this env).
    const N_ACTIONS: usize;
    /// Recommended consecutive-frame stack depth for this env's render. `1` (the default) means
    /// the render is self-sufficient and needs no stacking (e.g. CartPole's channel-1 bakes a
    /// lookahead frame); a *real* single-frame image env sets `>1` so a conv policy can recover
    /// velocity by differencing frames. The consumer sizes its stack + conv input to
    /// `FRAME_STACK · RENDER_C`.
    const FRAME_STACK: usize = 1;
    /// Rendered-frame channel count (raw channels per frame, before any frame-stacking).
    const RENDER_C: usize;
    /// Rendered-frame height (baked into the render kernel).
    const RENDER_H: usize;
    /// Rendered-frame width (baked into the render kernel).
    const RENDER_W: usize;

    /// Build a resident env for `num_envs` lanes with RNG `seed`. All lanes start "done", so the
    /// first [`Self::reset_env`] draws a fresh on-device init state per lane.
    fn new(num_envs: usize, seed: u64) -> Self;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next render/step sees the fresh states.
    fn reset_env(&mut self);

    /// The CURRENT state RENDERED as pixels — one `[N, RENDER_C, RENDER_H, RENDER_W]` row-major
    /// device buffer, drawn on-device (no host render). Bridge it into a conv policy's tensor.
    /// A fresh buffer independent of the resident state, so reading it never blocks a later step.
    fn render_packed_handle(&self) -> Handle;

    /// One resident step driven by a DEVICE action handle (`[N]` u32 bytes, straight from an
    /// on-device policy). Advances the resident state + `done` in place; returns this
    /// transition's reward/terminated/first handles (device — batch-read at rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep;
}

/// A GPU-resident CONTINUOUS-action environment whose observation is an on-device packed state
/// vector, drivable fully on-device. The continuous sibling of [`ResidentPixelEnv`]: implemented by
/// each resident continuous-control env so a single generic actor-critic trainer (see oniro's
/// resident SAC/PPO/TD-MPC2) is monomorphized over any of them. Associated consts describe the
/// fixed observation width and the (symmetric) action bounds so the consumer can size its policy /
/// critic nets and scale a squashed action without a host round-trip.
#[cfg(feature = "cubecl-wgpu")]
pub trait ResidentContinuousEnv {
    /// Observation width (elements per lane in the packed `[N, OBS_DIM]` obs buffer).
    const OBS_DIM: usize;
    /// Continuous action dimensionality.
    const ACT_DIM: usize;
    /// Per-dimension lower action bound (envs here are symmetric: `ACTION_LOW == -ACTION_HIGH`).
    const ACTION_LOW: f32;
    /// Per-dimension upper action bound; a `tanh`-squashed policy output scales by this.
    const ACTION_HIGH: f32;
    /// The on-device autoreset step cap — the number of steps after which a non-terminating lane
    /// resets (Pendulum never self-terminates, so this is its whole episode; MountainCarContinuous
    /// also terminates at the goal). Also the natural single-episode horizon for a greedy eval.
    const MAX_EPISODE_STEPS: usize;

    /// Build a resident env for `num_envs` lanes with RNG `seed`. All lanes start "done", so the
    /// first [`Self::reset`] draws a fresh on-device init state per lane.
    fn new(num_envs: usize, seed: u64) -> Self;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_handle`/`step_device` sees the fresh states.
    fn reset(&mut self);

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` device obs buffer,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    fn obs_packed_handle(&self) -> Handle;

    /// One resident step driven by a DEVICE `f32` action handle (`[N]` torque/force bytes, straight
    /// from an on-device policy). Advances the resident state + `done` in place; returns this
    /// transition's reward/terminated/first handles (device — batch-read at rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep;
}
