//! Shared surface for the GPU-resident "wedge" environments (feature `cubecl-wgpu`): the
//! [`ResidentPixelEnv`] trait every on-device pixel env implements, plus the env-agnostic
//! [`DeviceStep`] transition signals.
//!
//! A resident pixel env holds its whole state as device tensors and exposes an on-device
//! pixel render ([`ResidentPixelEnv::render_packed_handle`]) plus a fully-on-device step
//! ([`ResidentPixelEnv::step_device`], action handle in → reward/terminated/first handles out).
//! Nothing crosses to the host between steps, so a consumer (e.g. oniro's conv-DQN collector)
//! can render → act → step entirely on the GPU. Generic trainers are written once over this
//! trait and monomorphized per env ([`super::cart_pole_cubecl::WgpuResidentCartPole`],
//! [`super::flappy_cubecl::WgpuResidentFlappy`]).

use cubecl::server::Handle;

/// The per-transition device signals from a resident env's [`ResidentPixelEnv::step_device`]:
/// reward, terminated, and episode-start (`first`) handles, each `[N]`. Kept on-device;
/// batch-read at the end of a rollout (one host sync).
#[derive(Debug, Clone)]
pub struct DeviceStep {
    /// `[N]` reward (env-defined; e.g. 1.0 on a live step, 0.0 on a reset step).
    pub reward: Handle,
    /// `[N]` termination flags (u32 0/1).
    pub terminated: Handle,
    /// `[N]` episode-start flags (u32 0/1, set on a reset step).
    pub first: Handle,
}

/// A GPU-resident environment whose observation is an on-device pixel render, drivable fully
/// on-device. Implemented by each wedge env so a single generic trainer (see oniro's pixel DQN)
/// can be monomorphized over any of them. Associated consts describe the fixed render + action
/// shapes so the consumer can size its replay buffer and conv net without a host round-trip.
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
