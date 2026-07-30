//! Shared surface for the GPU-resident "wedge" environments (feature `cubecl-wgpu`): the
//! [`ResidentPixelEnv`] and [`ResidentContinuousEnv`] traits every on-device env implements, the
//! env-agnostic [`DeviceStep`] transition signals, and the small on-device/host-side helpers every
//! resident env's kernels and constructors share (`hash_draw`, `cube_grid`,
//! `fresh_u32_flag_buffer`).
//!
//! A resident env holds its whole state as device tensors and exposes an on-device observation
//! (a pixel render for [`ResidentPixelEnv`], a packed state vector for [`ResidentContinuousEnv`])
//! plus a fully-on-device step (action handle in → reward/terminated/truncated/first handles out).
//! Nothing crosses to the host between steps, so a consumer (e.g. oniro's conv-DQN or continuous
//! actor-critic collector) can observe → act → step entirely on the GPU. Generic trainers are
//! written once over a trait and monomorphized per env: pixel envs over [`ResidentPixelEnv`]
//! ([`crate::classic_control::cart_pole_cubecl::WgpuResidentCartPole`],
//! [`crate::classic_control::flappy_cubecl::WgpuResidentFlappy`]),
//! continuous-action envs over [`ResidentContinuousEnv`]
//! ([`crate::classic_control::pendulum_cubecl::WgpuResidentPendulum`],
//! [`crate::classic_control::mountain_car_continuous_cubecl::WgpuResidentMountainCarContinuous`]).
//!
//! `cube_grid` is also used by `cart_pole_cubecl`'s `cubecl-cpu` physics backend, so
//! this module compiles under EITHER `cubecl-cpu` or `cubecl-wgpu` (see its two-armed `pub mod
//! resident` declaration in `mod.rs`) — but everything else here (the traits, [`DeviceStep`],
//! `hash_draw`, `fresh_u32_flag_buffer`) is `cubecl-wgpu`-only, matching the pre-refactor
//! reachability exactly (no dead-code surface added to a `cubecl-cpu`-only build).

use cubecl::prelude::*;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
#[cfg(feature = "cubecl-wgpu")]
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, GymnasiumError, GymnasiumResult, VectorAutoResetMode, VectorInfo,
};

/// The per-transition device signals from a resident env's [`ResidentPixelEnv::step_device`]:
/// observation plus reward, terminated, truncated, and episode-start (`first`) signals. Buffers
/// remain on-device; host `infos` and `final_infos` use the ordinary empty [`VectorInfo`] contract
/// because the current resident environments emit no info values.
#[cfg(feature = "cubecl-wgpu")]
#[derive(Debug, Clone)]
pub struct DeviceStep {
    /// `[N]` reward (env-defined; e.g. 1.0 on a live step, 0.0 on a reset step).
    pub reward: Handle,
    /// `[N]` termination flags (u32 0/1).
    pub terminated: Handle,
    /// `[N]` time-limit truncation flags (u32 0/1).
    pub truncated: Handle,
    /// `[N]` episode-start flags (u32 0/1, set on a reset step).
    pub first: Handle,
    observation: Option<(Handle, Vec<usize>, DeviceDType)>,
    infos: VectorInfo,
    final_infos: VectorInfo,
    num_envs: usize,
    device: WgpuDevice,
}

#[cfg(feature = "cubecl-wgpu")]
impl DeviceStep {
    fn signal_buffer(
        &self,
        handle: &Handle,
        dtype: DeviceDType,
    ) -> GymnasiumResult<CubeClWgpuBuffer> {
        // SAFETY: every DeviceStep signal is allocated by ResidentCore's default WGPU client,
        // whose device is retained in this DeviceStep.
        unsafe {
            CubeClWgpuBuffer::try_from_handle(
                handle.clone(),
                vec![self.num_envs],
                dtype,
                self.device.clone(),
            )
        }
    }

    /// Typed `[N]` `f32` reward lease.
    pub fn reward_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.signal_buffer(&self.reward, DeviceDType::F32)
    }

    /// Typed `[N]` `u32` termination lease.
    pub fn terminated_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.signal_buffer(&self.terminated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` TimeLimit-truncation lease.
    pub fn truncated_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.signal_buffer(&self.truncated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` episode-start lease.
    pub fn first_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.signal_buffer(&self.first, DeviceDType::U32)
    }

    /// Typed observation produced by this transition.
    ///
    /// Pixel resident environments attach `[N, C, H, W]`; continuous resident environments attach
    /// `[N, OBS_DIM]`. Under the explicit NextStep autoreset contract this is also the final
    /// observation for lanes whose `terminated` or `truncated` signal is set. It remains valid
    /// after the environment advances because every producer attaches a fresh allocation.
    pub fn observation_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        let (handle, shape, dtype) = self.observation.as_ref().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError(
                "resident transition is missing its observation attachment".to_string(),
            )
        })?;
        // SAFETY: resident implementations attach only fresh handles allocated by the same
        // retained WGPU device client as this transition.
        unsafe {
            CubeClWgpuBuffer::try_from_handle(
                handle.clone(),
                shape.clone(),
                *dtype,
                self.device.clone(),
            )
        }
    }

    /// Final-observation lease for ended lanes.
    ///
    /// Resident environments use NextStep autoreset, so the ordinary transition observation is
    /// the final observation wherever `terminated` or `truncated` is set. Callers keep those
    /// device masks and select ended lanes without a host synchronization.
    pub fn final_observation_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.observation_buffer()
    }

    /// Ordinary per-worker infos. Empty for the current resident environments.
    #[must_use]
    pub const fn infos(&self) -> &VectorInfo {
        &self.infos
    }

    /// Final per-worker infos for ended lanes. Empty for the current resident environments.
    #[must_use]
    pub const fn final_infos(&self) -> &VectorInfo {
        &self.final_infos
    }

    /// Explicit autoreset behavior carried by every resident transition.
    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        VectorAutoResetMode::NextStep
    }

    /// Number of worker lanes represented by every transition buffer.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// WGPU device selector used to allocate every signal in this transition.
    #[must_use]
    pub const fn device(&self) -> &WgpuDevice {
        &self.device
    }

    pub(super) fn with_end_flags(self, terminated: Handle, truncated: Handle) -> Self {
        Self {
            terminated,
            truncated,
            ..self
        }
    }

    pub(super) fn with_observation(
        mut self,
        observation: Handle,
        shape: Vec<usize>,
        dtype: DeviceDType,
    ) -> Self {
        self.observation = Some((observation, shape, dtype));
        self
    }
}

#[cfg(feature = "cubecl-wgpu")]
fn validate_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_dtype: DeviceDType,
    expected_device: &WgpuDevice,
) -> GymnasiumResult<()> {
    if action.shape() != expected_shape {
        return Err(GymnasiumError::ValueError(format!(
            "resident action shape must be {expected_shape:?}, got {:?}",
            action.shape()
        )));
    }
    if action.dtype() != expected_dtype {
        return Err(GymnasiumError::TypeError(format!(
            "resident action dtype must be {}, got {}",
            expected_dtype.as_str(),
            action.dtype().as_str()
        )));
    }
    if action.device() != expected_device {
        return Err(GymnasiumError::ValueError(format!(
            "resident action device must be {expected_device:?}, got {:?}",
            action.device()
        )));
    }
    Ok(())
}

/// Validate an element count before it is narrowed to CubeCL's `u32` launch index.
#[cfg(feature = "cubecl-wgpu")]
pub(super) fn validate_launch_elements(
    num_envs: usize,
    elements_per_env: usize,
    label: &str,
) -> GymnasiumResult<usize> {
    let elements = num_envs.checked_mul(elements_per_env).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "resident {label} shape [{num_envs}, {elements_per_env}] overflows element count"
        ))
    })?;
    u32::try_from(elements).map_err(|_| {
        GymnasiumError::ValueError(format!(
            "resident {label} element count {elements} exceeds the u32 kernel-index limit"
        ))
    })?;
    Ok(elements)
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
    } else if num_cubes <= MAX * MAX {
        let cy = num_cubes.div_ceil(MAX);
        let cx = num_cubes.div_ceil(cy);
        CubeCount::Static(cx, cy, 1)
    } else {
        // The small tail above 65535² still fits a valid 3D grid. `num_cubes` is u32, so `cz`
        // is at most 2 and every dimension remains within wgpu's limit.
        let cz = 2;
        let cx = num_cubes.div_ceil(MAX * cz);
        CubeCount::Static(cx, MAX, cz)
    }
}

/// Split `count` cubes into a `(CubeCount, CubeDim)` for a tiled 1D launch: the block is `count`
/// clamped to `[1, block]` (so `num_envs < block` still launches one right-sized cube) and the
/// grid is `⌈count / block⌉` cubes via [`cube_grid`] (2D past 65535). The ONE dimensioning shared
/// by every resident-env kernel launch (autoreset step, obs/pixel pack, render) — each previously
/// inlined this same `clamp`/`div_ceil` pair. `count` is `num_envs` for a per-lane launch, or the
/// element count (`N·OBS_DIM`, `N·C·H·W`) for a per-element pack/render launch. (The `cubecl-cpu`
/// [`super::cart_pole_cubecl`] `CartPolePhysics` backend keeps its own inline dimensioning — the
/// resident envs it does not share are wgpu-only, so this stays `cubecl-wgpu`-gated.)
#[cfg(feature = "cubecl-wgpu")]
pub(super) fn launch_dims(count: u32, block: u32) -> (CubeCount, CubeDim) {
    let block = count.clamp(1, block);
    let num_cubes = count.div_ceil(block);
    (cube_grid(num_cubes), CubeDim::new_1d(block))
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

/// The device buffers one on-device autoreset step reads and writes, handed to an env's launch
/// closure by [`ResidentCore::step`]. The four `in_*` handles are clones of the resident state the
/// core holds; the four `out_*` handles are the fresh per-step outputs the core allocates and then
/// commits (`out_state`→state, `out_terminated`→done). An env's closure passes these to its own
/// `#[cube(launch)]` kernel alongside the env-specific extras it owns (the action handle, and — for
/// the continuous envs — the per-lane `step_count`), so ONLY the kernel call and those extras stay
/// per-env; the buffer alloc / grid dimensioning / state commit / [`DeviceStep`] assembly are shared.
#[cfg(feature = "cubecl-wgpu")]
pub(super) struct StepBuffers {
    /// `[N·state_dim]` packed lane-major current state (clone of [`ResidentCore::state`]).
    pub in_state: Handle,
    /// `[N]` prior-step termination flags driving this step's autoreset (clone of `done`).
    pub in_done: Handle,
    /// `[1]` RNG seed (clone of `seed_handle`).
    pub seed: Handle,
    /// `[N]` per-lane episode counter, advanced in place on a reset lane (clone of `episode`).
    pub episode: Handle,
    /// `[N·state_dim]` fresh packed state this step writes (becomes the next `state`).
    pub out_state: Handle,
    /// `[N]` this step's termination flags (becomes the next `done`).
    pub out_terminated: Handle,
    /// `[N]` this step's reward.
    pub out_reward: Handle,
    /// `[N]` this step's episode-start (`first`) flags.
    pub out_first: Handle,
}

/// The host-side plumbing every GPU-resident wedge env shares: the packed `[N·state_dim]` device
/// state, the `done`/`episode` autoreset flag buffers, a reusable all-zero signal buffer, and the
/// RNG `seed` handle — plus the
/// buffer-management around one on-device autoreset step. Each resident env embeds a `ResidentCore`
/// and keeps only its env-specific pieces (its `#[cube(launch)]` kernels, associated consts and
/// spaces, and — for the continuous envs — a per-lane `step_count` handle). `pub(super)` internal
/// detail: it adds no public API (the envs' public surface is unchanged).
///
/// Determinism: the outputs an env reads back (obs / reward / terminated / truncated / first)
/// depend only on the buffer CONTENTS and the kernel logic. `ResidentCore` only owns the common
/// alloc/commit sequence and the immutable zero signal used by environments without truncation.
#[cfg(feature = "cubecl-wgpu")]
pub(super) struct ResidentCore {
    /// Number of parallel lanes.
    pub num_envs: usize,
    /// Per-lane packed-state width (`OBS_DIM` for the pixel envs, `2` for the continuous envs):
    /// the state buffer is `[N·state_dim]` lane-major.
    state_dim: usize,
    /// Packed `[N·state_dim]` lane-major resident state (reassigned to each step's fresh output).
    pub state: Handle,
    /// `[N]` autoreset flags: a set lane resets next step. Starts all-1s so the first step inits.
    pub done: Handle,
    /// Immutable `[N]` all-zero flags used for transition signals an environment cannot emit.
    zero_flags: Handle,
    /// `[N]` per-lane episode counter, advanced on-device on each reset (drives the reset PRNG).
    pub episode: Handle,
    /// `[1]` RNG seed feeding the in-kernel murmur3 reset draws.
    pub seed_handle: Handle,
    /// WGPU device selector used for every allocation and launch owned by this environment.
    device: WgpuDevice,
}

#[cfg(feature = "cubecl-wgpu")]
impl ResidentCore {
    /// Build the shared resident state for `num_envs` lanes with per-lane width `state_dim` and RNG
    /// `seed`. State starts all-zeros; `done` starts all-1s (so the first launch autoresets every
    /// lane, drawing a fresh on-device init state) and `episode` all-0s. The continuous envs create
    /// their own `step_count` (all-0s) alongside this.
    pub fn try_new_on(
        num_envs: usize,
        state_dim: usize,
        seed: u64,
        device: WgpuDevice,
    ) -> GymnasiumResult<Self> {
        if num_envs == 0 {
            return Err(GymnasiumError::ValueError(
                "resident num_envs must be at least 1".to_string(),
            ));
        }
        if state_dim == 0 {
            return Err(GymnasiumError::ValueError(
                "resident state_dim must be at least 1".to_string(),
            ));
        }
        let state_elements = validate_launch_elements(num_envs, state_dim, "state")?;
        let state_bytes = state_elements
            .checked_mul(core::mem::size_of::<f32>())
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "resident state shape [{num_envs}, {state_dim}] overflows byte count"
                ))
            })?;
        let client = WgpuRuntime::client(&device);
        let zeros_state = vec![0u8; state_bytes];
        Ok(Self {
            num_envs,
            state_dim,
            state: client.create_from_slice(&zeros_state),
            done: fresh_u32_flag_buffer(&client, num_envs, 1),
            zero_flags: fresh_u32_flag_buffer(&client, num_envs, 0),
            episode: fresh_u32_flag_buffer(&client, num_envs, 0),
            seed_handle: client.create_from_slice(u32::as_bytes(&[fold_seed(seed)])),
            device,
        })
    }

    /// WGPU client for this environment's selected device.
    pub fn client(&self) -> ComputeClient<WgpuRuntime> {
        WgpuRuntime::client(&self.device)
    }

    /// WGPU device selector used by this environment.
    pub const fn device(&self) -> &WgpuDevice {
        &self.device
    }

    /// Reset the shared autoreset flags for an all-lanes reset: `done` all-1s (so the next launch
    /// autoresets every lane) and `episode` all-0s. The caller then launches one zero-action step
    /// (its own kernel) to draw fresh on-device init states; the continuous envs additionally
    /// re-zero their `step_count`.
    pub fn reset_flags(&mut self) {
        let client = self.client();
        self.done = fresh_u32_flag_buffer(&client, self.num_envs, 1);
        self.episode = fresh_u32_flag_buffer(&client, self.num_envs, 0);
    }

    /// Clone the immutable `[N]` all-zero transition signal.
    pub fn zero_flags(&self) -> Handle {
        self.zero_flags.clone()
    }

    /// Run one on-device autoreset step. Allocates this step's four output buffers (`[N·state_dim]`
    /// state + `[N]` terminated/reward/first, in that order), computes the tiled launch grid at
    /// `block` units per cube, hands the input+output handles to `launch` (which calls the env's own
    /// kernel with its action/step_count extras), then commits the fresh state (`out_state`→`state`,
    /// `out_terminated`→`done`) and returns this transition's [`DeviceStep`]. The alloc order, grid
    /// dimensioning and commit are identical to the per-env code they replace, so trajectories stay
    /// byte-exact.
    pub fn step<F>(&mut self, block: u32, launch: F) -> DeviceStep
    where
        F: FnOnce(&ComputeClient<WgpuRuntime>, CubeCount, CubeDim, &StepBuffers),
    {
        let client = self.client();
        let n = self.num_envs;
        let out_state = client.empty(n * self.state_dim * core::mem::size_of::<f32>());
        let out_terminated = client.empty(n * core::mem::size_of::<u32>());
        let out_reward = client.empty(n * core::mem::size_of::<f32>());
        let out_first = client.empty(n * core::mem::size_of::<u32>());
        let (cubes, dim) = launch_dims(n as u32, block);
        let buffers = StepBuffers {
            in_state: self.state.clone(),
            in_done: self.done.clone(),
            seed: self.seed_handle.clone(),
            episode: self.episode.clone(),
            out_state: out_state.clone(),
            out_terminated: out_terminated.clone(),
            out_reward: out_reward.clone(),
            out_first: out_first.clone(),
        };
        launch(&client, cubes, dim, &buffers);
        // Resident: the packed output becomes the next step's state; `done` = this step's
        // terminated. A fresh `out_state` is allocated each launch, so a handle returned to a
        // consumer (e.g. `obs_packed_handle`'s copy source) is never mutated in place afterwards.
        self.state = out_state;
        self.done = out_terminated.clone();
        DeviceStep {
            reward: out_reward,
            terminated: out_terminated,
            truncated: self.zero_flags(),
            first: out_first,
            observation: None,
            infos: VectorInfo::new(n),
            final_infos: VectorInfo::new(n),
            num_envs: n,
            device: self.device.clone(),
        }
    }
}

/// Fold a public `u64` seed into the resident kernels' `u32` seed word.
///
/// Seeds in the original `u32` range remain byte-for-byte compatible. Higher bits are mixed
/// instead of silently discarded, so `seed` and `seed + 2^32` no longer alias by construction.
#[cfg(feature = "cubecl-wgpu")]
const fn fold_seed(seed: u64) -> u32 {
    let low = seed as u32;
    let high = (seed >> 32) as u32;
    low ^ high.wrapping_mul(0x9E37_79B9)
}

/// A GPU-resident environment whose observation is an on-device pixel render, drivable fully
/// on-device. Implemented by each wedge env so a single generic trainer (see oniro's pixel DQN)
/// can be monomorphized over any of them. Associated consts describe the fixed render + action
/// shapes so the consumer can size its replay buffer and conv net without a host round-trip.
#[cfg(feature = "cubecl-wgpu")]
pub trait ResidentPixelEnv {
    /// Resident environments reset completed lanes on the next [`Self::step_device`] call.
    ///
    /// After a transition reports `terminated` or `truncated`, the current observation remains
    /// that transition's final observation until the next step. That next step ignores the action
    /// for completed lanes, emits their reset observation, sets `first = 1`, and reports zero
    /// reward/end flags for those lanes.
    const AUTO_RESET_MODE: VectorAutoResetMode = VectorAutoResetMode::NextStep;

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
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the default WGPU device selector.
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, WgpuDevice::default())
    }

    /// Fallible constructor with an explicit WGPU device selector.
    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// WGPU device selector used by this environment.
    fn device(&self) -> &WgpuDevice;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next render/step sees the fresh states.
    fn reset_env(&mut self);

    /// The CURRENT state RENDERED as pixels — one `[N, RENDER_C, RENDER_H, RENDER_W]` row-major
    /// device buffer, drawn on-device (no host render). Bridge it into a conv policy's tensor.
    /// A fresh buffer independent of the resident state, so reading it never blocks a later step.
    fn render_packed_handle(&self) -> Handle;

    /// Typed view of [`Self::render_packed_handle`] with `[N, C, H, W]`, `f32`, and device
    /// metadata attached.
    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        // SAFETY: the trait implementation produces this handle with the default WGPU client.
        unsafe {
            CubeClWgpuBuffer::try_from_handle(
                self.render_packed_handle(),
                vec![
                    self.num_envs(),
                    Self::RENDER_C,
                    Self::RENDER_H,
                    Self::RENDER_W,
                ],
                DeviceDType::F32,
                self.device().clone(),
            )
        }
    }

    /// One resident step driven by a DEVICE action handle (`[N]` u32 bytes, straight from an
    /// on-device policy). Advances the resident state + `done` in place; returns this
    /// transition's reward/terminated/truncated/first handles (device — batch-read at rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep;

    /// Typed resident step. Validates `[N]` `u32` action metadata before any kernel launch.
    fn step_buffer(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        validate_action_buffer(&action, &[self.num_envs()], DeviceDType::U32, self.device())?;
        Ok(self.step_device(action.into_handle()))
    }

    /// Checked form of [`Self::step_device`].
    ///
    /// Validates that `action` contains exactly `[num_envs]` contiguous `u32` values before
    /// launching a kernel. An error leaves resident state unchanged. A raw CubeCL handle does not
    /// expose its originating device, so callers must still guarantee it belongs to the default
    /// WGPU device; prefer [`Self::step_buffer`] when device metadata is available.
    fn step_device_checked(&mut self, action: Handle) -> GymnasiumResult<DeviceStep> {
        // SAFETY: this legacy raw method documents the default-WGPU origin requirement. New code
        // should use step_buffer so that the unsafe import remains at the producer adapter.
        let action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                action,
                vec![self.num_envs()],
                DeviceDType::U32,
                self.device().clone(),
            )?
        };
        self.step_buffer(action)
    }
}

/// A GPU-resident CONTINUOUS-action environment whose observation is an on-device packed state
/// vector, drivable fully on-device. The continuous sibling of [`ResidentPixelEnv`]: implemented by
/// each resident continuous-control env so a single generic actor-critic trainer (see oniro's
/// resident SAC/PPO/TD-MPC2) is monomorphized over any of them. Associated consts describe the
/// fixed observation width and the (symmetric) action bounds so the consumer can size its policy /
/// critic nets and scale a squashed action without a host round-trip.
#[cfg(feature = "cubecl-wgpu")]
pub trait ResidentContinuousEnv {
    /// Resident environments reset completed lanes on the next [`Self::step_device`] call.
    ///
    /// After a transition reports `terminated` or `truncated`, the current observation remains
    /// that transition's final observation until the next step. That next step ignores the action
    /// for completed lanes, emits their reset observation, sets `first = 1`, and reports zero
    /// reward/end flags for those lanes.
    const AUTO_RESET_MODE: VectorAutoResetMode = VectorAutoResetMode::NextStep;

    /// Observation width (elements per lane in the packed `[N, OBS_DIM]` obs buffer).
    const OBS_DIM: usize;
    /// Continuous action dimensionality.
    const ACT_DIM: usize;
    /// Per-dimension lower action bound (envs here are symmetric: `ACTION_LOW == -ACTION_HIGH`).
    const ACTION_LOW: f32;
    /// Per-dimension upper action bound; a `tanh`-squashed policy output scales by this.
    const ACTION_HIGH: f32;
    /// Per-dimension lower action bounds. Length must equal [`Self::ACT_DIM`].
    const ACTION_LOW_PER_DIM: &'static [f32];
    /// Per-dimension upper action bounds. Length must equal [`Self::ACT_DIM`].
    const ACTION_HIGH_PER_DIM: &'static [f32];
    /// The on-device autoreset step cap — the number of steps after which a non-terminating lane
    /// resets (Pendulum never self-terminates, so this is its whole episode; MountainCarContinuous
    /// also terminates at the goal). Also the natural single-episode horizon for a greedy eval.
    const MAX_EPISODE_STEPS: usize;

    /// Validated per-dimension action bounds.
    ///
    /// This makes multi-dimensional implementations fail clearly when their metadata drifts from
    /// [`Self::ACT_DIM`] or contains a non-finite/inverted interval.
    fn action_bounds() -> GymnasiumResult<(&'static [f32], &'static [f32])>
    where
        Self: Sized,
    {
        let low = Self::ACTION_LOW_PER_DIM;
        let high = Self::ACTION_HIGH_PER_DIM;
        if low.len() != Self::ACT_DIM || high.len() != Self::ACT_DIM {
            return Err(GymnasiumError::ValueError(format!(
                "resident action bounds must each contain ACT_DIM={} values, got low={} and high={}",
                Self::ACT_DIM,
                low.len(),
                high.len()
            )));
        }
        for (dimension, (&lower, &upper)) in low.iter().zip(high).enumerate() {
            if !lower.is_finite() || !upper.is_finite() || lower > upper {
                return Err(GymnasiumError::ValueError(format!(
                    "resident action bounds at dimension {dimension} must be finite and ordered, \
                     got [{lower}, {upper}]"
                )));
            }
        }
        Ok((low, high))
    }

    /// Build a resident env for `num_envs` lanes with RNG `seed`. All lanes start "done", so the
    /// first [`Self::reset`] draws a fresh on-device init state per lane.
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the default WGPU device selector.
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, WgpuDevice::default())
    }

    /// Fallible constructor with an explicit WGPU device selector.
    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// WGPU device selector used by this environment.
    fn device(&self) -> &WgpuDevice;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_handle`/`step_device` sees the fresh states.
    fn reset(&mut self);

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` device obs buffer,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    fn obs_packed_handle(&self) -> Handle;

    /// Typed view of [`Self::obs_packed_handle`] with `[N, OBS_DIM]`, `f32`, and device metadata
    /// attached.
    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        // SAFETY: the trait implementation produces this handle with the default WGPU client.
        unsafe {
            CubeClWgpuBuffer::try_from_handle(
                self.obs_packed_handle(),
                vec![self.num_envs(), Self::OBS_DIM],
                DeviceDType::F32,
                self.device().clone(),
            )
        }
    }

    /// One resident step driven by a DEVICE `f32` action handle (`[N, ACT_DIM]` torque/force
    /// values, straight from an on-device policy). Advances the resident state + `done` in place;
    /// returns this transition's reward/terminated/truncated/first handles (device — batch-read at
    /// rollout end).
    fn step_device(&mut self, action: Handle) -> DeviceStep;

    /// Typed resident step. Validates `[N, ACT_DIM]` `f32` action metadata before any kernel
    /// launch.
    fn step_buffer(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        validate_action_buffer(
            &action,
            &[self.num_envs(), Self::ACT_DIM],
            DeviceDType::F32,
            self.device(),
        )?;
        Ok(self.step_device(action.into_handle()))
    }

    /// Checked form of [`Self::step_device`].
    ///
    /// Validates that `action` contains exactly `[num_envs, ACT_DIM]` contiguous `f32` values
    /// before launching a kernel. An error leaves resident state unchanged. A raw CubeCL handle
    /// does not expose its originating device, so callers must still guarantee it belongs to the
    /// default WGPU device; prefer [`Self::step_buffer`] when device metadata is available.
    fn step_device_checked(&mut self, action: Handle) -> GymnasiumResult<DeviceStep> {
        // SAFETY: this legacy raw method documents the default-WGPU origin requirement. New code
        // should use step_buffer so that the unsafe import remains at the producer adapter.
        let action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                action,
                vec![self.num_envs(), Self::ACT_DIM],
                DeviceDType::F32,
                self.device().clone(),
            )?
        };
        self.step_buffer(action)
    }
}

#[cfg(all(test, feature = "cubecl-wgpu"))]
mod tests {
    use super::{cube_grid, fold_seed};
    use cubecl::prelude::CubeCount;

    #[test]
    fn resident_seed_fold_preserves_legacy_range_and_mixes_high_bits() {
        assert_eq!(fold_seed(0), 0);
        assert_eq!(fold_seed(u64::from(u32::MAX)), u32::MAX);
        assert_ne!(fold_seed(7), fold_seed((1u64 << 32) | 7));
        assert_ne!(fold_seed(7), fold_seed((2u64 << 32) | 7));
    }

    #[test]
    fn resident_cube_grid_covers_entire_u32_domain_without_panicking() {
        let CubeCount::Static(x, y, z) = cube_grid(u32::MAX) else {
            panic!("resident cube grids must be static");
        };
        assert!(x <= 65_535 && y <= 65_535 && z <= 65_535);
        assert!(u64::from(x) * u64::from(y) * u64::from(z) >= u64::from(u32::MAX));
    }
}
