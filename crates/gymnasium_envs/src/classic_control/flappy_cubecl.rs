//! A fully device-resident "Flappy"/dodge environment — the first *real
//! image* env in the wedge: unlike the CartPole pixel render (whose channel-1 bakes
//! `x + x_dot·dt`, handing the policy its velocity), this env renders a SINGLE honest frame, so
//! bird velocity is recoverable only by differencing frames over time (the consumer supplies a
//! frame-stack). Physics + render + reward all run on-device; the observation never leaves the
//! CubeCL runtime.
//!
//! Dynamics (a 16×16 frame doubling as the coordinate system): a bird at a fixed column falls
//! under gravity; the `flap` action sets an upward velocity. One pipe scrolls in from the right
//! with a vertical gap; clearing it (pipe exits the left edge) respawns a fresh pipe with a new
//! gap drawn on-device (in-kernel murmur3, keyed on `(seed, lane, episode, respawn serial)` — the
//! per-lane serial counts respawns within the current episode, so every successive respawn draws
//! a fresh gap, deterministically per seed). Reward is a DENSE
//! `+1` per surviving step (so episodes lengthen as the policy improves, like CartPole);
//! termination is a collision with the pipe body or the floor/ceiling, and the kernel never
//! truncates (the host row's 500-step cap is a registry `TimeLimit`). NextStep autoreset is
//! on-device (a terminated lane resets next step with ZERO host sync), mirroring
//! [`super::cart_pole_cubecl::ResidentCartPole`].
//!
//! f32 on every runtime → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic physics
//! and gap parameters use each lane's parameter buffer. Constructors check element/byte extents
//! and the u32 index limit; tiled kernels length-guard lanes, and provider memory limits apply.

#[cfg(any(feature = "cubecl-cpu", all(test, not(feature = "cubecl-wgpu"))))]
use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
#[cfg(test)]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, EnvParams, GymnasiumResult, MutationDisposition, Scene,
};

use super::flappy_params::{FLAPPY_PARAM_COUNT, FlappyParams};
use super::resident::ResidentSceneEnv;
use super::{flappy_params as param_layout, resident};

/// Flappy's per-lane scene, drawn from the resident state rather than from the rendered pixels.
///
/// The pixel lease is a 16x16 raster; a scene is resolution-independent, so a terminal tile
/// renders crisply at any size. Both views exist because they answer different questions: the
/// raster is what a conv policy sees, the scene is what a person reads.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentFlappy<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>> {
        let values = family::state_values(&self.core, Self::OBS_DIM, "Flappy scene state")?;
        #[allow(
            unknown_lints,
            clippy::chunks_exact_to_as_chunks,
            reason = "a generic type's associated constant cannot size `as_chunks`"
        )]
        let rows = values.chunks_exact(Self::OBS_DIM);
        family::lane_scenes(
            &self.core,
            "Flappy",
            Self::OBS_DIM,
            rows,
            super::visual::FlappyState::from_obs,
            super::visual::flappy_scene,
        )
    }
}

#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::family::{
    self, Boundary, OutputLaunch, OutputPass, RESIDENT_CUBE_BLOCK, ResidentFamily, StepKernel,
};
use super::resident::{ActionValidationSpec, DeviceStep, ResidentCore, ResidentPixelEnv};

// ---- World layout (16×16 frame == coordinate system; y grows downward). -----------------------
// The frame size is baked; the physics and pipe geometry (gravity, flap velocity, scroll speed,
// gap half-height, gap draw range, bird half-extent) are per-lane parameters read from the
// `params` row (see `FlappyParams` and `param_layout`).
//
// The pipe-gap centre is drawn via the shared `super::resident::hash_draw(counter, low, span)`
// with the lane's `gap_draw_low`/`gap_draw_span` — a uniform draw in `[low, low + span)` from the
// same in-kernel murmur3 PRNG every resident env uses. Draws a fresh pipe gap entirely on-device at each respawn /
// episode reset. Mid-episode respawn draws additionally mix the per-lane respawn serial
// (`serial * 2246822519`, xxhash's PRIME32_2, decorrelating it from the lane/episode mixes), so
// successive respawns within one episode use different counters. Finite hash/float outputs can
// repeat; serial 0 mixes to a no-op, keeping
// the first respawn of every episode on the historical `(seed, lane, episode)`-only stream.

/// Fully on-device Flappy step WITH NextStep autoreset (the resident collector's core). Live lanes
/// step physics (gravity + flap, pipe scroll + respawn), termination (pipe / floor / ceiling), and
/// a dense `+1` reward; a lane whose autoreset flag is set (it terminated last step) is RESET
/// instead — fresh init drawn on-device (`bird` centred at rest, new gap via
/// `super::resident::hash_draw`), `reward = 0`, per-lane `episode` (counter slot 0) advanced and
/// `pipe_serial` (slot 1) zeroed. The flags follow the counters in `counters` and each step stores
/// the value it writes to `out_terminated`, so a K-step rollout resets terminated lanes with ZERO
/// host sync.
///
/// `in_state`/`out_state` are packed `[N, 4]` lane-major (lane `i`'s dims at `state[i*4 + d]`,
/// d = 0:bird_y, 1:bird_vy, 2:pipe_x, 3:gap_y), mirroring
/// `cartpole_autoreset_step`'s packing scheme — this keeps the kernel at
/// 7 arrays (state, action, the counters with their autoreset flags, params, out_state,
/// out_terminated, out_reward), the count every resident step kernel uses; CubeCL's metadata
/// buffer, which also carries the scalar seed, makes 8 storage bindings (see
/// `resident::StepBuffers`).
///
/// `pipe_serial` is the per-lane WITHIN-episode respawn counter: zeroed on an episode reset,
/// advanced on each mid-episode pipe respawn, and mixed into the respawn gap draw so successive
/// respawns inside one episode draw fresh gaps (deterministically per seed). Serial 0 mixes to a
/// no-op, so the first pipe of an episode (reset branch) and the first mid-episode respawn keep
/// their historical draws.
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn flappy_autoreset_step(
    in_state: &[f32],
    in_action: &[u32],
    seed: u32,
    counters: &mut [u32],
    params: &[f32],
    out_state: &mut [f32],
    out_terminated: &mut [u32],
    out_reward: &mut [f32],
) {
    // `in_action` is `[N]`, so its len is N — the correct loop bound now that state is 4·N long.
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of FLAPPY_PARAM_COUNT slots per lane. The indices
        // are the ones `flappy_params` publishes; the host test pins them against the schema.
        let p = idx * FLAPPY_PARAM_COUNT;
        let flag = resident::autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            let ep = counters[idx * 2];
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_state[idx * 4] = 8.0f32;
            out_state[idx * 4 + 1] = 0.0f32;
            out_state[idx * 4 + 2] = 16.0f32;
            out_state[idx * 4 + 3] = resident::hash_draw(
                base ^ 5u32,
                params[p + param_layout::IDX_GAP_DRAW_LOW],
                params[p + param_layout::IDX_GAP_DRAW_SPAN],
            );
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let gravity = params[p + param_layout::IDX_GRAVITY];
            let bird_y = in_state[idx * 4];
            let bird_vy = in_state[idx * 4 + 1];
            let pipe_x = in_state[idx * 4 + 2];
            let gap_y = in_state[idx * 4 + 3];

            // Flap sets an upward velocity; otherwise gravity accrues (y grows downward).
            let vy = select(
                in_action[idx] == 1u32,
                params[p + param_layout::IDX_FLAP_VELOCITY],
                bird_vy + gravity,
            );
            let ny = bird_y + vy;

            // Pipe scrolls left; on exit it respawns at the right edge with a fresh gap. The draw
            // mixes the per-lane respawn serial so each successive respawn in this episode draws
            // a fresh gap; serial 0 reproduces the previous (seed, lane, episode)-only counter.
            let npx = pipe_x - params[p + param_layout::IDX_SCROLL_SPEED];
            let passed = npx < 0.0f32;
            let rpx = select(passed, 16.0f32, npx);
            let serial = counters[idx * 2 + 1];
            let rgap = select(
                passed,
                resident::hash_draw(
                    (seed
                        ^ (lane * 2654435761u32)
                        ^ (counters[idx * 2] * 40503u32)
                        ^ (serial * 2246822519u32))
                        ^ 7u32,
                    params[p + param_layout::IDX_GAP_DRAW_LOW],
                    params[p + param_layout::IDX_GAP_DRAW_SPAN],
                ),
                gap_y,
            );
            counters[idx * 2 + 1] = select(passed, serial + 1u32, serial);

            // Collision: bird overlaps the pipe column band AND is outside the gap.
            let dxr = rpx - 4.0f32;
            let adx = select(dxr < 0.0f32, 0.0f32 - dxr, dxr);
            let in_x = select(adx < 1.5f32, 1u32, 0u32);
            let gap_half = params[p + param_layout::IDX_GAP_HALF_HEIGHT];
            let outside_gap =
                select(ny < rgap - gap_half, 1u32, 0u32) + select(ny > rgap + gap_half, 1u32, 0u32);
            let hit_pipe = in_x * select(outside_gap > 0u32, 1u32, 0u32);
            let hit_bound = select(ny < 0.0f32, 1u32, 0u32) + select(ny > 16.0f32, 1u32, 0u32);
            let crashed = hit_pipe + hit_bound;

            out_state[idx * 4] = ny;
            out_state[idx * 4 + 1] = vy;
            out_state[idx * 4 + 2] = rpx;
            out_state[idx * 4 + 3] = rgap;
            let ended = select(crashed > 0u32, 1u32, 0u32);
            out_terminated[idx] = ended;
            out_reward[idx] = 1.0f32; // dense: survived this step
            counters[flag] = ended;
        }
    }
}

/// Render each lane's state to a `[C, H, W]` grayscale frame on-device (C = 1: a SINGLE honest
/// frame — no baked velocity), packed into one `[N, 1, 16, 16]` row-major buffer. The bird is a
/// bright dot at a fixed column tracking `bird_y`; the pipe is a bright vertical bar at `pipe_x`
/// with a hole at the gap `[gap_y ± gap_half_height]` (the lane's parameter). Velocity is deliberately NOT drawn, so the consumer must
/// stack frames to recover it (the wedge's real-image regime). Baked 16×16×1 (must match
/// `ResidentFlappy::RENDER_{C,H,W}`).
///
/// `in_state` is packed `[N, 4]` lane-major (see [`flappy_autoreset_step()`]'s doc for the field
/// order); `bird_vy` (d=1) isn't needed for rendering.
#[cube(launch)]
fn render_flappy(in_state: &[f32], params: &[f32], out: &mut [f32]) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS;
        let w = 16usize;
        let h = 16usize;
        let hw = h * w; // 256 per channel; C = 1
        let i = idx / hw; // lane
        let pix = idx - i * hw;
        let r = pix / w; // row
        let col = pix - r * w; // col
        let rf = f32::cast_from(u32::cast_from(r));
        let cf = f32::cast_from(u32::cast_from(col));

        let by = in_state[i * 4];
        let px = in_state[i * 4 + 2];
        let gy = in_state[i * 4 + 3];

        // Bird: a dot near column 4 at row `by`.
        let dbx0 = cf - 4.0f32;
        let dbx = select(dbx0 < 0.0f32, 0.0f32 - dbx0, dbx0);
        let dby0 = rf - by;
        let dby = select(dby0 < 0.0f32, 0.0f32 - dby0, dby0);
        let is_bird = select(dbx < 1.5f32, select(dby < 1.5f32, 1.0f32, 0.0f32), 0.0f32);

        // Pipe: a vertical bar at column `px`, with a hole where the row is inside the gap.
        let dpx0 = cf - px;
        let dpx = select(dpx0 < 0.0f32, 0.0f32 - dpx0, dpx0);
        // The drawn hole reads the SAME per-lane gap half-height the collision test uses, or the
        // picture would desynchronise from the physics the moment a lane is retargeted.
        let gap_half = params[i * FLAPPY_PARAM_COUNT + param_layout::IDX_GAP_HALF_HEIGHT];
        let in_gap =
            select(rf >= gy - gap_half, 1u32, 0u32) * select(rf <= gy + gap_half, 1u32, 0u32);
        let pipe_col = select(dpx < 1.5f32, 1.0f32, 0.0f32);
        let is_pipe = select(in_gap > 0u32, 0.0f32, pipe_col);

        out[idx] = select(is_bird > is_pipe, is_bird, is_pipe);
    }
}

/// A device-resident batched Flappy/dodge on CubeCL runtime `R` — the real-image wedge env. State
/// (`bird_y, bird_vy, pipe_x, gap_y`) lives as device handles held across steps;
/// [`Self::step_device`] runs one on-device step (physics + termination + dense reward + on-device
/// NextStep autoreset via an in-kernel murmur3 PRNG) and [`ResidentPixelEnv::render_packed_buffer`]
/// renders a
/// single honest frame without an observation host round-trip. Its checked action door
/// synchronously reads reusable validity flags; [`ResidentFlappy::step_device_unchecked`]
/// omits that readback when the caller proves the action contract. Implements [`ResidentPixelEnv`], so
/// oniro's generic conv-DQN collector drives it exactly like the resident CartPole.
///
/// f32 on every runtime → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic physics
/// and gap parameters use each lane's buffer. Constructors check lane extents and the u32
/// index limit; provider memory limits still apply.
#[derive(Debug)]
pub struct ResidentFlappy<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, OBS_DIM]` lane-major state (lane `i`'s dims at
    /// `state[i*OBS_DIM + d]`, d = 0:bird_y, 1:bird_vy, 2:pipe_x, 3:gap_y), the `done`/`episode`
    /// autoreset flags and the RNG seed. Packing the four per-dim arrays into one buffer keeps the
    /// autoreset kernel's storage-buffer count down (the per-stage count and the adapter limit it
    /// must fit are in `ResidentCore::counters`), mirroring
    /// [`super::cart_pole_cubecl::ResidentCartPole`].
    /// The per-lane WITHIN-episode pipe-respawn counter (mixed into the mid-episode respawn gap
    /// draw so successive respawns in one episode draw fresh gaps; zeroed by the kernel's reset
    /// branch on every episode start) lives in this core's merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentFlappy`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentFlappy = ResidentFlappy<WgpuRuntime>;

/// [`ResidentFlappy`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentFlappy = ResidentFlappy<CpuRuntime>;

impl<R: CubeClBackend> ResidentFlappy<R> {
    /// Flappy observation dimensionality (`bird_y, bird_vy, pipe_x, gap_y`).
    pub const OBS_DIM: usize = 4;

    /// Build a resident Flappy for `num_envs` lanes with RNG `seed`. All lanes start "done", so
    /// the first [`Self::reset_env`] draws a fresh on-device init state per lane.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    #[must_use = "retain the resident environment for subsequent operations"]
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident Flappy configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_with_params_on`], called with the default
    /// [`FlappyParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, FlappyParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// [`FlappyParams`] is the one owner of this kernel's numbers, shared with the
    /// host twin [`super::flappy::FlappyEnv`] and cast once to `f32` for the device.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain
    /// or a `Static` field differs from its schema default, if `num_envs` is zero, or if the lane
    /// layout overflows `usize` or the `u32` kernel-index limit, and returns the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    ///
    /// [`GymnasiumError::DependencyError`]: gymnasium_core::GymnasiumError::DependencyError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: FlappyParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        family::try_new_with_params_on(num_envs, seed, &params, device)
    }

    /// Device selector used by this environment.
    #[must_use]
    pub const fn device(&self) -> &R::Device {
        self.core.device()
    }

    /// Give every lane the same parameters, taking effect on the next launch.
    ///
    /// A lane that autoresets on that launch draws its fresh state from the new bounds in the
    /// kernel, with no host synchronisation: the parameters never leave the device between the
    /// write and the draw.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain,
    /// a `Static` field differs from its schema default, or a value is not finite once narrowed to
    /// `f32`, and the cross-field [`GymnasiumError::InvalidConfigError`] of
    /// [`EnvParams::validate`]. Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// or with [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which
    /// gates the environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_params(&mut self, params: FlappyParams) -> GymnasiumResult<()> {
        family::set_params(self, params)
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.11 exposes no sub-range device write through `Client`, so this uploads the
    /// whole `[N, P]` buffer from the host mirror. That is one allocation and no readback, which
    /// is why the mirror exists.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below the lane count or if a field
    /// of `params` is outside its schema domain, a `Static` field differs from its schema default,
    /// or a value is not finite once narrowed to `f32`, and the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::SetParams`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lane_params(&mut self, lane: usize, params: FlappyParams) -> GymnasiumResult<()> {
        family::set_lane_params(self, lane, params)
    }

    /// Change selected lanes with one replacement parameter upload.
    ///
    /// All candidates and lane indices are validated before installation. Duplicate indices
    /// are rejected; an empty batch performs no upload. Previously retained leases remain valid.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// before any candidate is checked. Returns [`GymnasiumError::ValueError`] if a lane index is
    /// out of range or repeated, or if a candidate's field is outside its schema domain, a `Static`
    /// field differs from its schema default, or a value is not finite once narrowed to `f32`, and
    /// the cross-field [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`] for a
    /// candidate that fails it. Returns [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lanes_params(&mut self, updates: &[(usize, FlappyParams)]) -> GymnasiumResult<()> {
        family::set_lanes_params(self, updates)
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; invalid caller actions leave this unchanged.
    /// This runtime query also observes failed readbacks drained after cancellation.
    #[must_use]
    pub fn disposition(&self) -> MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    /// One on-device step driven by a host action row (uploads it first); the transition carries
    /// no observation.
    #[cfg(test)]
    fn launch_step(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>> {
        family::launch_host_step(
            self,
            actions,
            <Self as ResidentPixelEnv<R>>::N_ACTIONS,
            "Flappy",
            "Flappy host action upload and step launch",
        )
    }

    /// The CURRENT resident state RENDERED as pixels in a fresh `[N, C, H, W]` buffer: the bare
    /// handle under [`ResidentPixelEnv::render_packed_buffer`]'s typed lease.
    #[cfg(test)]
    fn render_packed_handle(&self) -> GymnasiumResult<Handle> {
        family::output_handle(self, &Self::OBSERVATION)
    }

    /// Reset every lane on-device. A failed provider boundary records the shared resident health
    /// disposition; unknown provider state is terminal because CubeCL cannot prove reset safety.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or if replacing the autoreset
    /// flags or the reset launch fails; that failure is classified
    /// [`MutationDisposition::ProviderUnknown`] (or [`MutationDisposition::Poisoned`] once the
    /// launch has committed state) and gates the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        family::try_reset_device(self)
    }

    /// Compatibility reset convenience. Use [`Self::try_reset_device`] for a typed provider
    /// error; this method records a failure in the resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }
}

impl<R: CubeClBackend> ResidentPixelEnv<R> for ResidentFlappy<R> {
    const N_ACTIONS: usize = 2;
    // A single honest frame (RENDER_C = 1) with no baked velocity → stack 4 to recover motion.
    const FRAME_STACK: usize = 4;
    const RENDER_C: usize = 1;
    const RENDER_H: usize = 16;
    const RENDER_W: usize = 16;

    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, device)
    }

    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &R::Device {
        self.core.device()
    }

    fn reset_env(&mut self) {
        let _ = self.try_reset_device();
    }

    fn try_reset_env(&mut self) -> GymnasiumResult<()> {
        self.try_reset_device()
    }

    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        family::observation_lease(self)
    }

    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device(self, action)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device_async(self, action).await
    }
}

/// Draw `render_flappy` with one output pixel per unit.
fn launch_render<R: CubeClBackend>(
    client: &Client,
    num_envs: usize,
    state: BufferArg,
    params: BufferArg,
    out: BufferArg,
) {
    let pixels = num_envs
        * <ResidentFlappy<R> as ResidentPixelEnv<R>>::RENDER_C
        * <ResidentFlappy<R> as ResidentPixelEnv<R>>::RENDER_H
        * <ResidentFlappy<R> as ResidentPixelEnv<R>>::RENDER_W;
    let (cubes, dim) = resident::launch_dims(client, pixels as u32, RESIDENT_CUBE_BLOCK);
    render_flappy::launch(client, cubes, dim, state, params, out);
}

/// The resident Flappy's kernels and layout: a packed `[N, OBS_DIM]` state, the episode counter
/// plus the within-episode respawn serial (all-0s at construction; the kernel's reset branch
/// re-zeroes it on each episode start), one of two actions per lane, a terminal `done`, and the
/// `[N, 1, 16, 16]` render as the observation.
impl<R: CubeClBackend> ResidentFamily for ResidentFlappy<R> {
    type Runtime = R;
    type Params = FlappyParams;
    const STATE_DIM: usize = Self::OBS_DIM;
    const COUNTER_SLOTS: usize = 2;
    const ACTION: ActionValidationSpec = ActionValidationSpec::Discrete {
        n_actions: <Self as ResidentPixelEnv<R>>::N_ACTIONS,
    };
    const OUTPUT_EXTENTS: &'static [(usize, &'static str)] = &[(
        <Self as ResidentPixelEnv<R>>::RENDER_C
            * <Self as ResidentPixelEnv<R>>::RENDER_H
            * <Self as ResidentPixelEnv<R>>::RENDER_W,
        "Flappy render",
    )];
    const STEP: StepKernel = flappy_autoreset_step::launch;
    const BOUNDARY: Boundary = Boundary::Terminal;
    const OBSERVATION: OutputPass = OutputPass {
        label: "Flappy render allocation and launch",
        row: &[
            <Self as ResidentPixelEnv<R>>::RENDER_C,
            <Self as ResidentPixelEnv<R>>::RENDER_H,
            <Self as ResidentPixelEnv<R>>::RENDER_W,
        ],
        launch: OutputLaunch::WithParams(launch_render::<R>),
    };
    const RESET_LABEL: &'static str = "Flappy reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "Flappy unchecked resident step launch";
    #[cfg(test)]
    const POST_COMMIT_LABEL: &'static str = "Flappy post-commit output boundary";

    fn from_core(core: ResidentCore<R>) -> Self {
        Self { core }
    }

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }
}

impl<R: CubeClBackend> ResidentFlappy<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. The action payload, physics,
    /// termination, reward, and pixel observation remain on the selected device; this method
    /// performs no host validation or device-to-host readback. Transition outputs remain fresh so
    /// outstanding [`DeviceStep`] leases survive later steps.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Step`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]); with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL fails while allocating or launching the
    /// step; or with [`MutationDisposition::Poisoned`] if a failure follows the state commit
    /// (assembling the transition's end flags or observation). The last two gate the environment
    /// until it is reconstructed. Action values are not checked, so an invalid action is not
    /// reported.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    ///
    /// # Safety
    ///
    /// The caller must prove that `action`'s raw handle came from the same
    /// `R::client(self.device())` (CubeCL exposes no raw-handle origin/device identity),
    /// has the actual contiguous `[self.num_envs()]` `u32` extent and dtype described by its typed
    /// lease, contains only values in `[0, <Self as ResidentPixelEnv<R>>::N_ACTIONS)`, does not alias
    /// any environment-owned state or scratch allocation, and remains alive and unmodified for
    /// the launch. The typed lease metadata can itself be forged through its unsafe constructor,
    /// so the caller owns these raw-handle, shape, and dtype proofs. Violating them can bind
    /// foreign memory or make the kernel read out of bounds.
    ///
    /// "Alive for the launch" lasts until the step has run, not until this call returns: this
    /// environment queues its work on the CubeCL stream of the thread that built it, and CubeCL
    /// does not keep a queued launch's inputs reserved. An action allocated from any other thread
    /// must be kept until a read of this step's output has submitted the step.
    ///
    /// The checked doors meet the aliasing rule by passing a fresh copy that their validation
    /// launch wrote and nothing else retains.
    pub unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        // SAFETY: forwarded to this method's caller contract above.
        unsafe { family::step_device_unchecked(self, action) }
    }
}

#[cfg(test)]
mod tests {
    use cubecl_runtime::runtime::Runtime;

    use super::*;
    use crate::classic_control::FlappyState;
    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = CpuRuntime;
    type Dev = <Rt as Runtime>::Device;
    type TestEnv = ResidentFlappy<Rt>;

    /// Host replica of the shared `super::resident::hash_draw`'s murmur3 finalizer (mapped to
    /// Flappy's `[3, 13)` gap range), bit-for-bit (WGSL `u32` arithmetic wraps like Rust's
    /// `wrapping_*`): lets the test compute the exact gap the kernel MUST draw for a known
    /// `(seed, lane, episode)`, independent of the kernel itself.
    fn gap_draw_host(counter: u32) -> f32 {
        let mut h = counter;
        h ^= h >> 16;
        h = h.wrapping_mul(0x85ebca6b);
        h ^= h >> 13;
        h = h.wrapping_mul(0xc2b2ae35);
        h ^= h >> 16;
        let masked = h & 0x00ff_ffff;
        3.0f32 + (masked as f32 / 16_777_216.0f32) * 10.0f32
    }

    /// Host replica of the mid-episode-respawn branch's hash mixing: `seed`, `lane`, `episode`
    /// AND the per-lane within-episode respawn `serial`, so every respawn in one episode draws a
    /// fresh gap. `serial = 0` reproduces the previous `(seed, lane, episode)`-only counter
    /// bit-for-bit, so the first mid-episode respawn of every episode keeps its historical draw.
    fn respawn_gap_host(seed: u32, lane: u32, episode: u32, serial: u32) -> f32 {
        let base = (seed ^ lane.wrapping_mul(2654435761))
            ^ episode.wrapping_mul(40503)
            ^ serial.wrapping_mul(2246822519);
        gap_draw_host(base ^ 7)
    }

    /// Regression test for the mid-episode-respawn gap bug: a pipe scrolling off the left edge
    /// mid-episode must draw its new gap with `episode` mixed into the hash, exactly like the
    /// full-episode-reset branch — otherwise a lane's mid-episode pipe-gap sequence is IDENTICAL
    /// every episode (memorizable, and not what the module doc promises). Directly engineers
    /// device state to be one physics step away from a mid-episode respawn (`pipe_x = 0.5`, so
    /// the next step's `pipe_x - 1.0 < 0` triggers the respawn branch immediately), bypassing the
    /// need to survive many steps of gravity/pipe-scroll to reach that branch naturally. The bird
    /// is centered at rest, so the collision check (against the respawned pipe at `x = 16`) can't
    /// fail regardless of which gap gets drawn.
    #[test]
    fn mid_episode_respawn_gap_mixes_episode_counter() {
        let seed = 42u32;
        let mut env = TestEnv::new(1, seed as u64);
        let client = Rt::client(&Dev::default());

        let mut respawn_gap_for = |episode: u32| -> f32 {
            // Packed `[N, OBS_DIM]` lane-major state (N=1): bird_y=8 (rest), bird_vy=0,
            // pipe_x=0.5 (one step from a mid-episode respawn), gap_y=8 (overwritten by the
            // respawn draw this step). The respawn serial is re-zeroed so each scenario is the
            // FIRST respawn of its episode (the serial-0 draw this oracle pins).
            env.core.state =
                client.create_from_slice(f32::as_bytes(&[8.0f32, 0.0f32, 0.5f32, 8.0f32]));
            // Counter slot 0 is the episode, slot 1 the within-episode respawn serial.
            env.core.engineer_mid_episode(&[episode, 0u32]);
            env.launch_step(&[0u32])
                .expect("valid Flappy host action row");
            f32::from_bytes(&client.read_one_unchecked(env.core.state.clone())).to_vec()[3]
        };

        let gap_ep0 = respawn_gap_for(0);
        let gap_ep1 = respawn_gap_for(1);
        let gap_ep7 = respawn_gap_for(7);

        let tol = 1e-3;
        for (ep, actual) in [(0u32, gap_ep0), (1, gap_ep1), (7, gap_ep7)] {
            let expected = respawn_gap_host(seed, 0, ep, 0);
            assert!(
                (actual - expected).abs() < tol,
                "mid-episode respawn gap at episode {ep} = {actual}, expected {expected} \
                 (episode-mixed host oracle)"
            );
        }

        // The bug this guards: pre-fix, the respawn branch ignored `episode` entirely, so every
        // episode's mid-episode respawn drew the SAME gap for a given lane (memorizable across
        // episodes). WITHIN-episode variation across successive respawns is pinned separately by
        // `successive_respawns_within_one_episode_draw_fresh_gaps_deterministically`.
        assert_ne!(
            gap_ep0, gap_ep1,
            "mid-episode respawn gap must differ across episodes for the same lane"
        );
        assert_ne!(gap_ep0, gap_ep7);
        assert_ne!(gap_ep1, gap_ep7);
    }

    /// Regression test for the WITHIN-episode respawn gap bug: the respawn draw was keyed on
    /// `(seed, lane, episode)` only, so the 2nd, 3rd, ... pipe respawn inside ONE episode redrew
    /// the IDENTICAL gap — a memorizable within-episode pattern the module doc never promised.
    /// Successive respawns must draw fresh gaps, deterministically per seed, while the FIRST
    /// respawn of an episode keeps its historical `(seed, lane, episode)`-only draw
    /// (respawn-serial 0 mixes to a no-op), so only 2nd-and-later within-episode respawn draws
    /// change relative to the previous stream.
    ///
    /// Harness: engineers device state to be one physics step from a mid-episode respawn
    /// (`pipe_x = 0.5`) before each step, WITHOUT touching the per-lane `done`/`episode` (or, after
    /// the fix, respawn-serial) buffers between steps — so consecutive iterations are successive
    /// respawns within the SAME episode. The bird is centred at rest, so no collision can occur
    /// regardless of which gap gets drawn.
    #[test]
    fn successive_respawns_within_one_episode_draw_fresh_gaps_deterministically() {
        let seed = 42u32;
        let episode = 3u32;
        let client = Rt::client(&Dev::default());

        let respawn_gaps = |env: &mut TestEnv, count: usize| -> Vec<f32> {
            env.core.engineer_mid_episode(&[episode, 0u32]);
            let mut gaps = Vec::with_capacity(count);
            for _ in 0..count {
                // Packed `[N, OBS_DIM]` lane-major state (N=1): bird_y=8 (rest), bird_vy=0,
                // pipe_x=0.5 (one step from a respawn), gap_y=8 (overwritten by the draw).
                env.core.state =
                    client.create_from_slice(f32::as_bytes(&[8.0f32, 0.0f32, 0.5f32, 8.0f32]));
                env.launch_step(&[0u32])
                    .expect("valid Flappy host action row");
                gaps.push(
                    f32::from_bytes(&client.read_one_unchecked(env.core.state.clone())).to_vec()[3],
                );
            }
            gaps
        };

        let mut env = TestEnv::new(1, seed as u64);
        let gaps = respawn_gaps(&mut env, 3);

        // The bug: pre-fix all three draws hash the identical counter, so they are bit-equal.
        assert_ne!(
            gaps[0], gaps[1],
            "successive respawns within one episode must draw fresh gaps"
        );
        assert_ne!(gaps[1], gaps[2]);
        assert_ne!(gaps[0], gaps[2]);

        // Deterministic per seed: a fresh env replaying the same seed/episode draws the same gaps.
        let mut replay_env = TestEnv::new(1, seed as u64);
        assert_eq!(
            respawn_gaps(&mut replay_env, 3),
            gaps,
            "within-episode respawn gaps must be deterministic per seed"
        );

        // Exact host oracle per respawn serial. Serial 0 doubles as the stream-preservation
        // witness: the FIRST mid-episode respawn keeps the previous (seed, lane, episode)-only
        // draw byte-for-byte.
        let tol = 1e-3;
        for (serial, &actual) in gaps.iter().enumerate() {
            let expected = respawn_gap_host(seed, 0, episode, serial as u32);
            assert!(
                (actual - expected).abs() < tol,
                "respawn serial {serial} drew {actual}, expected {expected} (serial-mixed host \
                 oracle; serial 0 must equal the previous stream)"
            );
        }
    }

    /// How one host-versus-kernel run ended.
    #[derive(Debug, PartialEq)]
    struct TwinRun {
        /// Steps at which both twins respawned the pipe.
        respawns: Vec<usize>,
        /// Step at which both twins terminated, if any, with the bird row it ended on.
        terminated: Option<(usize, f32)>,
    }

    /// Step the host twin and the kernel from one engineered state under one parameter set and
    /// action sequence, asserting they agree on state, termination, and pixels after every step.
    ///
    /// A pipe respawn is where the two diverge by design: each draws the new gap from its own
    /// random stream. At a respawn the helper therefore compares everything the gap does not
    /// decide (bird row and velocity, the respawn column, termination, which a pipe at the
    /// right edge cannot affect), checks that each gap lies in the parameterised draw range,
    /// and then pins the host to the kernel's gap so the comparison continues exactly.
    ///
    /// Callers keep every engineered value a multiple of `0.25`, so `f32` and `f64` agree
    /// exactly until a drawn gap enters; from then on the gap is the kernel's own `f32`.
    fn run_twins(params: FlappyParams, start: FlappyState, actions: &[u32]) -> TwinRun {
        use gymnasium_core::Env;

        use super::super::flappy_params::PIPE_RESPAWN_X;
        use crate::classic_control::{FlappyConfig, FlappyEnv};

        let host_env = |state: FlappyState| {
            let mut env = FlappyEnv::new(
                FlappyConfig::default()
                    .with_seed(9)
                    .with_params(params)
                    .with_initial_state(state),
            )
            .expect("valid Flappy twin test state");
            let reset = env.reset().expect("Flappy twin test reset succeeds");
            (env, reset.observation)
        };

        let client = Rt::client(&Dev::default());
        let mut device = TestEnv::try_new_with_params_on(1, 9, params, Dev::default())
            .expect("valid Flappy parameters");
        device.core.state = client.create_from_slice(f32::as_bytes(&[
            start.bird_y as f32,
            start.bird_vy as f32,
            start.pipe_x as f32,
            start.gap_y as f32,
        ]));
        device.core.engineer_mid_episode(&[0u32, 0u32]);
        let (mut host, _) = host_env(start);

        let gap_range = params.gap_draw_low..params.gap_draw_low + params.gap_draw_span;
        let mut run = TwinRun {
            respawns: Vec::new(),
            terminated: None,
        };
        for (index, &action) in actions.iter().enumerate() {
            let before = host
                .state()
                .expect("Flappy host state exists before the parity step");
            let step = device
                .launch_step(&[action])
                .expect("Flappy resident test step accepts one action");
            let terminated = u32::from_bytes(
                &client.read_one_unchecked(
                    step.terminated_buffer()
                        .expect("Flappy step exposes its termination buffer")
                        .into_handle(),
                ),
            )[0];
            let device_state =
                f32::from_bytes(&client.read_one_unchecked(device.core.state.clone())).to_vec();
            let device_pixels = f32::from_bytes(
                &client.read_one_unchecked(
                    device
                        .render_packed_handle()
                        .expect("Flappy resident exposes its packed render buffer"),
                ),
            )
            .to_vec();

            let out = host
                .step(
                    FlappyEnv::action(action as usize)
                        .expect("Flappy parity action is within the discrete action space"),
                )
                .expect("Flappy host parity step succeeds");
            let state = host
                .state()
                .expect("Flappy host state exists after the parity step");
            assert_eq!(
                terminated == 1,
                out.terminated,
                "termination at step {index}"
            );

            let respawned = before.pipe_x - params.scroll_speed < 0.0;
            let host_observation = if respawned {
                // Everything the gap does not decide must still agree exactly.
                let host_state = [state.bird_y, state.bird_vy, state.pipe_x].map(|v| v as f32);
                assert_eq!(&device_state[..3], host_state, "state at respawn {index}");
                assert_eq!(state.pipe_x, PIPE_RESPAWN_X, "host respawn column");
                assert!(
                    gap_range.contains(&state.gap_y),
                    "host gap {} outside {gap_range:?} at step {index}",
                    state.gap_y
                );
                assert!(
                    gap_range.contains(&f64::from(device_state[3])),
                    "kernel gap {} outside {gap_range:?} at step {index}",
                    device_state[3]
                );
                run.respawns.push(index);
                // Pin the host to the kernel's gap; a pinned reset consumes no draw.
                let pinned = FlappyState::new(
                    state.bird_y,
                    state.bird_vy,
                    state.pipe_x,
                    f64::from(device_state[3]),
                );
                let (pinned_host, observation) = host_env(pinned);
                host = pinned_host;
                observation
            } else {
                let host_state =
                    [state.bird_y, state.bird_vy, state.pipe_x, state.gap_y].map(|v| v as f32);
                assert_eq!(device_state, host_state, "state after step {index}");
                out.observation
            };
            assert_eq!(
                device_pixels,
                host_observation
                    .as_slice()
                    .expect("Flappy host observation is contiguous"),
                "pixels after step {index}"
            );
            if out.terminated {
                run.terminated = Some((index, device_state[0]));
                break;
            }
        }
        run
    }

    /// The host twin steps exactly like the kernel at the defaults: from one engineered state and
    /// one action sequence, both report the same state, termination, and pixel frame every step,
    /// up to the bird striking the pipe above its gap on step 8 while still inside the frame.
    #[test]
    fn the_host_twin_matches_the_kernel_step_for_step() {
        let run = run_twins(
            FlappyParams::defaults(),
            FlappyState::new(8.0, 0.0, 14.0, 8.0),
            &[0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
        );
        assert_eq!(
            run,
            TwinRun {
                respawns: Vec::new(),
                terminated: Some((8, 0.0)),
            }
        );
    }

    /// Off the defaults the twins still agree, through a pipe respawn and into a floor exit.
    ///
    /// The pipe starts left of the bird's band and leaves the frame on step 1, so the respawned
    /// pipe (drawn from each twin's own stream) is compared honestly. The bird then falls under
    /// the stronger gravity, touches the floor row exactly on step 7 (inside the inclusive frame,
    /// so still live), and leaves it on step 8 with the pipe just outside its band.
    #[test]
    fn the_host_twin_matches_the_kernel_through_a_respawn_and_a_floor_exit() {
        let params = FlappyParams {
            gravity: 1.0,
            flap_velocity: -2.5,
            scroll_speed: 1.5,
            gap_half_height: 2.5,
            gap_draw_low: 4.0,
            gap_draw_span: 6.0,
        };
        let run = run_twins(
            params,
            FlappyState::new(8.0, 0.0, 2.0, 8.0),
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        );
        assert_eq!(
            run,
            TwinRun {
                respawns: vec![1],
                terminated: Some((8, 21.5)),
            }
        );
    }

    /// Repeated flaps under a non-default flap velocity carry the bird out of the top.
    #[test]
    fn the_host_twin_matches_the_kernel_through_a_ceiling_exit() {
        let params = FlappyParams {
            gravity: 0.25,
            flap_velocity: -2.75,
            gap_half_height: 4.0,
            ..FlappyParams::defaults()
        };
        let run = run_twins(
            params,
            FlappyState::new(3.0, 0.0, 12.0, 8.0),
            &[0, 1, 1, 1, 1],
        );
        assert_eq!(
            run,
            TwinRun {
                respawns: Vec::new(),
                terminated: Some((2, -2.25)),
            }
        );
    }
}
