//! PRIVATE simulation-policy owner for the resident area: the shared resident state/autoreset
//! buffer lifecycle ([`ResidentCore`]), the per-step buffer protocol ([`StepBuffers`]), and the
//! in-kernel [`hash_draw()`] PRNG every reset/respawn draw maps onto (`#[cube]` also emits a
//! same-named module, so the link is disambiguated to the function). Each resident env keeps only
//! its own `#[cube(launch)]` kernels and env-specific extras (action handles, `step_count`,
//! `pipe_serial`); the alloc/commit/transition-assembly policy lives here once.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{GymnasiumError, GymnasiumResult};

use super::runtime::{
    catch_provider_panic, fold_seed, fresh_u32_flag_buffer, launch_dims, runtime_client,
    validate_buffer_bytes, validate_launch_elements,
};
use super::DeviceStep;

/// A uniform draw in `[lo, lo+span)` from a hashed counter — the in-kernel murmur3 PRNG (u32-only;
/// WGSL has no u64), drawing a fresh on-device init/respawn value at each episode reset (or, for
/// [`super::super::flappy_cubecl`], each pipe respawn). The ONE canonical finalizer shared by every
/// resident env's autoreset kernel, each mapping its own draw onto this same hash: CartPole's
/// `[-0.05, 0.05)` init state, Pendulum's `θ ∈ [-π, π)` / `θ̇ ∈ [-1, 1)` init state,
/// MountainCarContinuous's `position ∈ [-0.6, -0.4)` init state, and Flappy's `[3, 13)` pipe-gap
/// centre.
#[cube]
pub(crate) fn hash_draw(counter: u32, lo: f32, span: f32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    lo + (f32::cast_from(masked) / 16777216.0f32) * span
}

/// The device buffers one on-device autoreset step reads and writes, handed to an env's launch
/// closure by [`ResidentCore::step`]. The four `in_*` handles are clones of the resident state the
/// core holds; the four `out_*` handles are the fresh per-step outputs the core allocates and then
/// commits (`out_state`→state, `out_terminated`→done). An env's closure passes these to its own
/// `#[cube(launch)]` kernel alongside the env-specific extras it owns (the action handle, the
/// continuous envs' per-lane `step_count`, Flappy's `pipe_serial`), so ONLY the kernel call and
/// those extras stay per-env; the buffer alloc / grid dimensioning / state commit / [`DeviceStep`]
/// assembly are shared.
pub(crate) struct StepBuffers {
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
/// spaces, and per-lane extras such as `step_count`/`pipe_serial`). `pub(crate)` internal
/// detail: it adds no public API (the envs' public surface is unchanged).
///
/// Determinism: the outputs an env reads back (obs / reward / terminated / truncated / first)
/// depend only on the buffer CONTENTS and the kernel logic. `ResidentCore` only owns the common
/// alloc/commit sequence and the immutable zero signal used by environments without truncation.
pub(crate) struct ResidentCore {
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
        validate_buffer_bytes(num_envs, core::mem::size_of::<u32>(), "resident lane flags")?;
        catch_provider_panic(
            "resident runtime acquisition and initial allocation",
            || {
                let client = runtime_client(&device);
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
            },
        )
    }

    /// WGPU client for this environment's selected device (acquired through the resident area's
    /// one private [`runtime_client`] acquisition point).
    pub fn client(&self) -> ComputeClient<WgpuRuntime> {
        runtime_client(&self.device)
    }

    /// WGPU device selector used by this environment.
    pub const fn device(&self) -> &WgpuDevice {
        &self.device
    }

    /// Reset the shared autoreset flags for an all-lanes reset: `done` all-1s (so the next launch
    /// autoresets every lane) and `episode` all-0s. The caller then launches one zero-action step
    /// (its own kernel) to draw fresh on-device init states; the continuous envs additionally
    /// re-zero their `step_count` (and Flappy its `pipe_serial`).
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
        // consumer (e.g. `obs_packed_buffer`'s copy source) is never mutated in place afterwards.
        self.state = out_state;
        self.done = out_terminated.clone();
        DeviceStep::from_signals(
            out_reward,
            out_terminated,
            self.zero_flags(),
            out_first,
            n,
            self.device.clone(),
        )
    }
}
