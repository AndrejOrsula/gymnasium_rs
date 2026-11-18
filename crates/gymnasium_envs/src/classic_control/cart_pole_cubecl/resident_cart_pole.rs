//! The fully device-resident [`ResidentCartPole`]: device-held state, the multi-step
//! [`ResidentCartPole::step_k`] wedge API, and the [`ResidentPixelEnv`] door.

use core::num::NonZeroUsize;

#[cfg(any(feature = "cubecl-cpu", all(test, not(feature = "cubecl-wgpu"))))]
use cubecl::cpu::CpuRuntime;
use cubecl::prelude::*;
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuRuntime;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, EnvParams, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    MutationDisposition, Scene,
};

use super::super::cart_pole_params::CartPoleParams;
use super::super::resident;
#[cfg(test)]
use super::super::resident::ResidentFailureStage;
use super::super::resident::family::{
    self, Boundary, OutputLaunch, OutputPass, RESIDENT_CUBE_BLOCK, ResidentFamily, StepKernel,
};
use super::super::resident::{
    ActionValidationSpec, DeviceRead, DeviceStep, ResidentCore, ResidentDiscreteEnv,
    ResidentPixelEnv, ResidentSceneEnv,
};
use super::kernels::{CARTPOLE_CUBE_BLOCK, cartpole_autoreset_step, pack_obs, render_pixels};

// The resident launches share the family block; the host-state physics backends keep their own
// name for the same value.
const _: () = assert!(
    CARTPOLE_CUBE_BLOCK == RESIDENT_CUBE_BLOCK,
    "resident CartPole launches must use the shared family block size"
);

/// Resident CartPole's per-lane scene, drawn from the packed state lease.
///
/// The lane's own parameters set the drawing ranges, so a lane retargeted to a longer pole or a
/// wider track is drawn with one, exactly as the host environment's `render()` is.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentCartPole<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>> {
        let values = family::state_values(&self.core, Self::OBS_DIM, "CartPole scene state")?;
        #[allow(
            unknown_lints,
            clippy::chunks_exact_to_as_chunks,
            reason = "a generic type's associated constant cannot size `as_chunks`"
        )]
        let rows = values.chunks_exact(Self::OBS_DIM);
        family::lane_scenes(
            &self.core,
            "CartPole",
            Self::OBS_DIM,
            rows,
            super::super::scene::cart_pole_state,
            super::super::visual::cart_pole_scene,
        )
    }
}

/// A device-resident batched CartPole on CubeCL runtime `R` — the multi-step wedge API.
/// State (`x, x_dot, theta, theta_dot`) lives as device tensors held across steps;
/// [`Self::step_k`] runs K steps via `cartpole_autoreset_step` with no host read between
/// launches (physics + termination + reward + on-device NextStep autoreset via an in-kernel
/// murmur3 PRNG). Host action rows are uploaded one at a time; retained output buffers are read
/// back after each chunk of launches (see [`Self::set_rollout_chunk_steps`]). This is the shape
/// oniro's driver calls for GPU-resident collection.
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic physics
/// and reset parameters come from each lane's parameter buffer.
///
/// SCALE NOTE: [`Self::step_k`] tiles its kernels across a `CubeCount` grid (block =
/// `CARTPOLE_CUBE_BLOCK`). Constructors check element/byte extents and the u32 index limit;
/// provider memory limits still apply. Kernels length-guard every lane, like
/// [`CartPolePhysics::step`](super::CartPolePhysics::step). Large N is exactly where a
/// device-resident collector can beat scalar collection (which steps N envs serially). `step_k`
/// retains each step's state and transition buffers only until its chunk's readback: every
/// [`Self::rollout_chunk_steps`] steps (default [`Self::DEFAULT_ROLLOUT_CHUNK_STEPS`]) it reads
/// the chunk's retained buffers in one batched provider read, one host synchronization, and then
/// releases them. Retained device memory is therefore bounded by the chunk size, not by K, and a
/// K-step rollout pays `ceil(K / chunk)` synchronizations.
#[derive(Debug)]
pub struct ResidentCartPole<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, OBS_DIM]` lane-major state (lane `i`'s dims at
    /// `state[i*OBS_DIM + d]`, d = 0:x, 1:x_dot, 2:theta, 3:theta_dot), the `done`/`episode`
    /// autoreset flags and the RNG seed. Packing the four per-dim arrays into one buffer halves the
    /// autoreset kernel's storage-buffer count toward the adapter's per-stage limit (see
    /// `ResidentCore::counters`; native Vulkan allowed the 16-buffer per-dim form).
    core: ResidentCore<R>,
    /// Steps [`Self::step_k`] launches before reading back and releasing their retained buffers.
    rollout_chunk_steps: NonZeroUsize,
}

/// [`ResidentCartPole`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentCartPole = ResidentCartPole<WgpuRuntime>;

/// [`ResidentCartPole`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentCartPole = ResidentCartPole<CpuRuntime>;

/// One K-step device-resident rollout from [`ResidentCartPole::step_k`]: per-step,
/// per-lane sequences, read in bounded chunks during the rollout.
#[derive(Debug, Clone)]
pub struct ResidentRollout {
    /// `[K][N]` observations, each `[x, x_dot, theta, theta_dot]`.
    pub observations: Vec<Vec<[f32; 4]>>,
    /// `[K][N]` reward: 1.0 on a live step (under `sutton_barto_reward`, 0.0 while balancing and
    /// -1.0 on the terminating step), 0.0 on a reset step.
    pub rewards: Vec<Vec<f32>>,
    /// `[K][N]` termination flags.
    pub terminated: Vec<Vec<bool>>,
    /// `[K][N]` time-limit truncation flags (always false for bare CartPole).
    pub truncated: Vec<Vec<bool>>,
    /// `[K][N]` episode-start flags (lanes reset this step).
    pub first: Vec<Vec<bool>>,
}

impl<R: CubeClBackend> ResidentCartPole<R> {
    /// CartPole observation dimensionality.
    pub const OBS_DIM: usize = 4;
    /// CartPole discrete action count.
    pub const N_ACTIONS: usize = 2;
    /// Rendered pixel-obs channels (frame now + a short step ahead → encodes velocity).
    pub const RENDER_C: usize = 2;
    /// Rendered pixel-obs height. Must match the `render_pixels` kernel's baked size.
    pub const RENDER_H: usize = 16;
    /// Rendered pixel-obs width. Must match the `render_pixels` kernel's baked size.
    pub const RENDER_W: usize = 16;
    /// Default [`Self::rollout_chunk_steps`]: 256 steps per readback, which retains at most
    /// `256 · 28 · N` bytes of rollout buffers (packed state, termination, reward and episode
    /// start) on the device.
    pub const DEFAULT_ROLLOUT_CHUNK_STEPS: NonZeroUsize =
        NonZeroUsize::new(256).expect("default rollout chunk length is non-zero");

    /// Build a resident CartPole for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::reset`] draws a fresh on-device init state per lane.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    #[must_use = "retain the resident environment for subsequent operations"]
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident CartPole configuration: {error}"))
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
    /// [`CartPoleParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, CartPoleParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`CartPoleParams`] the host environment takes, cast once to
    /// `f32` for the device, and every lane starts at the same level.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain
    /// or a `Static` field differs from its schema default, if `num_envs` is zero, or if the lane
    /// layout overflows `usize` or the `u32` kernel-index limit, and returns the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: CartPoleParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        family::try_new_with_params_on(num_envs, seed, &params, device)
    }

    /// device selector used by this environment.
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
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_params(&mut self, params: CartPoleParams) -> GymnasiumResult<()> {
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
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lane_params(&mut self, lane: usize, params: CartPoleParams) -> GymnasiumResult<()> {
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
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lanes_params(&mut self, updates: &[(usize, CartPoleParams)]) -> GymnasiumResult<()> {
        family::set_lanes_params(self, updates)
    }

    /// Number of parallel lanes.
    #[must_use]
    pub fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    /// Steps [`Self::step_k`] launches between readbacks.
    #[must_use]
    pub const fn rollout_chunk_steps(&self) -> NonZeroUsize {
        self.rollout_chunk_steps
    }

    /// Set how many steps [`Self::step_k`] launches before it reads their outputs back in one
    /// batched provider read and releases them.
    ///
    /// A smaller chunk bounds retained device memory more tightly at the cost of more host
    /// synchronizations (`ceil(K / steps)` per K-step rollout); `NonZeroUsize::MAX` keeps every
    /// step until one end-of-rollout read. The chunk size changes neither the launches nor their
    /// order, so the returned trajectory is identical for every setting.
    pub const fn set_rollout_chunk_steps(&mut self, steps: NonZeroUsize) {
        self.rollout_chunk_steps = steps;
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

    /// Typed lease over the CURRENT resident STATE observation: `[N, OBS_DIM]` row-major `f32`,
    /// on-device.
    ///
    /// The state-vector counterpart of the pixel
    /// [`ResidentPixelEnv::render_packed_buffer`]
    /// lease — resident CartPole is the one env that offers both, because a state-space policy and
    /// a conv policy train on the same environment. Continuous resident envs expose the same
    /// channel through
    /// [`ResidentContinuousEnv::obs_packed_buffer`](crate::classic_control::ResidentContinuousEnv::obs_packed_buffer).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or with
    /// [`MutationDisposition::Unchanged`] wrapping a [`GymnasiumError::DependencyError`] if CubeCL
    /// panics while packing the observation. Returns [`GymnasiumError::ValueError`] if the packed
    /// buffer's byte extent does not match `[N, OBS_DIM]` `f32`; the producer allocates exactly
    /// that, so this does not occur in practice.
    ///
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    pub fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        family::output_lease(self, &Self::STATE_OBSERVATION)
    }

    /// Launch one on-device step (physics + termination + reward + autoreset) from a host action
    /// row, advance the resident state + `done` in place, and return this step's transition
    /// signals. The fresh packed `[N, OBS_DIM]` state is committed into `self.core.state` (read it
    /// back there when the host needs the observation, e.g. [`Self::reset`] / [`Self::step_k`]).
    fn launch_step(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>> {
        family::launch_host_step(
            self,
            actions,
            Self::N_ACTIONS,
            "CartPole",
            "CartPole host action upload and step launch",
        )
    }

    /// Reset all lanes without a host observation read. Provider failures are returned with the
    /// resident reset disposition; after an unknown provider failure reset is terminally gated.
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
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        family::try_reset_device(self)
    }

    /// Reset all lanes and return the initial `[N]` observations through a checked readback.
    ///
    /// # Errors
    ///
    /// Returns the errors of [`Self::try_reset_device`]. If the observation readback then fails,
    /// returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`]
    /// with [`MutationDisposition::Poisoned`] (wrapping the [`GymnasiumError::DependencyError`] of
    /// the read), which gates the environment until it is reconstructed.
    ///
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    pub fn try_reset(&mut self) -> GymnasiumResult<Vec<[f32; 4]>> {
        self.try_reset_device()?;
        let state_values =
            resident::catch_provider_panic("CartPole reset observation readback", || {
                let client = self.core.client();
                resident::read_device_values::<R, f32>(
                    &client,
                    self.core.state.clone(),
                    self.core.num_envs * Self::OBS_DIM,
                    "CartPole reset observation",
                )
            })
            .map_err(|source| {
                self.core
                    .poisoned_failure(EnvironmentOperation::Reset, source)
            })?;
        let d = Self::OBS_DIM;
        Ok((0..self.core.num_envs)
            .map(|i| {
                [
                    state_values[i * d],
                    state_values[i * d + 1],
                    state_values[i * d + 2],
                    state_values[i * d + 3],
                ]
            })
            .collect())
    }

    /// Compatibility reset convenience. Use [`Self::try_reset`] for a typed provider error; an
    /// empty vector means reset or its observation readback failed.
    #[must_use = "consume reset observations or use reset_device when only the side effect is needed"]
    pub fn reset(&mut self) -> Vec<[f32; 4]> {
        self.try_reset().unwrap_or_default()
    }

    /// Reset all lanes to fresh on-device init states WITHOUT reading the initial obs back to the
    /// host — the browser-safe counterpart of [`Self::reset`]. `reset`'s observation readback is a
    /// SYNCHRONOUS GPU→host read that PANICS on wasm ("blocking futures unsupported"); this variant
    /// advances the resident state on-device and returns nothing, so a wasm caller reads the state
    /// later via [`Self::obs_packed_buffer`] (a device lease, no blocking read). Use
    /// [`Self::try_reset_device`] for a typed provider error; this method records a failure in the
    /// resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }

    /// Run `actions.len()` device-resident steps (one `[N]` action row each). Every row's shape and
    /// action domain is checked before the first launch, so a rollout rejected by validation leaves
    /// resident state unchanged. Terminations reset on-device mid-rollout (NextStep) with no host read
    /// between launches. The steps run in chunks of [`Self::rollout_chunk_steps`]: each chunk's
    /// summary buffers stay device-resident until one batched readback after its last launch, which
    /// releases them before the next chunk launches. Each launch consumes the state the previous
    /// one produced, so the trajectory does not depend on the chunk size.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Step`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]). Before the first launch, returns
    /// [`GymnasiumError::ValueError`] if a row does not hold exactly one action per lane and
    /// [`GymnasiumError::SpaceError`] if an action is outside `0..2`; these leave the environment
    /// unchanged. If a launch fails, returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] with [`MutationDisposition::ProviderUnknown`] (or
    /// [`MutationDisposition::Poisoned`] after a state commit), and the rows launched before it
    /// have already advanced the state. If a chunk's batched readback fails, returns that error
    /// with [`MutationDisposition::Poisoned`] after every row of that chunk and of the chunks
    /// before it has advanced the state; later rows are not launched. Provider failures gate the
    /// environment until it is reconstructed.
    ///
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn step_k(&mut self, actions: &[Vec<u32>]) -> GymnasiumResult<ResidentRollout> {
        self.core.ensure_ready(EnvironmentOperation::Step)?;
        resident::validate_host_discrete_action_rows(
            actions,
            self.core.num_envs,
            Self::N_ACTIONS,
            "CartPole",
        )?;
        let k = actions.len();
        let mut rollout = ResidentRollout {
            observations: Vec::with_capacity(k),
            rewards: Vec::with_capacity(k),
            terminated: Vec::with_capacity(k),
            truncated: Vec::with_capacity(k),
            first: Vec::with_capacity(k),
        };
        for chunk in actions.chunks(self.rollout_chunk_steps.get()) {
            // Each launch keeps its packed-state + reward + term + first buffers device-resident;
            // they stay alive (the state via the retained clone, the rest via the `DeviceStep`)
            // until this chunk's readback, so device memory scales with the chunk size. The
            // readback reads every retained observation/signal buffer of the chunk in ONE checked
            // provider read (one host synchronization per chunk), which stages all 4 buffers of
            // every chunk step at once, then drops them.
            let mut handles: Vec<(Handle, DeviceStep<R>)> = Vec::with_capacity(chunk.len());
            for row in chunk {
                let step = self.launch_step(row)?;
                // The launch committed this step's packed state into `self.core.state`; retain a
                // clone so it survives. The core writes a state buffer in place only while it
                // is the sole owner, so this clone makes later launches write another buffer.
                handles.push((self.core.state.clone(), step));
            }
            let result = resident::catch_provider_panic("CartPole rollout readback", || {
                self.read_rollout_chunk(handles, &mut rollout)
            });
            if let Err(source) = result {
                return Err(self
                    .core
                    .poisoned_failure(EnvironmentOperation::Step, source));
            }
        }
        Ok(rollout)
    }

    /// Read one chunk of retained rollout buffers in one batched provider read and append its
    /// rows to `rollout`, in launch order.
    fn read_rollout_chunk(
        &self,
        handles: Vec<(Handle, DeviceStep<R>)>,
        rollout: &mut ResidentRollout,
    ) -> GymnasiumResult<()> {
        // Per step, in this order: packed state, termination, reward, first.
        const READS_PER_STEP: usize = 4;

        let client = self.core.client();
        let n = self.core.num_envs;
        let d = Self::OBS_DIM;
        let observation_len = n.checked_mul(d).ok_or_else(|| {
            GymnasiumError::ValueError("resident CartPole observation length overflows".to_string())
        })?;
        let mut reads = Vec::with_capacity(handles.len() * READS_PER_STEP);
        for (out_state, step) in handles {
            reads.push(DeviceRead::new::<f32>(
                out_state,
                observation_len,
                "CartPole rollout observation",
            )?);
            reads.push(DeviceRead::new::<u32>(
                step.terminated,
                n,
                "CartPole rollout termination",
            )?);
            reads.push(DeviceRead::new::<f32>(
                step.reward,
                n,
                "CartPole rollout reward",
            )?);
            reads.push(DeviceRead::new::<u32>(
                step.first,
                n,
                "CartPole rollout first",
            )?);
        }
        let bytes = resident::read_device_bytes_batch::<R>(&client, reads, "CartPole rollout")?;
        for [state_bytes, termination_bytes, reward_bytes, first_bytes] in
            bytes.as_chunks::<READS_PER_STEP>().0
        {
            // State bytes are packed `[N, OBS_DIM]` lane-major: lane `i`'s dims at `[i*OBS_DIM + d]`.
            let state_values = f32::from_bytes(state_bytes);
            rollout.observations.push(
                (0..n)
                    .map(|i| {
                        [
                            state_values[i * d],
                            state_values[i * d + 1],
                            state_values[i * d + 2],
                            state_values[i * d + 3],
                        ]
                    })
                    .collect(),
            );
            rollout.rewards.push(f32::from_bytes(reward_bytes).to_vec());
            rollout.terminated.push(
                u32::from_bytes(termination_bytes)
                    .iter()
                    .map(|&t| t == 1)
                    .collect(),
            );
            // Bare CartPole has no time-limit signal. Synthesize its contractually false
            // truncation row instead of reading the immutable zero device buffer back.
            rollout.truncated.push(vec![false; n]);
            rollout.first.push(
                u32::from_bytes(first_bytes)
                    .iter()
                    .map(|&f| f == 1)
                    .collect(),
            );
        }
        Ok(())
    }
}

/// The resident CartPole as a generic [`ResidentPixelEnv`] (its pixel render bakes a lookahead
/// frame; contrast the honest single-frame [`super::super::flappy_cubecl::ResidentFlappy`]). Lets
/// oniro's generic conv-DQN collector drive CartPole and Flappy through one code path. Methods
/// forward to the inherent impls (fully-qualified to disambiguate from these same-named trait
/// methods).
impl<R: CubeClBackend> ResidentPixelEnv<R> for ResidentCartPole<R> {
    const N_ACTIONS: usize = 2;
    const RENDER_C: usize = 2;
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
        Self::reset_device(self);
    }

    fn try_reset_env(&mut self) -> GymnasiumResult<()> {
        Self::try_reset_device(self)
    }

    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        family::observation_lease(self)
    }

    /// One checked resident step driven by a DEVICE action lease (`[N]` `u32`). The action payload
    /// stays on-device, but validation is synchronous: a provider kernel overwrites reusable
    /// validity flags and those flags cross to the host before physics launches. Thus an invalid
    /// action returns `Err` without mutating resident state, while a valid call incurs that
    /// validation readback. The transition carries the pixel render as its observation, and
    /// [`ResidentCartPole::obs_packed_buffer`] gives the state-vector view of the same step.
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

/// The resident CartPole as a generic [`ResidentDiscreteEnv`]: the state-vector view of the same
/// simulation the pixel impl drives, for a state-space policy. Every method forwards to the
/// inherent impl, and the step doors to the pixel trait's, so both traits advance the same lanes
/// through one validation and kernel path.
impl<R: CubeClBackend> ResidentDiscreteEnv<R> for ResidentCartPole<R> {
    const OBS_DIM: usize = Self::OBS_DIM;
    const N_ACTIONS: usize = Self::N_ACTIONS;

    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, device)
    }

    fn num_envs(&self) -> usize {
        Self::num_envs(self)
    }

    fn device(&self) -> &R::Device {
        Self::device(self)
    }

    fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        Self::try_reset_device(self)
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        Self::obs_packed_buffer(self)
    }

    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>> {
        <Self as ResidentPixelEnv<R>>::step_device(self, action)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        <Self as ResidentPixelEnv<R>>::step_device_async(self, action).await
    }
}

impl<R: CubeClBackend> ResidentCartPole<R> {
    /// The state-vector observation behind [`Self::obs_packed_buffer`]: the packed `[N, OBS_DIM]`
    /// state copied element by element (one element per unit) into a fresh buffer, which can
    /// never alias the resident state a later step replaces.
    const STATE_OBSERVATION: OutputPass = OutputPass {
        label: "CartPole observation allocation and pack",
        row: &[Self::OBS_DIM],
        launch: OutputLaunch::Pack {
            kernel: pack_obs::launch,
            units_per_lane: Self::OBS_DIM,
        },
    };
}

/// Draw `render_pixels`. CubeCL CPU pays a per-unit cost, so it draws one image row per unit
/// (`N·C·H` units); a GPU keeps one pixel per unit for coalesced stores. Both shapes are bit
/// identical (see `render_pixels`). The constructor checked that the pixel count fits the u32
/// index limit, so the smaller row count does too.
fn launch_render<R: CubeClBackend>(
    client: &Client,
    num_envs: usize,
    state: BufferArg,
    params: BufferArg,
    out: BufferArg,
) {
    let rows = num_envs * ResidentCartPole::<R>::RENDER_C * ResidentCartPole::<R>::RENDER_H;
    let row_per_unit = client.properties().hardware.num_cpu_cores.is_some();
    let units = if row_per_unit {
        rows
    } else {
        rows * ResidentCartPole::<R>::RENDER_W
    };
    let (cubes, dim) = resident::launch_dims(client, units as u32, RESIDENT_CUBE_BLOCK);
    render_pixels::launch(client, cubes, dim, state, params, out, row_per_unit);
}

/// The resident CartPole's kernels and layout: a packed `[N, OBS_DIM]` state, one of two actions
/// per lane, a terminal `done`, and the `[N, 2, 16, 16]` render as the step observation. The step
/// kernel needs only the episode counter, so it declares one counter slot and spends its free
/// storage-buffer slot on the per-lane parameter buffer instead of a counter merge.
impl<R: CubeClBackend> ResidentFamily for ResidentCartPole<R> {
    type Runtime = R;
    type Params = CartPoleParams;
    const STATE_DIM: usize = Self::OBS_DIM;
    const COUNTER_SLOTS: usize = 1;
    const ACTION: ActionValidationSpec = ActionValidationSpec::Discrete {
        n_actions: Self::N_ACTIONS,
    };
    const OUTPUT_EXTENTS: &'static [(usize, &'static str)] = &[(
        Self::RENDER_C * Self::RENDER_H * Self::RENDER_W,
        "CartPole render",
    )];
    const STEP: StepKernel = cartpole_autoreset_step::launch;
    const BOUNDARY: Boundary = Boundary::Terminal;
    const OBSERVATION: OutputPass = OutputPass {
        label: "CartPole render allocation and launch",
        row: &[
            <Self as ResidentPixelEnv<R>>::RENDER_C,
            <Self as ResidentPixelEnv<R>>::RENDER_H,
            <Self as ResidentPixelEnv<R>>::RENDER_W,
        ],
        launch: OutputLaunch::WithParams(launch_render::<R>),
    };
    const RESET_LABEL: &'static str = "CartPole reset action upload and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "CartPole unchecked resident step launch";
    #[cfg(test)]
    const POST_COMMIT_LABEL: &'static str = "CartPole post-commit output boundary";

    fn from_core(core: ResidentCore<R>) -> Self {
        Self {
            core,
            rollout_chunk_steps: Self::DEFAULT_ROLLOUT_CHUNK_STEPS,
        }
    }

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }
}

impl<R: CubeClBackend> ResidentCartPole<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. The action payload, physics,
    /// termination, reward, and pixel observation remain on the selected device; this method
    /// performs no host validation or device-to-host readback. Provider output buffers are still
    /// allocated as fresh transition-owned handles so outstanding [`DeviceStep`] leases remain
    /// valid after the next step.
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
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    ///
    /// # Safety
    ///
    /// The caller must prove all of the following for `action` at the launch boundary:
    ///
    /// - its raw handle was allocated by the same `R::client(self.device())`; CubeCL
    ///   does not expose raw-handle origin or device identity for this method to verify;
    /// - its metadata and contiguous byte extent are exactly shape `[self.num_envs()]` in `u32`
    ///   elements (the public typed lease may be forged through its unsafe constructor, so this
    ///   includes the raw handle's actual extent and dtype);
    /// - every element lies in the discrete domain `[0, Self::N_ACTIONS)`;
    /// - the allocation does not alias resident state, validation scratch, or any other
    ///   environment-owned buffer, and remains alive and unmodified for the provider launch.
    ///
    /// Violating these preconditions can bind foreign memory or make the kernel read out of
    /// bounds. The method intentionally keeps this contract unsafe because CubeCL cannot prove raw
    /// handle provenance.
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
mod rollout_chunk_tests {
    use core::num::NonZeroUsize;

    use super::{ResidentCartPole, ResidentRollout};
    use crate::classic_control::resident;

    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = super::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = super::CpuRuntime;

    const LANES: usize = 5;
    const STEPS: usize = 300;

    /// Per-lane mixed pushes, so lanes terminate and autoreset at different steps, including
    /// across chunk boundaries.
    fn actions() -> Vec<Vec<u32>> {
        (0..STEPS)
            .map(|step| {
                (0..LANES)
                    .map(|lane| u32::from((step * 7 + lane * 3) % 5 < 3))
                    .collect()
            })
            .collect()
    }

    /// One seeded rollout at `chunk` steps per readback, and the provider reads it paid.
    fn rollout(chunk: NonZeroUsize) -> (ResidentRollout, usize) {
        let mut env = ResidentCartPole::<Rt>::new(LANES, 11);
        env.set_rollout_chunk_steps(chunk);
        env.try_reset().expect("resident reset");
        let before = resident::provider_read_count();
        let rollout = env.step_k(&actions()).expect("resident rollout");
        (rollout, resident::provider_read_count() - before)
    }

    /// Every rollout value, floats as their bit patterns.
    fn values(rollout: &ResidentRollout) -> (Vec<u32>, Vec<u32>, Vec<Vec<bool>>) {
        (
            rollout
                .observations
                .iter()
                .flatten()
                .flatten()
                .map(|value| value.to_bits())
                .collect(),
            rollout
                .rewards
                .iter()
                .flatten()
                .map(|value| value.to_bits())
                .collect(),
            [&rollout.terminated, &rollout.truncated, &rollout.first]
                .into_iter()
                .map(|rows| rows.iter().flatten().copied().collect())
                .collect(),
        )
    }

    #[test]
    fn chunked_rollouts_match_the_unbounded_rollout_with_one_sync_per_chunk() {
        let (reference, reference_reads) = rollout(NonZeroUsize::MAX);
        assert_eq!(
            reference_reads, 1,
            "an unbounded chunk reads the whole rollout once"
        );
        assert_eq!(reference.observations.len(), STEPS);
        assert!(
            reference.first.iter().skip(1).flatten().any(|&first| first),
            "the rollout must autoreset lanes mid-rollout"
        );
        for (chunk, expected_reads) in [(1, STEPS), (7, STEPS.div_ceil(7)), (256, 2)] {
            let (chunked, reads) = rollout(NonZeroUsize::new(chunk).expect("non-zero test chunk"));
            assert_eq!(
                reads, expected_reads,
                "chunk {chunk}: one provider read per chunk of {STEPS} steps"
            );
            assert_eq!(
                values(&chunked),
                values(&reference),
                "chunk {chunk}: the trajectory must not depend on the chunk size"
            );
        }
    }

    #[test]
    fn default_chunk_is_256_steps_and_an_empty_rollout_reads_nothing() {
        let mut env = ResidentCartPole::<Rt>::new(2, 3);
        assert_eq!(
            env.rollout_chunk_steps(),
            ResidentCartPole::<Rt>::DEFAULT_ROLLOUT_CHUNK_STEPS
        );
        assert_eq!(env.rollout_chunk_steps().get(), 256);
        env.try_reset().expect("resident reset");
        let before = resident::provider_read_count();
        let rollout = env.step_k(&[]).expect("empty resident rollout");
        assert!(rollout.observations.is_empty() && rollout.first.is_empty());
        assert_eq!(resident::provider_read_count() - before, 0);
    }
}
