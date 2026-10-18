//! The fully device-resident [`ResidentCartPole`]: device-held state, the multi-step
//! [`ResidentCartPole::step_k`] wedge API, and the [`ResidentPixelEnv`] door.

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, EnvParams, EnvironmentOperation, GymnasiumError, GymnasiumResult,
};

use super::super::cart_pole_params::{CART_POLE_PARAM_COUNT, CartPoleParams};
#[cfg(test)]
use super::super::resident::ResidentFailureStage;
use super::super::resident::family::{self, ResidentAction, ResidentFamily};
use super::super::resident::{
    ActionValidationSpec, DeviceRead, DeviceStep, ResidentCore, ResidentDiscreteEnv,
    ResidentPixelEnv, ResidentSceneEnv, catch_provider_panic, check_resident_params, launch_dims,
    read_device_bytes_batch, read_device_values, validate_f32_buffer,
    validate_host_discrete_action_row, validate_host_discrete_action_rows,
};
use super::kernels::{CARTPOLE_CUBE_BLOCK, cartpole_autoreset_step, pack_obs, render_pixels};

/// Resident CartPole's per-lane scene, drawn from the packed state lease.
///
/// The lane's own parameters set the drawing ranges, so a lane retargeted to a longer pole or a
/// wider track is drawn with one, exactly as the host environment's `render()` is.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentCartPole<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let values = family::state_values(&self.core, Self::OBS_DIM, "CartPole scene state")?;
        #[allow(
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
/// after the launches complete. This is the shape oniro's driver calls for GPU-resident
/// collection.
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact (WGSL has no f64). Dynamic physics
/// and reset parameters come from each lane's parameter buffer.
///
/// SCALE NOTE: [`Self::step_k`] tiles its kernels across a `CubeCount` grid (block =
/// `CARTPOLE_CUBE_BLOCK`). Constructors check element/byte extents and the u32 index limit;
/// provider memory limits still apply. Kernels length-guard every lane, like
/// [`CartPolePhysics::step`](super::CartPolePhysics::step). Large N is exactly where a
/// device-resident collector can beat scalar collection (which steps N envs serially). `step_k`
/// retains each step's state and transition buffers until the end-of-rollout readback, so device
/// memory scales with K (fine for bounded rollouts; chunk very long ones). Each retained buffer is
/// read separately during that phase; this is not one packed provider synchronization.
#[derive(Debug)]
pub struct ResidentCartPole<R: CubeClBackend> {
    /// Shared resident plumbing: the packed `[N, OBS_DIM]` lane-major state (lane `i`'s dims at
    /// `state[i*OBS_DIM + d]`, d = 0:x, 1:x_dot, 2:theta, 3:theta_dot), the `done`/`episode`
    /// autoreset flags and the RNG seed. Packing the four per-dim arrays into one buffer halves the
    /// autoreset kernel's storage-buffer count toward the adapter's per-stage limit (see
    /// `ResidentCore::counters`; native Vulkan allowed the 16-buffer per-dim form).
    core: ResidentCore<R>,
}

/// [`ResidentCartPole`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentCartPole = ResidentCartPole<cubecl::wgpu::WgpuRuntime>;

/// [`ResidentCartPole`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentCartPole = ResidentCartPole<cubecl::cpu::CpuRuntime>;

/// One K-step device-resident rollout from [`ResidentCartPole::step_k`]: per-step,
/// per-lane sequences, read during the end-of-rollout phase.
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

    /// Build a resident CartPole for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::reset`] draws a fresh on-device init state per lane.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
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
        check_resident_params(&params)?;
        validate_f32_buffer(
            num_envs,
            Self::RENDER_C * Self::RENDER_H * Self::RENDER_W,
            "CartPole render",
        )?;
        Ok(Self {
            // Packed `[N, OBS_DIM]` lane-major state buffer (4·N f32), plus the shared
            // done/counters/params/seed. This kernel takes nine arrays and needs only the episode
            // counter, so it declares one counter slot and spends its free storage-buffer slot on
            // the per-lane parameter buffer instead of a counter merge.
            core: ResidentCore::try_new_on(
                num_envs,
                Self::OBS_DIM,
                1,
                &params.to_f32_values(),
                seed,
                device,
                ActionValidationSpec::Discrete {
                    n_actions: Self::N_ACTIONS,
                },
            )?,
        })
    }

    /// device selector used by this environment.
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
    /// CubeCL 0.10 exposes no sub-range device write through `ComputeClient`, so this uploads the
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
    pub fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; invalid caller actions leave this unchanged.
    /// This runtime query also observes failed readbacks drained after cancellation.
    pub fn disposition(&self) -> gymnasium_core::MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    /// The CURRENT resident observation as ONE row-major `[N, OBS_DIM]` device buffer (lane
    /// `i` at `out[i*OBS_DIM ..][..OBS_DIM]`), packed on-device from the four per-dim state
    /// handles via `pack_obs` — no host read. This is the obs `Handle` a policy net wraps
    /// (bridge it to a Burn `Tensor<Wgpu>`); it is a fresh buffer independent of the resident
    /// state, so holding/reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed [`Self::obs_packed_buffer`] lease, which
    /// attaches the shape/dtype/device this bare handle cannot carry.
    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("CartPole observation allocation and pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let elems = n * Self::OBS_DIM;
            let out = client.empty(elems * size_of::<f32>());
            // `self.core.state` is ALREADY the packed `[N, OBS_DIM]` lane-major layout, so this is a
            // straight element copy into a FRESH buffer. A fresh, independent handle is the safe
            // choice: it can never alias the resident state a later step reuses (and `pack_obs`
            // costs one trivial copy launch). Grid over the N·OBS_DIM elements; the kernel guards
            // `ABSOLUTE_POS < in_state.len()`.
            let (cubes, dim) = launch_dims(&client, elems as u32, CARTPOLE_CUBE_BLOCK);
            // SAFETY: the resident state holds N·`OBS_DIM` values and `out` was just allocated
            // above for the `elems` = N·`OBS_DIM` values the launch writes.
            unsafe {
                pack_obs::launch::<R>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), elems),
                    ArrayArg::from_raw_parts(out.clone(), elems),
                );
            }
            Ok(out)
        })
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
        // SAFETY: `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.device()` — the device recorded.
        unsafe {
            family::fresh_output_lease(&self.core, vec![self.core.num_envs, Self::OBS_DIM], || {
                self.obs_packed_handle()
            })
        }
    }

    /// The CURRENT resident state RENDERED as pixels — one `[N, C, H, W]` (C·H·W = 2·16·16)
    /// row-major device buffer, drawn on-device by `render_pixels` (no host render). This is
    /// the PIXEL obs `Handle` a conv policy wraps (bridge to a Burn `Tensor<Wgpu, 4>`); the
    /// pixel regime where the wedge compounds — GPU-parallel rendering AND a GPU-favorable
    /// Conv2d update. Independent fresh buffer, so reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed
    /// [`ResidentPixelEnv::render_packed_buffer`]
    /// lease, which attaches the shape/dtype/device this bare handle cannot carry.
    fn render_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("CartPole render allocation and launch", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let elems = n * Self::RENDER_C * Self::RENDER_H * Self::RENDER_W;
            let out = client.empty(elems * size_of::<f32>());
            // CubeCL CPU pays a per-unit cost, so it draws one image row per unit (`N·C·H`
            // units); a GPU keeps one pixel per unit for coalesced stores. Both shapes are bit
            // identical (see `render_pixels`). The constructor checked that `elems` fits the u32
            // index limit, so the smaller row count does too.
            let row_per_unit = client.properties().hardware.num_cpu_cores.is_some();
            let units = if row_per_unit {
                n * Self::RENDER_C * Self::RENDER_H
            } else {
                elems
            };
            let (cubes, dim) = launch_dims(&client, units as u32, CARTPOLE_CUBE_BLOCK);
            // SAFETY: the resident state holds N·`OBS_DIM` values, the params
            // N·`CART_POLE_PARAM_COUNT` values, and `out` was just allocated above for the `elems`
            // values the launch writes.
            unsafe {
                render_pixels::launch::<R>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(self.core.params.clone(), n * CART_POLE_PARAM_COUNT),
                    ArrayArg::from_raw_parts(out.clone(), elems),
                    row_per_unit,
                );
            }
            Ok(out)
        })
    }

    /// Launch one on-device step (physics + termination + reward + autoreset), advance the
    /// resident state + `done` in place, and return this step's transition signals. The fresh
    /// packed `[N, OBS_DIM]` state is committed into `self.core.state` (read it back there when the
    /// host needs the observation, e.g. [`Self::reset`] / [`Self::step_k`]).
    fn launch_step(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>> {
        validate_host_discrete_action_row(
            actions,
            self.core.num_envs,
            Self::N_ACTIONS,
            "CartPole",
        )?;
        let result = catch_provider_panic("CartPole host action upload and step launch", || {
            let client = self.core.client();
            let action_h = client.create_from_slice(u32::as_bytes(actions));
            self.launch_step_handle(action_h)
        });
        self.core
            .provider_result(EnvironmentOperation::Step, result)
    }

    /// [`Self::launch_step`] driven by an already-on-device action handle (`[N]` u32 bytes;
    /// the caller guarantees length N). The seam the fully-on-device wedge uses — the action
    /// handle comes straight from an on-device policy, never via the host. The shared plumbing
    /// (output-buffer alloc, grid dimensioning, state+done commit, `DeviceStep` assembly) lives in
    /// [`ResidentCore::step`]; only this kernel call stays here. The ONE packed `[N, OBS_DIM]`
    /// lane-major output buffer keeps the kernel at 7 arrays (8 storage bindings with CubeCL's
    /// metadata buffer, WebGPU's default limit; see `StepBuffers`),
    /// and it is tiled across a `CubeCount` grid within the constructor's checked extent/index
    /// limits. The kernel guards `ABSOLUTE_POS < in_action.len()`.
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep<R>> {
        let n = self.core.num_envs;
        let step = self
            .core
            // SAFETY: each extent is the element count its handle holds. `ResidentCore::step` sizes
            // the `StepBuffers` for this env's N lanes of `OBS_DIM` state values, `counter_len`
            // counters and `CART_POLE_PARAM_COUNT` parameters per lane, and both
            // `launch_step_handle` callers (the all-lanes reset and `step_device_unchecked`) pass
            // an exact `[N]` action.
            .step(CARTPOLE_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                cartpole_autoreset_step::launch::<R>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(action_h, n),
                    b.seed,
                    ArrayArg::from_raw_parts(b.counters.clone(), b.counter_len),
                    ArrayArg::from_raw_parts(b.params.clone(), n * CART_POLE_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * Self::OBS_DIM),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "CartPole post-commit output boundary")?;
        Ok(step)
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
        let s = catch_provider_panic("CartPole reset observation readback", || {
            let client = self.core.client();
            read_device_values::<_, f32>(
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
            .map(|i| [s[i * d], s[i * d + 1], s[i * d + 2], s[i * d + 3]])
            .collect())
    }

    /// Compatibility reset convenience. Use [`Self::try_reset`] for a typed provider error; an
    /// empty vector means reset or its observation readback failed.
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
    /// between launches; summary buffers remain device-resident until the final readback phase.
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
    /// have already advanced the state. If the final batched readback fails, returns that error
    /// with [`MutationDisposition::Poisoned`] after every row has advanced the state. Provider
    /// failures gate the environment until it is reconstructed.
    ///
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn step_k(&mut self, actions: &[Vec<u32>]) -> GymnasiumResult<ResidentRollout> {
        self.core.ensure_ready(EnvironmentOperation::Step)?;
        validate_host_discrete_action_rows(
            actions,
            self.core.num_envs,
            Self::N_ACTIONS,
            "CartPole",
        )?;
        let k = actions.len();
        // Each launch keeps its packed-state + reward + term + first buffers device-resident; they
        // stay alive (the state via the retained clone, the rest via the `DeviceStep`) until the
        // readback phase below, so device memory scales with K. The phase reads every retained
        // observation/signal buffer in ONE checked provider read (one host synchronization per
        // rollout), which stages all 4·K buffers at once.
        let mut handles: Vec<(Handle, DeviceStep<R>)> = Vec::with_capacity(k);
        for row in actions {
            let step = self.launch_step(row)?;
            // The launch committed this step's fresh packed state into `self.core.state`; retain a
            // clone so it survives (each launch allocates a NEW output, never mutating this one).
            handles.push((self.core.state.clone(), step));
        }
        let result = catch_provider_panic("CartPole rollout readback", || {
            // Per step, in this order: packed state, termination, reward, first.
            const READS_PER_STEP: usize = 4;

            let client = self.core.client();
            let n = self.core.num_envs;
            let d = Self::OBS_DIM;
            let observation_len = n.checked_mul(d).ok_or_else(|| {
                GymnasiumError::ValueError(
                    "resident CartPole observation length overflows".to_string(),
                )
            })?;
            let mut reads = Vec::with_capacity(k * READS_PER_STEP);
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
            let bytes = read_device_bytes_batch(&client, reads, "CartPole rollout")?;
            let mut observations = Vec::with_capacity(k);
            let mut rewards = Vec::with_capacity(k);
            let mut terminated = Vec::with_capacity(k);
            let mut truncated = Vec::with_capacity(k);
            let mut first = Vec::with_capacity(k);
            for [s, term, rew, fst] in bytes.as_chunks::<READS_PER_STEP>().0 {
                // `s` is packed `[N, OBS_DIM]` lane-major: lane `i`'s dims at `[i*OBS_DIM + d]`.
                let s = f32::from_bytes(s);
                observations.push(
                    (0..n)
                        .map(|i| [s[i * d], s[i * d + 1], s[i * d + 2], s[i * d + 3]])
                        .collect(),
                );
                rewards.push(f32::from_bytes(rew).to_vec());
                terminated.push(u32::from_bytes(term).iter().map(|&t| t == 1).collect());
                // Bare CartPole has no time-limit signal. Synthesize its contractually false
                // truncation row instead of reading the immutable zero device buffer back.
                truncated.push(vec![false; n]);
                first.push(u32::from_bytes(fst).iter().map(|&f| f == 1).collect());
            }
            Ok(ResidentRollout {
                observations,
                rewards,
                terminated,
                truncated,
                first,
            })
        });
        match result {
            Ok(rollout) => Ok(rollout),
            Err(source) => Err(self
                .core
                .poisoned_failure(EnvironmentOperation::Step, source)),
        }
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
        // SAFETY: `render_packed_handle` allocates its output from THIS env's
        // own `self.core.client()`, whose selector is `self.device()` — the device recorded.
        unsafe {
            family::fresh_output_lease(
                &self.core,
                vec![
                    self.core.num_envs,
                    <Self as ResidentPixelEnv<R>>::RENDER_C,
                    <Self as ResidentPixelEnv<R>>::RENDER_H,
                    <Self as ResidentPixelEnv<R>>::RENDER_W,
                ],
                || self.render_packed_handle(),
            )
        }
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

impl<R: CubeClBackend> ResidentFamily for ResidentCartPole<R> {
    type Runtime = R;
    type Params = CartPoleParams;
    const ACTION: ResidentAction = ResidentAction::Discrete;
    const OBSERVATION_ROW: &'static [usize] = &[
        <Self as ResidentPixelEnv<R>>::RENDER_C,
        <Self as ResidentPixelEnv<R>>::RENDER_H,
        <Self as ResidentPixelEnv<R>>::RENDER_W,
    ];
    const RESET_LABEL: &'static str = "CartPole reset action upload and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "CartPole unchecked resident step launch";

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }

    fn launch_step_handle(&mut self, action: Handle) -> GymnasiumResult<DeviceStep<R>> {
        Self::launch_step_handle(self, action)
    }

    fn observation_handle(&self) -> GymnasiumResult<Handle> {
        self.render_packed_handle()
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
