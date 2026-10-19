//! Shared surface for the device-resident "wedge" environments (features `cubecl-wgpu` and
//! `cubecl-cpu`): the
//! `ResidentPixelEnv`, `ResidentContinuousEnv` and `ResidentDiscreteEnv` traits the on-device envs
//! implement, the env-agnostic `DeviceStep` transition signals, and the private per-concern owners
//! the resident environments' kernels and constructors share.
//!
//! A resident env holds its whole state as device tensors and exposes an on-device observation
//! (a pixel render for `ResidentPixelEnv`, a packed state vector for `ResidentContinuousEnv`)
//! plus device-driven transitions (action lease in → reward/terminated/truncated/first leases
//! out). The checked `step_device` door synchronously reads reusable validation flags;
//! `step_device_async` awaits those flags without blocking the browser event loop. Both keep
//! the action payload on-device and validate before mutation. The unsafe `step_device_unchecked` doors
//! provide the no-validation/deferred-validation path for callers that can prove raw-handle and
//! value invariants. Generic trainers are written once over a trait and monomorphized per env:
//! pixel envs over `ResidentPixelEnv`
//! (`crate::classic_control::cart_pole_cubecl::ResidentCartPole`,
//! `crate::classic_control::flappy_cubecl::ResidentFlappy`),
//! continuous-action envs over `ResidentContinuousEnv`
//! (`crate::classic_control::pendulum_cubecl::ResidentPendulum`,
//! `crate::classic_control::mountain_car_continuous_cubecl::ResidentMountainCarContinuous`,
//! `crate::classic_control::point_mass_cubecl::ResidentPointMass`),
//! discrete-action state-observation envs over `ResidentDiscreteEnv`
//! (`crate::classic_control::cart_pole_cubecl::ResidentCartPole`,
//! `crate::classic_control::mountain_car_cubecl::ResidentMountainCar`,
//! `crate::classic_control::acrobot_cubecl::ResidentAcrobot`).
//!
//! Every resident family is generic over its CubeCL runtime `R` (a sealed
//! [`gymnasium_core::CubeClBackend`]): the same kernels run on WGPU (`Wgpu*` aliases, feature
//! `cubecl-wgpu`) and on CubeCL CPU (`Cpu*` aliases, feature `cubecl-cpu`), which JIT-compiles
//! them through MLIR/LLVM for host threads. The traits and [`DeviceStep`] take the runtime as a
//! parameter that defaults to WGPU when `cubecl-wgpu` is enabled; a build without it names the
//! runtime, so code written there keeps compiling when another crate enables `cubecl-wgpu`.
//!
//! The unchecked doors are inherent methods on the seven resident families on purpose: their
//! exact action domain, shape, and raw-handle provenance preconditions differ by environment.
//! The generic traits remain checked, so generic resident consumers cannot silently skip the
//! validation readback and no unsafe precondition is hidden behind trait dispatch.
//!
//! # Private seam map
//!
//! The resident area's cross-cutting concerns each have ONE private owner, generic over the CubeCL
//! runtime rather than published behind a runtime-service trait:
//!
//! - `runtime` — provider runtime acquisition (`runtime::runtime_client` is the one
//!   client-acquisition point; `runtime::stream_client` pins it to the stream an environment was
//!   built on), synchronous-panic containment, launch dimensioning, launch-extent/allocation
//!   preflight validation, the per-runtime launch shape, and `runtime::kernel_array`, the one
//!   checked raw-handle-to-kernel-argument conversion every production launch binds through.
//! - `lease` — typed device-lease minting (`runtime`-allocated handles → `CubeClBuffer<R>`)
//!   and host/device action validation, so invalid actions fail before resident mutation.
//! - `simulation` — the shared simulation policy: the resident state/autoreset buffer lifecycle
//!   (`ResidentCore`), the per-step buffer protocol (`StepBuffers`), and the in-kernel `hash_draw`
//!   reset/respawn PRNG.
//! - `host` — host summaries: the one checked device→host readback door (`read_device_values`,
//!   and `read_device_bytes_batch` for many handles in one provider read) behind rollout
//!   summaries and validation-flag reads.
//! - `family` — the resident lifecycle the seven resident types share, generic over the private
//!   `family::ResidentFamily` kernel description each type implements next to its kernels (lane
//!   layout, action domain, constructor preflight extents, the step kernel, the end-flag
//!   boundary or classification launch, the observation/render pass, and the published labels).
//!   It owns construction, the parameter setters, the all-lanes reset launch, the step launch,
//!   the output leases, the checked/unchecked step doors and the per-lane scene decode; its
//!   launches bind every kernel argument through `runtime::kernel_array`, so the family path
//!   holds no `unsafe` launch block. The public methods remain on the concrete types as one-line
//!   delegates, so no public trait gains a supertrait.
//! - Rendering stays a per-environment private kernel (e.g. CartPole's `render_pixels`, Flappy's
//!   `render_flappy`) named by the family's observation pass behind the public
//!   `ResidentPixelEnv::render_packed_buffer` lease door; there is no shared drawing policy
//!   because no two environments share one.
//!
//! `runtime`'s grid/extent helpers also serve `cart_pole_cubecl`'s host-state physics backends.

/// The failure-disposition witnesses, compiled once per enabled CubeCL runtime.
#[cfg(all(test, feature = "cubecl-cpu"))]
#[path = "."]
mod failure_disposition_cpu {
    type Rt = cubecl::cpu::CpuRuntime;
    #[path = "failure_disposition.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one witness set per enabled CubeCL runtime"
    )]
    mod witnesses;
}
#[cfg(all(test, feature = "cubecl-wgpu"))]
#[path = "."]
mod failure_disposition_wgpu {
    type Rt = cubecl::wgpu::WgpuRuntime;
    #[path = "failure_disposition.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one witness set per enabled CubeCL runtime"
    )]
    mod witnesses;
}
pub(super) mod family;
mod host;
mod lease;
mod runtime;
mod simulation;

pub(super) use runtime::{
    catch_provider_panic, kernel_array, launch_dims, runtime_client, validate_f32_buffer,
    validate_launch_elements,
};

pub(super) use lease::{
    ActionValidationSpec, resident_lease, validate_device_continuous_action_buffer,
    validate_device_continuous_action_buffer_async, validate_device_discrete_action_buffer,
    validate_device_discrete_action_buffer_async, validate_host_discrete_action_row,
    validate_host_discrete_action_rows,
};

#[cfg(test)]
pub(super) use host::provider_read_count;
use host::read_lease_f32;
pub(super) use host::{DeviceRead, read_device_bytes_batch, read_device_values};

#[cfg(test)]
pub(crate) use simulation::ResidentFailureStage;
pub(super) use simulation::{ResidentCore, autoreset_flag_index, check_resident_params, hash_draw};

use cubecl::server::Handle;
use gymnasium_core::{
    CubeClBackend, CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult, RenderFrame, Scene,
    VectorAutoResetMode, VectorInfo,
};

/// Declares a public resident trait or struct generic over its CubeCL runtime `R`. With
/// `cubecl-wgpu` enabled, `R` defaults to WGPU (the only resident runtime before CubeCL CPU), so
/// the existing spellings `ResidentPixelEnv`, `DeviceStep` and so on keep their meaning. A build
/// without `cubecl-wgpu` has no default: code written there names its runtime and therefore keeps
/// compiling when another crate in the graph enables `cubecl-wgpu`.
macro_rules! runtime_generic {
    ($(#[$meta:meta])* pub trait $name:ident $body:tt) => {
        #[cfg(feature = "cubecl-wgpu")]
        $(#[$meta])*
        pub trait $name<R: CubeClBackend = cubecl::wgpu::WgpuRuntime> $body
        #[cfg(not(feature = "cubecl-wgpu"))]
        $(#[$meta])*
        pub trait $name<R: CubeClBackend> $body
    };
    ($(#[$meta:meta])* pub struct $name:ident $body:tt) => {
        #[cfg(feature = "cubecl-wgpu")]
        $(#[$meta])*
        pub struct $name<R: CubeClBackend = cubecl::wgpu::WgpuRuntime> $body
        #[cfg(not(feature = "cubecl-wgpu"))]
        $(#[$meta])*
        pub struct $name<R: CubeClBackend> $body
    };
}

runtime_generic! {
/// The per-transition device signals from a resident env's [`ResidentPixelEnv::step_device`]:
/// observation plus reward, terminated, truncated, and episode-start (`first`) signals. Buffers
/// remain on-device; host `infos` and `final_infos` use the ordinary empty [`VectorInfo`] contract
/// because the current resident environments emit no info values.
///
/// Consumers read every signal through the typed `*_buffer()` accessors, which attach the shape,
/// dtype and device selector the raw CubeCL handles do not carry. The handles themselves are
/// `pub(super)` producer state: the resident environments in this module tree assemble and read
/// them directly, nothing outside does.
///
/// The buffers, like every resident output lease, live on the CubeCL stream of the thread that
/// built the environment, and CubeCL does not keep a queued launch's inputs reserved. Work that
/// reads one from another thread must be submitted before the lease is dropped: a read or flush on
/// that thread does it, and so does a step whose action that thread allocated.
#[derive(Debug, Clone)]
pub struct DeviceStep {
    /// `[N]` reward (env-defined; e.g. 1.0 on a live step, 0.0 on a reset step).
    pub(in crate::classic_control) reward: Handle,
    /// `[N]` termination flags (u32 0/1).
    pub(in crate::classic_control) terminated: Handle,
    /// `[N]` time-limit truncation flags (u32 0/1).
    pub(in crate::classic_control) truncated: Handle,
    /// `[N]` episode-start flags (u32 0/1, set on a reset step).
    pub(in crate::classic_control) first: Handle,
    observation: Option<(Handle, Vec<usize>, DeviceDType)>,
    infos: VectorInfo,
    final_infos: VectorInfo,
    num_envs: usize,
    device: R::Device,
}
}

impl<R: CubeClBackend> DeviceStep<R> {
    /// Assemble one transition's signal set from the buffers a [`simulation::ResidentCore`] step
    /// just committed. Private to the resident tree: only the shared simulation owner mints
    /// transitions.
    pub(in crate::classic_control) fn from_signals(
        reward: Handle,
        terminated: Handle,
        truncated: Handle,
        first: Handle,
        num_envs: usize,
        device: R::Device,
    ) -> Self {
        Self {
            reward,
            terminated,
            truncated,
            first,
            observation: None,
            infos: VectorInfo::new(num_envs),
            final_infos: VectorInfo::new(num_envs),
            num_envs,
            device,
        }
    }

    /// Mint one typed lease over a retained signal handle.
    ///
    /// Deliberate `&self` CLONE semantics (the "action-signal extra refcount" retained from
    /// the raw-handle deletion): the transition keeps its copy so every accessor is
    /// repeatable, at the cost of one extra handle reference per minted lease while this
    /// `DeviceStep` is alive (the allocation reads as shared — `can_mut()` false — so the
    /// provider pool cannot recycle it and copy-on-write consumers copy). The extra
    /// reference is bounded by this transition's lifetime and values are unaffected;
    /// `resident_signal_lease_shares_the_step_handle_until_the_step_drops` pins both
    /// halves. A consuming accessor would trade the repeatability contract for exclusivity
    /// and is deliberately not offered.
    fn signal_buffer(
        &self,
        handle: &Handle,
        dtype: DeviceDType,
    ) -> GymnasiumResult<CubeClBuffer<R>> {
        // SAFETY: every DeviceStep signal is allocated by ResidentCore's runtime client, whose
        // device is retained in this DeviceStep.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
                handle.clone(),
                vec![self.num_envs],
                dtype,
                self.device.clone(),
            )
        }
    }

    /// Typed `[N]` `f32` reward lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `f32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn reward_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.reward, DeviceDType::F32)
    }

    /// Typed `[N]` `u32` termination lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn terminated_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.terminated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` TimeLimit-truncation lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn truncated_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.truncated, DeviceDType::U32)
    }

    /// Typed `[N]` `u32` episode-start lease.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the retained handle's byte extent does not match
    /// `[num_envs]` `u32` values. The resident step doors always allocate exactly that extent, so
    /// this does not occur for the transitions they return.
    pub fn first_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        self.signal_buffer(&self.first, DeviceDType::U32)
    }

    /// Typed observation produced by this transition.
    ///
    /// Pixel resident environments attach `[N, C, H, W]`; continuous resident environments attach
    /// `[N, OBS_DIM]`. Under the explicit NextStep autoreset contract this is also the final
    /// observation for lanes whose `terminated` or `truncated` signal is set. It remains valid
    /// after the environment advances because every producer attaches a fresh allocation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvLifecycleError`] if the transition carries no observation
    /// attachment, and [`GymnasiumError::ValueError`] if the attached handle's byte extent does not
    /// match its recorded shape and dtype. Every transition the bundled step doors return carries a
    /// correctly sized observation, so neither occurs for them.
    pub fn observation_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        let (handle, shape, dtype) = self.observation.as_ref().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError(
                "resident transition is missing its observation attachment".to_string(),
            )
        })?;
        // SAFETY: resident implementations attach only fresh handles allocated by the same
        // retained device client as this transition.
        unsafe {
            CubeClBuffer::<R>::try_from_handle(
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
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::observation_buffer`].
    pub fn final_observation_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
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

    /// Device selector used to allocate every signal in this transition.
    #[must_use]
    pub const fn device(&self) -> &R::Device {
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

runtime_generic! {
/// A device-resident environment whose observation is an on-device pixel render, drivable by a
/// device action lease. Implemented by each wedge env so a single generic trainer (see oniro's pixel DQN)
/// can be monomorphized over any of them. Associated consts describe the fixed render + action
/// shapes so the consumer can size its replay buffer and conv net without a host round-trip.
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
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment cannot be built for `num_envs` lanes on `device`. The
    /// bundled implementations return [`GymnasiumError::ValueError`] if `num_envs` is zero or the
    /// lane layout overflows `usize` or the `u32` kernel-index limit, and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// Device selector used by this environment.
    fn device(&self) -> &R::Device;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next render/step sees the fresh states.
    ///
    /// The draw is keyed on `(seed, lane, episode)` and a reset zeroes the episode counters, so
    /// every reset replays the construction's first-episode starts; later autoresets continue
    /// the stream from there. Construct the environment with another seed for different starts.
    ///
    /// Infallible by signature: a provider failure is not reported here. The bundled
    /// implementations record it in their resident health owner so later operations fail; use
    /// [`Self::try_reset_env`] to see it at the reset itself.
    fn reset_env(&mut self);

    /// Fallible [`Self::reset_env`]: the same on-device all-lanes reset, returning the provider
    /// result so a generic caller can stop at the failed reset instead of at its next operation.
    ///
    /// The bundled implementations override this to return their inherent
    /// `try_reset_device` result, including the terminal gate after an earlier unknown provider
    /// failure. The provided default exists so implementors written before this method keep
    /// compiling; it calls [`Self::reset_env`] and returns `Ok(())`, so it CANNOT observe a
    /// failure that `reset_env` swallows. An implementer that can fail should override it.
    ///
    /// # Errors
    ///
    /// The provided default never returns an error. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`] wrapping a
    /// [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or if replacing the autoreset flags or the reset launch fails; that
    /// failure is classified [`MutationDisposition::ProviderUnknown`] (or
    /// [`MutationDisposition::Poisoned`] once the launch has committed state) and gates the
    /// environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn try_reset_env(&mut self) -> GymnasiumResult<()> {
        self.reset_env();
        Ok(())
    }

    /// The CURRENT state RENDERED as pixels — one `[N, RENDER_C, RENDER_H, RENDER_W]` row-major
    /// `f32` device lease, drawn on-device (no host render). Bridge it into a conv policy's tensor.
    /// A fresh buffer independent of the resident state, so reading it never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if the render cannot be produced. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`] wrapping
    /// a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or with [`MutationDisposition::Unchanged`] wrapping a
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while rendering.
    ///
    /// [`EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>>;

    /// Read this environment's pixel lease back and convert it into one host
    /// [`RenderFrame::RgbArray`] per lane, in lane order.
    ///
    /// This is the terminal-facing counterpart of [`Self::render_packed_buffer`]: the lease is
    /// what a conv policy binds on-device, and these frames are what a viewer draws. The
    /// readback is deliberate and synchronous — a display is a host activity, so the frames it
    /// shows have to come back to the host once — and the channel-to-component mapping is the
    /// shared one in `classic_control::pixels`, so both resident pixel environments show the same
    /// meaning for the same channel.
    ///
    /// Rejects degenerate/overflowing layouts and unsupported channel counts before calling
    /// the producer. The returned lease must match the exact shape, f32 dtype and env device.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before calling the producer if the `[num_envs,
    /// RENDER_C, RENDER_H, RENDER_W]` layout is degenerate or overflows, or if `RENDER_C` has no
    /// defined channel-to-component mapping. Returns the errors of [`Self::render_packed_buffer`];
    /// [`GymnasiumError::ValueError`] if the returned lease's shape, dtype or device differs from
    /// the expected ones; and [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring
    /// the runtime or the readback fails or returns the wrong byte count.
    fn render_frames(&self) -> GymnasiumResult<Vec<RenderFrame>>
    where
        Self: Sized,
    {
        let num_envs = self.num_envs();
        let shape = [num_envs, Self::RENDER_C, Self::RENDER_H, Self::RENDER_W];
        crate::classic_control::pixels::LeaseLayout::try_new(
            num_envs,
            Self::RENDER_C,
            Self::RENDER_H,
            Self::RENDER_W,
        )?;
        runtime::validate_host_shape(&shape, DeviceDType::F32, "render")?;
        let buffer = self.render_packed_buffer()?;
        let values = read_lease_f32(&buffer, &shape, self.device(), "render")?;
        crate::classic_control::pixels::lease_frames(
            &values,
            num_envs,
            Self::RENDER_C,
            Self::RENDER_H,
            Self::RENDER_W,
        )
    }

    /// One checked step driven by a HOST action row (`[N]` discrete actions).
    ///
    /// The device-lease door is the one a trainer uses: its actions come from a policy that is
    /// already on the device, and a host round-trip there would be pure loss. A viewer, a script,
    /// or a smoke test has its actions on the host instead, and without this door each of them
    /// would have to reach for CubeCL directly to upload a handful of integers. The upload uses
    /// the runtime client of this environment's device, on the calling thread's stream, so the
    /// resulting lease is on the right device by construction; validation binds it, which submits
    /// that stream first, and is still the checked door's.
    /// Empty or overflowing lane layouts are rejected before upload.
    ///
    /// The step behind it is the blocking [`Self::step_device`], so this door is native-only; a
    /// browser caller uploads its row and awaits [`Self::step_device_async`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` differs from [`Self::num_envs`],
    /// and [`GymnasiumError::DependencyError`] if CubeCL panics while uploading the row; neither
    /// reaches the environment. Otherwise returns the errors of [`Self::step_device`].
    fn step_host_actions(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>>
    where
        Self: Sized,
    {
        let num_envs = self.num_envs();
        runtime::validate_host_shape(&[num_envs], DeviceDType::U32, "host action")?;
        if actions.len() != num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "a resident host action row must hold {num_envs} actions, got {}",
                actions.len()
            )));
        }
        let lease = upload_action_lease(actions, vec![actions.len()], DeviceDType::U32, self.device())?;
        self.step_device(lease)
    }

    /// One checked resident step driven by a DEVICE action lease (`[N]` `u32`, straight from an
    /// on-device policy). The action remains device-resident, but validation is synchronous: a
    /// provider kernel overwrites reusable validity flags and those flags are read on the host
    /// before the environment kernel launches. Thus invalid values return `Err` without mutating
    /// resident state; valid calls include that validation readback. Transition signals remain
    /// device leases, and output readback is caller-controlled.
    ///
    /// The action's shape, dtype, recorded device selector and exact discrete values are validated
    /// before the environment kernel launch, so an action-validation `Err` leaves resident state
    /// unchanged. Value validation uses a provider-side kernel; only its validity flags
    /// cross to the host. Browser callers must use [`Self::step_device_async`].
    ///
    /// # Errors
    ///
    /// Returns an error if the action is refused, leaving resident state unchanged. The bundled
    /// implementations return [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] in every case: with [`MutationDisposition::Unchanged`]
    /// wrapping a [`GymnasiumError::ValueError`] (wrong shape or device), a
    /// [`GymnasiumError::TypeError`] (wrong dtype) or a [`GymnasiumError::SpaceError`] (an action
    /// outside `0..N_ACTIONS`); wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier
    /// provider failure left the environment terminally gated; with
    /// [`MutationDisposition::ProviderUnknown`] if the validation launch, its flag readback or the
    /// step launch fails; or with [`MutationDisposition::Poisoned`] if a failure follows the state
    /// commit. Provider failures gate the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>>;

    /// One checked step with asynchronous action-value readback.
    ///
    /// The bundled implementations validate the same metadata and values as
    /// [`Self::step_device`] before advancing state. The owned action lease is retained
    /// throughout validation. Dropping the future before admission leaves simulation
    /// state and RNG unchanged; already-submitted validation readbacks retain their
    /// resources until completion. An observed provider validation/readback failure, even
    /// in a cancelled read's drain, gates later operations as `ProviderUnknown`; invalid
    /// caller actions and healthy cancellation remain recoverable. Once validation succeeds,
    /// stepping has no further
    /// await point and follows the synchronous provider health/error contract.
    ///
    /// Existing third-party implementors default to a typed unsupported-capability
    /// error. There is no synchronous fallback and no `Send` guarantee on the future.
    /// CubeCL 0.11 can still abort WASM on provider mapping/device-loss failures;
    /// this API does not claim to contain those upstream aborts.
    fn step_device_async(
        &mut self,
        _action: CubeClBuffer<R>,
    ) -> impl Future<Output = GymnasiumResult<DeviceStep<R>>> + '_ {
        core::future::ready(Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: std::any::type_name::<Self>().to_string(),
            capability: "asynchronous resident stepping",
        }))
    }
}
}

/// A resident environment that can draw one UI-agnostic [`Scene`] per lane on the host.
///
/// Kept separate from [`ResidentPixelEnv`] and [`ResidentContinuousEnv`] on purpose: those two
/// traits describe what a TRAINER binds on-device, and a scene is neither an observation nor an
/// action. A viewer wants scenes; a trainer never asks for one. Implementations read their own
/// lease, decode each lane's state, and pass that lane's OWN parameters to the shared visual
/// owner, so a retargeted lane is drawn as the world it simulates.
pub trait ResidentSceneEnv {
    /// One scene per lane, in lane order.
    ///
    /// # Errors
    ///
    /// Returns an error if the lanes' states cannot be read back. The bundled implementations
    /// return [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (with [`MutationDisposition::Unchanged`] if CubeCL panics while
    /// packing the observation), and [`GymnasiumError::DependencyError`] if the readback fails or
    /// CubeCL panics during it.
    ///
    /// [`EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>>;
}

runtime_generic! {
/// A device-resident CONTINUOUS-action environment whose observation is an on-device packed state
/// vector, drivable by a device action lease. The continuous sibling of [`ResidentPixelEnv`]: implemented by
/// each resident continuous-control env so a single generic actor-critic trainer (see oniro's
/// resident SAC/PPO/TD-MPC2) is monomorphized over any of them. Associated consts describe the
/// fixed observation width and the (symmetric) action bounds so the consumer can size its policy /
/// critic nets and scale a squashed action without a host round-trip.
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `ACT_DIM` is zero, if either per-dimension bound
    /// slice's length differs from `ACT_DIM`, or if a dimension's bounds are non-finite or `low >
    /// high`.
    fn action_bounds() -> GymnasiumResult<(&'static [f32], &'static [f32])>
    where
        Self: Sized,
    {
        let low = Self::ACTION_LOW_PER_DIM;
        let high = Self::ACTION_HIGH_PER_DIM;
        if Self::ACT_DIM == 0 || low.len() != Self::ACT_DIM || high.len() != Self::ACT_DIM {
            return Err(GymnasiumError::ValueError(format!(
                "resident action bounds must each contain at least one ACT_DIM={} value, got low={} and high={}",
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
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment cannot be built for `num_envs` lanes on `device`. The
    /// bundled implementations return [`GymnasiumError::ValueError`] if `num_envs` is zero or the
    /// lane layout overflows `usize` or the `u32` kernel-index limit, and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// Device selector used by this environment.
    fn device(&self) -> &R::Device;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    ///
    /// The draw is keyed on `(seed, lane, episode)` and a reset zeroes the episode counters, so
    /// every reset replays the construction's first-episode starts; later autoresets continue
    /// the stream from there. Construct the environment with another seed for different starts.
    ///
    /// Infallible by signature: a provider failure is not reported here. The bundled
    /// implementations record it in their resident health owner so later operations fail; use
    /// [`Self::try_reset`] to see it at the reset itself.
    fn reset(&mut self);

    /// Fallible [`Self::reset`]: the same on-device all-lanes reset, returning the provider
    /// result so a generic caller can stop at the failed reset instead of at its next operation.
    ///
    /// The bundled implementations override this to return their inherent
    /// `try_reset_device` result, including the terminal gate after an earlier unknown provider
    /// failure. The provided default exists so implementors written before this method keep
    /// compiling; it calls [`Self::reset`] and returns `Ok(())`, so it CANNOT observe a failure
    /// that `reset` swallows. An implementer that can fail should override it.
    ///
    /// # Errors
    ///
    /// The provided default never returns an error. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`] wrapping a
    /// [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or if replacing the autoreset flags or the reset launch fails; that
    /// failure is classified [`MutationDisposition::ProviderUnknown`] (or
    /// [`MutationDisposition::Poisoned`] once the launch has committed state) and gates the
    /// environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn try_reset(&mut self) -> GymnasiumResult<()> {
        self.reset();
        Ok(())
    }

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` `f32` device obs lease,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation cannot be produced. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`] wrapping
    /// a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or with [`MutationDisposition::Unchanged`] wrapping a
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while packing the observation.
    ///
    /// [`EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>>;

    /// Read the packed `[N, OBS_DIM]` observation lease back and split it per lane.
    ///
    /// The split is what a per-lane host view needs: a scene is drawn from ONE lane's
    /// observation, and every consumer that reconstructs the lane boundaries itself is one
    /// more place that can get `OBS_DIM` wrong.
    /// Rejects degenerate/overflowing layouts before calling the producer, and requires
    /// the returned lease to match the exact shape, f32 dtype and environment device.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] before calling the producer if the `[num_envs,
    /// OBS_DIM]` layout is degenerate or overflows. Returns the errors of
    /// [`Self::obs_packed_buffer`]; [`GymnasiumError::ValueError`] if the returned lease's shape,
    /// dtype or device differs from the expected ones; and [`GymnasiumError::DependencyError`] if
    /// CubeCL panics while acquiring the runtime or the readback fails or returns the wrong byte
    /// count.
    fn lane_observations(&self) -> GymnasiumResult<Vec<Vec<f32>>>
    where
        Self: Sized,
    {
        let shape = [self.num_envs(), Self::OBS_DIM];
        runtime::validate_host_shape(&shape, DeviceDType::F32, "observation")?;
        let buffer = self.obs_packed_buffer()?;
        let values = read_lease_f32(&buffer, &shape, self.device(), "observation")?;
        #[allow(
            unknown_lints,
            clippy::chunks_exact_to_as_chunks,
            reason = "a generic associated constant cannot size `as_chunks`"
        )]
        let lanes = values
            .chunks_exact(Self::OBS_DIM)
            .map(<[f32]>::to_vec)
            .collect();
        Ok(lanes)
    }

    /// One checked step driven by a HOST action row (`[N, ACT_DIM]`, row-major).
    ///
    /// The host-side counterpart of [`Self::step_device`], for the same reason its pixel sibling
    /// has one: a viewer or a script holds its actions on the host, and without this door it
    /// would have to reach for CubeCL to upload them.
    /// Empty or overflowing lane/action layouts are rejected before upload.
    ///
    /// The step behind it is the blocking [`Self::step_device`], so this door is native-only; a
    /// browser caller uploads its row and awaits [`Self::step_device_async`] instead.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` is not `num_envs() * ACT_DIM` or
    /// that layout is degenerate or overflows, and [`GymnasiumError::DependencyError`] if CubeCL
    /// panics while uploading the row; neither reaches the environment. Otherwise returns the
    /// errors of [`Self::step_device`].
    fn step_host_actions(&mut self, actions: &[f32]) -> GymnasiumResult<DeviceStep<R>>
    where
        Self: Sized,
    {
        let shape = [self.num_envs(), Self::ACT_DIM];
        let expected = runtime::validate_host_shape(&shape, DeviceDType::F32, "host action")?;
        if actions.len() != expected {
            return Err(GymnasiumError::ValueError(format!(
                "a resident host action row must hold {expected} values, got {}",
                actions.len()
            )));
        }
        let lease = upload_action_lease(actions, shape.to_vec(), DeviceDType::F32, self.device())?;
        self.step_device(lease)
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, ACT_DIM]`
    /// torque/force values, straight from an on-device policy). The action remains device-resident,
    /// but validation is synchronous: reusable validity flags are read on the host before the
    /// environment kernel launches. Thus invalid values return `Err` without mutating resident
    /// state; valid calls include that validation readback. Transition signals remain device
    /// leases, and output readback is caller-controlled.
    ///
    /// The action's shape, dtype, recorded device selector and exact per-dimension values are
    /// validated before the environment kernel launch, so an action-validation `Err` leaves
    /// resident state unchanged. Value validation uses a provider-side kernel; only its validity
    /// flags cross to the host. Browser callers must use [`Self::step_device_async`].
    ///
    /// A value outside the action bounds is refused like a non-finite one, whereas the host
    /// environments (and Gymnasium) clip it into the bounds: MountainCarContinuous and PointMass
    /// still charge their action penalty on the raw value, while Pendulum's cost uses the clipped
    /// torque. A caller whose policy output is unbounded must clip it on the device first.
    ///
    /// # Errors
    ///
    /// Returns an error if the action is refused, leaving resident state unchanged. The bundled
    /// implementations return [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] in every case: with [`MutationDisposition::Unchanged`]
    /// wrapping a [`GymnasiumError::ValueError`] (wrong shape or device), a
    /// [`GymnasiumError::TypeError`] (wrong dtype) or a [`GymnasiumError::SpaceError`] (a
    /// non-finite value or one outside its dimension's bounds); wrapping a
    /// [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated; with [`MutationDisposition::ProviderUnknown`] if the validation launch,
    /// its flag readback or the step launch fails; or with [`MutationDisposition::Poisoned`] if a
    /// failure follows the state commit. Provider failures gate the environment until it is
    /// reconstructed.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>>;

    /// One checked step with asynchronous action-value readback.
    ///
    /// The bundled implementations validate the same metadata and values as
    /// [`Self::step_device`] before advancing state. The owned action lease is retained
    /// throughout validation. Dropping the future before admission leaves simulation
    /// state and RNG unchanged; already-submitted validation readbacks retain their
    /// resources until completion. An observed provider validation/readback failure, even
    /// in a cancelled read's drain, gates later operations as `ProviderUnknown`; invalid
    /// caller actions and healthy cancellation remain recoverable. Once validation succeeds,
    /// stepping has no further
    /// await point and follows the synchronous provider health/error contract.
    ///
    /// Existing third-party implementors default to a typed unsupported-capability
    /// error. There is no synchronous fallback and no `Send` guarantee on the future.
    /// CubeCL 0.11 can still abort WASM on provider mapping/device-loss failures;
    /// this API does not claim to contain those upstream aborts.
    fn step_device_async(
        &mut self,
        _action: CubeClBuffer<R>,
    ) -> impl Future<Output = GymnasiumResult<DeviceStep<R>>> + '_ {
        core::future::ready(Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: std::any::type_name::<Self>().to_string(),
            capability: "asynchronous resident stepping",
        }))
    }
}
}

runtime_generic! {
/// A device-resident DISCRETE-action environment whose observation is an on-device packed state
/// vector, drivable by a device action lease: the state-observation sibling of
/// [`ResidentPixelEnv`] and the discrete sibling of [`ResidentContinuousEnv`], so one generic
/// state-space trainer (see oniro's resident REINFORCE/PPO) is monomorphized over any such env.
///
/// It exists because the state channel ([`Self::obs_packed_buffer`]) is not part of
/// [`ResidentPixelEnv`], whose observation is the render, and a pixel env need not have one. The
/// lane count, device and reset repeat the sibling traits' core on purpose rather than through a
/// shared supertrait: a supertrait would move those methods, and a call site on a concrete type
/// that imports only one of the traits would stop resolving them.
///
/// Construction takes an explicit device selector, like the siblings' required
/// constructor: choosing the process-wide device is the consumer's backend policy, not the
/// environment's. The reset is fallible so a generic caller sees a provider failure at the reset.
///
/// A type implementing this and [`ResidentPixelEnv`] (resident CartPole) shares one simulation:
/// both traits' steps advance the same lanes, and a call through either names the trait when
/// both are in scope.
pub trait ResidentDiscreteEnv {
    /// Resident environments reset completed lanes on the next [`Self::step_device`] call.
    ///
    /// After a transition reports `terminated` or `truncated`, the current observation remains
    /// that transition's final observation until the next step. That next step ignores the action
    /// for completed lanes, emits their reset observation, sets `first = 1`, and reports zero
    /// reward/end flags for those lanes.
    const AUTO_RESET_MODE: VectorAutoResetMode = VectorAutoResetMode::NextStep;

    /// Observation width (elements per lane in the packed `[N, OBS_DIM]` obs lease).
    const OBS_DIM: usize;
    /// Discrete action count (logits width of a policy over this env).
    const N_ACTIONS: usize;

    /// Build a resident env for `num_envs` lanes with RNG `seed`. All lanes start "done", so the
    /// first [`Self::try_reset_device`] draws a fresh on-device init state per lane.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    fn new(num_envs: usize, seed: u64) -> Self
    where
        Self: Sized,
    {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident environment configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Returns an error if the environment cannot be built for `num_envs` lanes on `device`. The
    /// bundled implementations return [`GymnasiumError::ValueError`] if `num_envs` is zero or the
    /// lane layout overflows `usize` or the `u32` kernel-index limit, and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self>
    where
        Self: Sized;

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize;

    /// Device selector used by this environment.
    fn device(&self) -> &R::Device;

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step)
    /// WITHOUT a host read, so it is browser-safe; the next `obs_packed_buffer`/`step_device`
    /// sees the fresh states. Returns the provider result, including the terminal gate after an
    /// earlier unknown provider failure.
    ///
    /// The draw is keyed on `(seed, lane, episode)` and a reset zeroes the episode counters, so
    /// every reset replays the construction's first-episode starts; later autoresets continue
    /// the stream from there. Construct the environment with another seed for different starts.
    ///
    /// # Errors
    ///
    /// The bundled implementations return [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Reset`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated, or if replacing the
    /// autoreset flags or the reset launch fails; that failure is classified
    /// [`MutationDisposition::ProviderUnknown`] (or [`MutationDisposition::Poisoned`] once the
    /// launch has committed state) and gates the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn try_reset_device(&mut self) -> GymnasiumResult<()>;

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` `f32` device obs lease,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    ///
    /// # Errors
    ///
    /// Returns an error if the observation cannot be produced. The bundled implementations return
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Render`] wrapping
    /// a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the environment
    /// terminally gated, or with [`MutationDisposition::Unchanged`] wrapping a
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while packing the observation.
    ///
    /// [`EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>>;

    /// One checked resident step driven by a DEVICE action lease (`[N]` `u32`, straight from an
    /// on-device policy), with the validation contract of [`ResidentPixelEnv::step_device`]: the
    /// action's metadata and exact discrete values are checked through a synchronous flag
    /// readback before the environment kernel launches, so an action-validation `Err` leaves
    /// resident state unchanged. Browser callers must use [`Self::step_device_async`].
    ///
    /// The transition's observation attachment is the implementation's own step observation
    /// (resident CartPole attaches its pixel render); the state observation after the step is
    /// [`Self::obs_packed_buffer`].
    ///
    /// # Errors
    ///
    /// Returns an error if the action is refused, leaving resident state unchanged. The bundled
    /// implementations return [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::Step`] in every case: with [`MutationDisposition::Unchanged`]
    /// wrapping a [`GymnasiumError::ValueError`] (wrong shape or device), a
    /// [`GymnasiumError::TypeError`] (wrong dtype) or a [`GymnasiumError::SpaceError`] (an action
    /// outside `0..N_ACTIONS`); wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier
    /// provider failure left the environment terminally gated; with
    /// [`MutationDisposition::ProviderUnknown`] if the validation launch, its flag readback or the
    /// step launch fails; or with [`MutationDisposition::Poisoned`] if a failure follows the state
    /// commit. Provider failures gate the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>>;

    /// One checked step with asynchronous action-value readback, with the contract of
    /// [`ResidentPixelEnv::step_device_async`].
    ///
    /// Implementors that do not override it default to a typed unsupported-capability error.
    /// There is no synchronous fallback and no `Send` guarantee on the future.
    fn step_device_async(
        &mut self,
        _action: CubeClBuffer<R>,
    ) -> impl Future<Output = GymnasiumResult<DeviceStep<R>>> + '_ {
        core::future::ready(Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: std::any::type_name::<Self>().to_string(),
            capability: "asynchronous resident stepping",
        }))
    }
}
}

/// Upload a host action row (`[N]` discrete `u32` or `[N, ACT_DIM]` continuous `f32`) as a
/// typed device lease of `shape` and `dtype` on `device`.
fn upload_action_lease<R: CubeClBackend, E: cubecl::prelude::CubeElement>(
    actions: &[E],
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &R::Device,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let handle = catch_provider_panic("resident host action upload", || {
        let client = runtime_client::<R>(device);
        Ok(client.create_from_slice(E::as_bytes(actions)))
    })?;
    // SAFETY: the handle was just allocated from the runtime client for `device`, which is the
    // selector recorded on the lease.
    unsafe { resident_lease(handle, shape, dtype, device) }
}
