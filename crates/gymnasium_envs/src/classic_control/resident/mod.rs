//! Shared surface for the GPU-resident "wedge" environments (feature `cubecl-wgpu`): the
//! `ResidentPixelEnv` and `ResidentContinuousEnv` traits every on-device env implements, the
//! env-agnostic `DeviceStep` transition signals, and the private per-concern owners the resident
//! environments' kernels and constructors share.
//!
//! A resident env holds its whole state as device tensors and exposes an on-device observation
//! (a pixel render for `ResidentPixelEnv`, a packed state vector for `ResidentContinuousEnv`)
//! plus device-driven transitions (action lease in → reward/terminated/truncated/first leases
//! out). The checked `step_device` door keeps the action payload on-device but synchronously reads
//! reusable validation flags before mutation; the additive unsafe `step_device_unchecked` doors
//! provide the no-validation/deferred-validation path for callers that can prove raw-handle and
//! value invariants. Generic trainers are written once over a trait and monomorphized per env:
//! pixel envs over `ResidentPixelEnv`
//! (`crate::classic_control::cart_pole_cubecl::WgpuResidentCartPole`,
//! `crate::classic_control::flappy_cubecl::WgpuResidentFlappy`),
//! continuous-action envs over `ResidentContinuousEnv`
//! (`crate::classic_control::pendulum_cubecl::WgpuResidentPendulum`,
//! `crate::classic_control::mountain_car_continuous_cubecl::WgpuResidentMountainCarContinuous`,
//! `crate::classic_control::point_mass_cubecl::WgpuResidentPointMass`).
//!
//! The unchecked doors are inherent methods on these five concrete WGPU types on purpose: their
//! exact action domain, shape, and raw-handle provenance preconditions differ by environment.
//! The generic traits remain checked, so generic resident consumers cannot silently skip the
//! synchronous validation readback and no unsafe precondition is hidden behind trait dispatch.
//!
//! # Private seam map
//!
//! The resident area's cross-cutting concerns each have ONE private owner, deliberately NOT
//! published behind a runtime-service trait (only one provider — CubeCL/WGPU — exists; a public
//! trait would be an interface without a second adapter):
//!
//! - `runtime` — provider runtime acquisition (`runtime::runtime_client` is the one WGPU
//!   client-acquisition point), synchronous-panic containment, launch dimensioning, and
//!   launch-extent/allocation preflight validation.
//! - `lease` — typed device-lease minting (`runtime`-allocated handles → `CubeClWgpuBuffer`)
//!   and host/device action validation, so invalid actions fail before resident mutation.
//! - `simulation` — the shared simulation policy: the resident state/autoreset buffer lifecycle
//!   (`ResidentCore`), the per-step buffer protocol (`StepBuffers`), and the in-kernel `hash_draw`
//!   reset/respawn PRNG.
//! - `host` — host summaries: the one checked device→host readback door (`read_device_values`)
//!   behind rollout summaries and validation-flag reads.
//! - Rendering stays a per-environment private kernel plus handle producer (e.g. CartPole's
//!   `render_pixels`, Flappy's `render_flappy`) behind the public
//!   `ResidentPixelEnv::render_packed_buffer` lease door; there is no shared render owner
//!   because no two environments share a drawing policy.
//!
//! `runtime`'s grid/extent helpers are also used by `cart_pole_cubecl`'s `cubecl-cpu` physics
//! backend, so this module compiles under EITHER `cubecl-cpu` or `cubecl-wgpu` (see its two-armed
//! `pub mod resident` declaration in `mod.rs`) — but everything else here (the traits,
//! `DeviceStep`, `lease`, `simulation`, `host`) is `cubecl-wgpu`-only, matching the
//! pre-refactor reachability exactly (no dead-code surface added to a `cubecl-cpu`-only build).

#[cfg(all(test, feature = "cubecl-wgpu"))]
mod failure_disposition;
#[cfg(feature = "cubecl-wgpu")]
mod host;
#[cfg(feature = "cubecl-wgpu")]
mod lease;
mod runtime;
#[cfg(feature = "cubecl-wgpu")]
mod simulation;

#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub(super) use runtime::catch_provider_panic;
#[cfg(feature = "cubecl-wgpu")]
pub(super) use runtime::{fresh_u32_flag_buffer, runtime_client, validate_buffer_bytes};
pub(super) use runtime::{launch_dims, validate_launch_elements};

#[cfg(feature = "cubecl-wgpu")]
pub(super) use lease::{
    resident_lease, validate_device_continuous_action_buffer,
    validate_device_discrete_action_buffer, validate_host_discrete_action_row,
    validate_host_discrete_action_rows, ActionValidationSpec,
};

#[cfg(feature = "cubecl-wgpu")]
pub(super) use host::read_device_values;

#[cfg(all(test, feature = "cubecl-wgpu"))]
pub(crate) use simulation::ResidentFailureStage;
#[cfg(feature = "cubecl-wgpu")]
pub(super) use simulation::{hash_draw, ResidentCore};

#[cfg(feature = "cubecl-wgpu")]
use cubecl::server::Handle;
#[cfg(feature = "cubecl-wgpu")]
use cubecl::wgpu::WgpuDevice;
#[cfg(feature = "cubecl-wgpu")]
use gymnasium_core::{
    CubeClWgpuBuffer, DeviceDType, GymnasiumError, GymnasiumResult, VectorAutoResetMode, VectorInfo,
};

/// The per-transition device signals from a resident env's [`ResidentPixelEnv::step_device`]:
/// observation plus reward, terminated, truncated, and episode-start (`first`) signals. Buffers
/// remain on-device; host `infos` and `final_infos` use the ordinary empty [`VectorInfo`] contract
/// because the current resident environments emit no info values.
///
/// Consumers read every signal through the typed `*_buffer()` accessors, which attach the shape,
/// dtype and device selector the raw CubeCL handles do not carry. The handles themselves are
/// `pub(super)` producer state: the resident environments in this module tree assemble and read
/// them directly, nothing outside does.
#[cfg(feature = "cubecl-wgpu")]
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
    device: WgpuDevice,
}

#[cfg(feature = "cubecl-wgpu")]
impl DeviceStep {
    /// Assemble one transition's signal set from the buffers a [`simulation::ResidentCore`] step
    /// just committed. Private to the resident tree: only the shared simulation owner mints
    /// transitions.
    pub(in crate::classic_control) fn from_signals(
        reward: Handle,
        terminated: Handle,
        truncated: Handle,
        first: Handle,
        num_envs: usize,
        device: WgpuDevice,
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
    /// `wgpu_resident_signal_lease_shares_the_step_handle_until_the_step_drops` pins both
    /// halves. A consuming accessor would trade the repeatability contract for exclusivity
    /// and is deliberately not offered.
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

/// A GPU-resident environment whose observation is an on-device pixel render, drivable by a
/// device action lease. Implemented by each wedge env so a single generic trainer (see oniro's pixel DQN)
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
    /// `f32` device lease, drawn on-device (no host render). Bridge it into a conv policy's tensor.
    /// A fresh buffer independent of the resident state, so reading it never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    fn render_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer>;

    /// One checked resident step driven by a DEVICE action lease (`[N]` `u32`, straight from an
    /// on-device policy). The action remains device-resident, but validation is synchronous: a
    /// provider kernel overwrites reusable validity flags and those flags are read on the host
    /// before the environment kernel launches. Thus invalid values return `Err` without mutating
    /// resident state; valid calls include that validation readback. Transition signals remain
    /// device leases, and output readback is caller-controlled.
    ///
    /// The action's shape, dtype, recorded device selector and exact discrete values are validated
    /// before the environment kernel launch, so an action-validation `Err` leaves resident state
    /// unchanged. Value validation uses a provider-side kernel because CubeCL does not expose a
    /// fallible host read of an arbitrary device action without synchronizing it.
    fn step_device(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep>;
}

/// A GPU-resident CONTINUOUS-action environment whose observation is an on-device packed state
/// vector, drivable by a device action lease. The continuous sibling of [`ResidentPixelEnv`]: implemented by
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
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    fn reset(&mut self);

    /// The CURRENT resident state packed into one row-major `[N, OBS_DIM]` `f32` device obs lease,
    /// on-device (no host read). A fresh buffer independent of the resident state, so reading it
    /// never blocks a later step.
    ///
    /// The lease carries the shape, dtype and device selector a raw CubeCL handle does not, so a
    /// consumer can check it against its own device before binding it to a kernel.
    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer>;

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, ACT_DIM]`
    /// torque/force values, straight from an on-device policy). The action remains device-resident,
    /// but validation is synchronous: reusable validity flags are read on the host before the
    /// environment kernel launches. Thus invalid values return `Err` without mutating resident
    /// state; valid calls include that validation readback. Transition signals remain device
    /// leases, and output readback is caller-controlled.
    ///
    /// The action's shape, dtype, recorded device selector and exact per-dimension values are
    /// validated before the environment kernel launch, so an action-validation `Err` leaves
    /// resident state unchanged. Value validation uses a provider-side kernel because CubeCL does
    /// not expose a fallible host read of an arbitrary device action without synchronizing it.
    fn step_device(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep>;
}
