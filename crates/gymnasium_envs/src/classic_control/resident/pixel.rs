use core::future;
use std::any;

use super::{DeviceStep, lease, read_lease_f32, runtime};
use crate::classic_control::pixels::{self, LeaseLayout};
use gymnasium_core::{
    CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult, RenderFrame, VectorAutoResetMode,
};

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
    #[must_use]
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
        LeaseLayout::try_new(
            num_envs,
            Self::RENDER_C,
            Self::RENDER_H,
            Self::RENDER_W,
        )?;
        runtime::validate_host_shape(&shape, DeviceDType::F32, "render")?;
        let buffer = self.render_packed_buffer()?;
        let values = read_lease_f32(&buffer, &shape, self.device(), "render")?;
        pixels::lease_frames(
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
        let lease = lease::upload_action_lease(
            actions,
            vec![actions.len()],
            DeviceDType::U32,
            self.device(),
        )?;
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
        future::ready(Err(GymnasiumError::UnsupportedEnvironmentCapability {
            environment_id: any::type_name::<Self>().to_string(),
            capability: "asynchronous resident stepping",
        }))
    }
}
}
