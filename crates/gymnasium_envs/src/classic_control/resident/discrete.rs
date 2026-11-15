use core::future;
use std::any;

use super::{CubeClBuffer, DeviceStep, GymnasiumError, GymnasiumResult, VectorAutoResetMode};

runtime_generic! {
/// A device-resident DISCRETE-action environment whose observation is an on-device packed state
/// vector, drivable by a device action lease: the state-observation sibling of
/// [`super::ResidentPixelEnv`] and the discrete sibling of [`super::ResidentContinuousEnv`], so one generic
/// state-space trainer (see oniro's resident REINFORCE/PPO) is monomorphized over any such env.
///
/// It exists because the state channel ([`Self::obs_packed_buffer`]) is not part of
/// [`super::ResidentPixelEnv`], whose observation is the render, and a pixel env need not have one. The
/// lane count, device and reset repeat the sibling traits' core on purpose rather than through a
/// shared supertrait: a supertrait would move those methods, and a call site on a concrete type
/// that imports only one of the traits would stop resolving them.
///
/// Construction takes an explicit device selector, like the siblings' required
/// constructor: choosing the process-wide device is the consumer's backend policy, not the
/// environment's. The reset is fallible so a generic caller sees a provider failure at the reset.
///
/// A type implementing this and [`super::ResidentPixelEnv`] (resident CartPole) shares one simulation:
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
    /// on-device policy), with the validation contract of [`ResidentPixelEnv::step_device`](super::ResidentPixelEnv::step_device): the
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
    /// [`ResidentPixelEnv::step_device_async`](super::ResidentPixelEnv::step_device_async).
    ///
    /// Implementors that do not override it default to a typed unsupported-capability error.
    /// There is no synchronous fallback and no `Send` guarantee on the future.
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
