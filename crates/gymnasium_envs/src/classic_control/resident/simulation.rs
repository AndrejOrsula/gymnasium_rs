//! PRIVATE simulation-policy owner for the resident area: the shared resident state/autoreset
//! buffer lifecycle ([`ResidentCore`]), the per-step buffer protocol ([`StepBuffers`]), and the
//! in-kernel [`hash_draw()`] PRNG every reset/respawn draw maps onto (`#[cube]` also emits a
//! same-named module, so the link is disambiguated to the function). Each resident env keeps only
//! its own `#[cube(launch)]` kernels and env-specific extras (action handles, `step_count`,
//! `pipe_serial`); the alloc/commit/transition-assembly policy lives here once.

use std::collections::HashSet;
use std::mem;

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use gymnasium_core::{
    CubeClBackend, EnvParams, EnvironmentOperation, GymnasiumError, GymnasiumResult,
    MutationDisposition,
};

use super::lease::{ActionValidationCache, ActionValidationSpec};
use super::{DeviceStep, runtime};

/// A nominal uniform draw in `[lo, lo+span)` from a hashed counter — the in-kernel murmur3 PRNG (u32-only;
/// WGSL has no u64), drawing a fresh on-device init/respawn value at each episode reset (or, for
/// [`crate::classic_control::flappy_cubecl::ResidentFlappy`], each pipe respawn). The ONE canonical
/// finalizer shared by every resident env's autoreset kernel, each mapping its own draw onto this
/// same hash: CartPole's
/// `[-0.05, 0.05)` init state, Pendulum's `θ ∈ [-π, π)` / `θ̇ ∈ [-1, 1)` init state,
/// MountainCarContinuous's `position ∈ [-0.6, -0.4)` init state, and Flappy's `[3, 13)` pipe-gap
/// centre. The hash retains 24 bits, so different counters can produce the same draw; f32
/// rounding can also reach the nominal upper endpoint. This function does not clamp that
/// rounding or promise distinct consecutive outputs.
#[cube]
pub(crate) fn hash_draw(counter: u32, lo: f32, span: f32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00ffffffu32;
    lo + (f32::cast_from(masked) / 16777216.0f32) * span
}

/// The device buffers one on-device autoreset step reads and writes, handed to an env's launch
/// closure by [`ResidentCore::step`]. The three `in` handles are clones of the resident state the
/// core holds; the three `out_*` handles are the per-step outputs the core provides and then
/// commits (`out_state`→state, `out_terminated`→done). `out_state` may be the state buffer the
/// previous step consumed (see [`ResidentCore::step`]); the other two are fresh. An env's
/// closure passes these to its own `#[cube(launch)]` kernel alongside the action handle, so ONLY
/// the kernel call stays per-env; the buffer alloc / grid dimensioning / state commit /
/// [`DeviceStep`] assembly are shared.
///
/// # Binding budget
///
/// A step kernel binds the action and these six arrays as 7 storage buffers, plus CubeCL's
/// read-only metadata buffer as 1 uniform buffer per shader stage, within WebGPU's default limits.
/// Three choices keep the storage-buffer count to seven. The
/// seed is a kernel scalar, which CubeCL carries in the metadata buffer. The autoreset flag a
/// step reads lives in [`Self::counters`] (see [`autoreset_flag_index()`]) rather than in its own
/// binding; the kernel writes it in place with the same value it writes to `out_terminated`.
/// And the step's `first` signal is the previous step's `done` buffer, which holds exactly the
/// flags the reset branch keys on, so the kernel writes no `first` output.
pub(crate) struct StepBuffers {
    /// `[N·state_dim]` packed lane-major current state (clone of [`ResidentCore::state`]).
    pub in_state: Handle,
    /// Element count of [`Self::in_state`] and [`Self::out_state`], `N · state_dim`.
    pub state_len: usize,
    /// RNG seed feeding the in-kernel reset draws (the folded construction seed).
    pub seed: u32,
    /// `[N · counter_slots]` per-lane `u32` counters, lane-major, followed by the `[N]` autoreset
    /// flags, all advanced in place by the kernel (clone of [`ResidentCore::counters`]). Slot 0
    /// is always the episode counter; an environment that needs a second per-lane counter takes
    /// slot 1 and declares `counter_slots = 2` at construction.
    pub counters: Handle,
    /// Element count of [`Self::counters`], `N · (counter_slots + 1)`.
    pub counter_len: usize,
    /// `[N · param_count]` per-lane `f32` parameters, lane-major (clone of
    /// [`ResidentCore::params`]). Read by kernels as `params[lane * param_count + k]`, with the
    /// `k` indices owned by the environment's params module.
    pub params: Handle,
    /// Element count of [`Self::params`], `N · param_count`.
    pub params_len: usize,
    /// `[N·state_dim]` packed state this step writes (becomes the next `state`). Never the same
    /// buffer as [`Self::in_state`], and never a buffer anything outside the core still holds.
    pub out_state: Handle,
    /// `[N]` this step's termination flags (becomes the next `done`).
    pub out_terminated: Handle,
    /// `[N]` this step's reward.
    pub out_reward: Handle,
}

/// Index of `lane`'s autoreset flag in a counter buffer of `num_envs` lanes with
/// `counter_slots` counters each: the flags follow every lane's counters, one per lane. A step
/// kernel resets a lane whose flag is 1 and then stores the lane's new termination flag there.
#[cube]
pub(crate) fn autoreset_flag_index(lane: usize, num_envs: usize, counter_slots: usize) -> usize {
    num_envs * counter_slots + lane
}

/// A fresh counter buffer for `num_envs` lanes: every counter 0 and every autoreset flag 1, so
/// the next step starts every lane's first episode.
fn fresh_counters(client: &Client, num_envs: usize, counter_slots: usize) -> Handle {
    let counter_prefix_len = num_envs * counter_slots;
    let counter_len = num_envs * (counter_slots + 1);
    let mut values = vec![0u32; counter_len];
    values[counter_prefix_len..].fill(1);
    client.create_from_slice(u32::as_bytes(&values))
}

/// Failure points used by the resident disposition tests. The hook is deliberately owned by the
/// shared core so every resident family exercises the same commit boundary. It is compiled only
/// into unit tests and is not a production control surface.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResidentFailureStage {
    /// A checked preflight failure: no provider call or resident mutation has begun.
    Preflight,
    /// Provider failure while reading action-validation flags, before simulation admission.
    ValidationProvider,
    /// Native panic at the action-validation read boundary.
    ValidationProviderPanic,
    /// A provider failure after the kernel launch boundary but before the state-handle commit.
    Provider,
    /// A provider panic after launch, contained by the synchronous provider boundary.
    ProviderPanic,
    /// A provider failure while replacing the resident parameter buffer, before the swap.
    ParameterProvider,
    /// A provider panic while replacing the resident parameter buffer, before the swap.
    ParameterProviderPanic,
    /// A recoverable provider failure while replacing the shared reset flags.
    ResetProvider,
    /// A provider panic while replacing the shared reset flags.
    ResetProviderPanic,
    /// A failure after the fresh state and termination handles have been committed.
    PostCommit,
    /// A panic while assembling the committed transition, contained before it reaches callers.
    PostCommitPanic,
    /// A panic in a family-specific post-step output boundary after the shared state commit.
    FamilyPostCommitPanic,
    /// A panic in a family-specific post-step classification boundary. The shared core leaves
    /// this hook pending for MountainCarContinuous to consume after its state commit.
    ClassificationPanic,
}

/// Single owner of resident provider health and recovery policy.
///
/// `Unchanged` means that validation/preflight errors have left resident state untouched.
/// `ProviderUnknown` means the CubeCL provider failed at a boundary where launch progress cannot be
/// proven from its infallible API. `Poisoned` means the shared state handles were committed and a
/// later synchronous operation failed. Both states are terminal: CubeCL does not expose enough
/// completion/abort information to prove that a full reset is safe, so callers must reconstruct
/// the resident environment. This is intentionally stricter than a host-state reset contract.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct ResidentHealth {
    disposition: MutationDisposition,
}

impl ResidentHealth {
    const fn new() -> Self {
        Self {
            disposition: MutationDisposition::Unchanged,
        }
    }

    const fn disposition(self) -> MutationDisposition {
        self.disposition
    }

    fn ensure_ready(self, operation: EnvironmentOperation) -> GymnasiumResult<()> {
        if matches!(self.disposition, MutationDisposition::Unchanged) {
            Ok(())
        } else {
            Err(GymnasiumError::environment_operation(
                operation,
                self.disposition,
                GymnasiumError::EnvLifecycleError(format!(
                    "resident {operation} is unavailable after {}; reconstruct the environment",
                    self.disposition
                )),
            ))
        }
    }

    fn fail(
        &mut self,
        operation: EnvironmentOperation,
        disposition: MutationDisposition,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.disposition = disposition;
        GymnasiumError::environment_operation(operation, disposition, source)
    }
}

#[cfg(test)]
fn injected_failure(stage: ResidentFailureStage) -> GymnasiumError {
    GymnasiumError::DependencyError(format!("resident failure injection reached {stage:?}"))
}

/// Check a parameter set a resident environment is about to install.
///
/// This is stricter than the host rule, and deliberately. A host environment derives its
/// published spaces from its own parameters, so a `Static` field may be chosen at construction.
/// A resident environment publishes its spaces as compile-time associated constants, so a
/// `Static` field that differed from the schema default would make the published space a lie
/// about the environment behind it. Every `Static` field must therefore stay at its default,
/// at construction and afterwards; the `Dynamic` fields are free.
pub(crate) fn check_resident_params<P: EnvParams>(params: &P) -> GymnasiumResult<()> {
    let schema = P::schema();
    let values = params.to_values();
    schema.check_values(&values)?;
    params.validate()?;
    for (field, value) in schema.fields().iter().zip(values.iter()) {
        if !field.mutability.is_dynamic() && *value != field.default {
            return Err(GymnasiumError::ValueError(format!(
                "resident parameter `{}` is static and must stay at its default {} (got {value}): \
                 this environment publishes its spaces as constants, which that field defines",
                field.name, field.default
            )));
        }
    }
    Ok(())
}

/// The host-side plumbing every device-resident wedge env shares: the packed `[N·state_dim]` device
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
#[derive(Debug)]
pub(crate) struct ResidentCore<R: CubeClBackend> {
    /// Number of parallel lanes.
    pub num_envs: usize,
    /// Per-lane packed-state width (`OBS_DIM` for the pixel envs, `2` for the continuous envs):
    /// the state buffer is `[N·state_dim]` lane-major.
    state_dim: usize,
    /// Packed `[N·state_dim]` lane-major resident state (reassigned to each step's output).
    pub state: Handle,
    /// The state buffer the previous step consumed, kept so the next step can write into it
    /// instead of allocating (see [`Self::step`]). It is reused only while this core is its sole
    /// owner; any other holder, such as a rollout's retained observation, makes the next step
    /// allocate a fresh output and leaves this buffer's contents untouched.
    spare_state: Option<Handle>,
    /// `[N]` autoreset flags: a set lane resets next step. Starts all-1s so the first step inits.
    /// The kernels read the same flags from the block [`Self::counters`] ends with; this buffer
    /// is the next transition's `first` signal and the step's published termination flags.
    pub done: Handle,
    /// Immutable `[N]` all-zero flags used for transition signals an environment cannot emit.
    zero_flags: Handle,
    /// `[N · counter_slots]` per-lane `u32` counters, lane-major, then the `[N]` autoreset flags
    /// (see [`autoreset_flag_index()`]). Slot 0 is the episode counter that drives the reset PRNG;
    /// slot 1, when present, is the environment's second counter (`step_count` for the
    /// continuous envs, `pipe_serial` for Flappy).
    ///
    /// The counters and flags share one buffer to keep every step pipeline within WebGPU's
    /// default 8 storage buffers per shader stage (see [`StepBuffers`]).
    pub counters: Handle,
    /// Number of `u32` counter slots each lane owns: 1 (episode only) or 2.
    counter_slots: usize,
    /// `[N · param_count]` per-lane `f32` parameters, lane-major, where `param_count` is the
    /// length of the row each environment's params module publishes.
    pub params: Handle,
    /// Host mirror of the parameter buffer, in the same lane-major layout.
    ///
    /// CubeCL 0.11's `Client` exposes no sub-range write, so retargeting one lane means
    /// uploading the whole buffer. Keeping the mirror means that upload needs no device read
    /// first, so a per-lane write costs one allocation and no synchronisation.
    host_params: Vec<f32>,
    /// RNG seed feeding the in-kernel murmur3 reset draws, passed to each step as a scalar.
    pub seed: u32,
    /// Per-environment validation scratch and immutable continuous bounds. The checked action
    /// door reuses these handles on every call; it never allocates or uploads validation data in
    /// the hot path.
    action_validation: ActionValidationCache,
    /// Device selector used for every allocation and launch owned by this environment.
    device: R::Device,
    /// The CubeCL stream this environment was built on, which queues all of its work (see
    /// [`runtime::stream_client`]).
    stream: StreamId,
    /// Shared resident provider-health owner. All five families route stateful operation gating
    /// and failure disposition through this field.
    health: ResidentHealth,
    #[cfg(test)]
    failure_stage: Option<ResidentFailureStage>,
    /// Test-only evidence for the parameter replacement boundary. The batch contract is one
    /// replacement allocation/upload regardless of how many lane rows it carries.
    #[cfg(test)]
    param_upload_calls: usize,
    #[cfg(test)]
    param_upload_bytes: usize,
    #[cfg(test)]
    param_mirror_clones: usize,
    /// Test-only evidence for the state ping-pong: fresh state allocations and spare reuses.
    #[cfg(test)]
    state_allocations: usize,
    #[cfg(test)]
    state_reuses: usize,
}

impl<R: CubeClBackend> ResidentCore<R> {
    /// Build the shared resident state for `num_envs` lanes with per-lane width `state_dim` and RNG
    /// `seed`. State starts all-zeros; `done` starts all-1s (so the first launch autoresets every
    /// lane, drawing a fresh on-device init state) and `episode` all-0s. The continuous envs create
    /// their own `step_count` (all-0s) alongside this.
    pub(crate) fn try_new_on(
        num_envs: usize,
        state_dim: usize,
        counter_slots: usize,
        lane_params: &[f32],
        seed: u64,
        device: R::Device,
        action_validation: ActionValidationSpec,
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
        if counter_slots == 0 || counter_slots > 2 {
            return Err(GymnasiumError::ValueError(format!(
                "resident counter_slots must be 1 or 2, got {counter_slots}"
            )));
        }
        if lane_params.is_empty() {
            return Err(GymnasiumError::ValueError(
                "resident lane parameters must not be empty".to_string(),
            ));
        }
        let param_count = lane_params.len();
        let param_elements =
            runtime::validate_launch_elements(num_envs, param_count, "parameters")?;
        runtime::validate_buffer_bytes(param_elements, size_of::<f32>(), "resident parameters")?;
        let counter_elements =
            runtime::validate_launch_elements(num_envs, counter_slots + 1, "counters")?;
        runtime::validate_buffer_bytes(
            counter_elements,
            size_of::<u32>(),
            "resident lane counters",
        )?;
        // All action-shape, bound, and launch arithmetic checks happen before the provider client
        // is acquired. The cache constructor repeats the pure checks defensively while creating
        // its handles inside the panic-containing provider boundary.
        let action_elements = action_validation.validate(num_envs)?;
        let action_validation_bytes = runtime::validate_buffer_bytes(
            action_elements,
            size_of::<u32>(),
            "action validation scratch",
        )?;
        let state_elements = runtime::validate_launch_elements(num_envs, state_dim, "state")?;
        let state_bytes = state_elements
            .checked_mul(size_of::<f32>())
            .ok_or_else(|| {
                GymnasiumError::ValueError(format!(
                    "resident state shape [{num_envs}, {state_dim}] overflows byte count"
                ))
            })?;
        runtime::validate_buffer_bytes(num_envs, size_of::<u32>(), "resident lane flags")?;
        runtime::catch_provider_panic(
            "resident runtime acquisition and initial allocation",
            || {
                let stream = StreamId::current();
                let client = runtime::stream_client::<R>(&device, stream);
                let zeros_state = vec![0u8; state_bytes];
                // One lane's parameters, tiled across every lane. A per-lane write is a later
                // step's door; construction gives every lane the same level.
                let mut tiled_params = Vec::with_capacity(param_elements);
                for _ in 0..num_envs {
                    tiled_params.extend_from_slice(lane_params);
                }
                let action_validation = ActionValidationCache::try_new(
                    &client,
                    stream,
                    num_envs,
                    action_validation,
                    action_validation_bytes,
                )?;
                Ok(Self {
                    num_envs,
                    state_dim,
                    state: client.create_from_slice(&zeros_state),
                    spare_state: None,
                    done: runtime::fresh_u32_flag_buffer(&client, num_envs, 1),
                    zero_flags: runtime::fresh_u32_flag_buffer(&client, num_envs, 0),
                    counters: fresh_counters(&client, num_envs, counter_slots),
                    counter_slots,
                    params: client.create_from_slice(f32::as_bytes(&tiled_params)),
                    host_params: tiled_params,
                    seed: runtime::fold_seed(seed),
                    action_validation,
                    device,
                    stream,
                    health: ResidentHealth::new(),
                    #[cfg(test)]
                    failure_stage: None,
                    #[cfg(test)]
                    param_upload_calls: 0,
                    #[cfg(test)]
                    param_upload_bytes: 0,
                    #[cfg(test)]
                    param_mirror_clones: 0,
                    #[cfg(test)]
                    state_allocations: 0,
                    #[cfg(test)]
                    state_reuses: 0,
                })
            },
        )
    }

    /// Runtime client for this environment's selected device, queuing on this environment's own
    /// stream from any thread (see [`runtime::stream_client`]).
    pub(crate) fn client(&self) -> Client {
        runtime::stream_client::<R>(&self.device, self.stream)
    }

    /// Device selector used by this environment.
    pub(crate) const fn device(&self) -> &R::Device {
        &self.device
    }

    /// Reusable action-validation storage owned by this resident environment.
    pub(crate) fn action_validation(&self) -> &ActionValidationCache {
        &self.action_validation
    }

    /// Last known resident mutation disposition. Caller validation/preflight rejections remain
    /// [`MutationDisposition::Unchanged`]; provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`.
    pub(crate) fn disposition(&self) -> MutationDisposition {
        match self.health.disposition() {
            MutationDisposition::Unchanged if self.action_validation.provider_failed() => {
                MutationDisposition::ProviderUnknown
            }
            disposition => disposition,
        }
    }

    /// Gate a stateful resident operation after a provider failure. A full reset is deliberately
    /// not accepted after `ProviderUnknown`/`Poisoned`: CubeCL 0.11 exposes neither cancellation
    /// nor completion proof for a failed launch, so reconstruction is the only sound recovery.
    pub(crate) fn ensure_ready(&self, operation: EnvironmentOperation) -> GymnasiumResult<()> {
        ResidentHealth {
            disposition: self.disposition(),
        }
        .ensure_ready(operation)
    }

    /// Wrap a provider failure whose launch/commit state is not knowable.
    pub(crate) fn provider_failure(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.failure_with_disposition(operation, MutationDisposition::ProviderUnknown, source)
    }

    /// Wrap a failure after resident state has been committed. This is terminally poisoned.
    pub(crate) fn poisoned_failure(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.failure_with_disposition(operation, MutationDisposition::Poisoned, source)
    }

    /// Convert an outer synchronous provider boundary into `ProviderUnknown`, while preserving a
    /// typed failure already classified by this core. This avoids replacing a post-commit poison
    /// (or a preflight unchanged error) when an outer family wrapper adds its own catch boundary.
    pub(crate) fn provider_result<T>(
        &mut self,
        operation: EnvironmentOperation,
        result: GymnasiumResult<T>,
    ) -> GymnasiumResult<T> {
        result.map_err(|source| self.provider_failure(operation, source))
    }

    fn failure_with_disposition(
        &mut self,
        operation: EnvironmentOperation,
        disposition: MutationDisposition,
        source: GymnasiumError,
    ) -> GymnasiumError {
        // Inner resident boundaries already carry the exact operation/disposition. Preserve that
        // typed classification when an outer catch merely adds a provider boundary around it.
        if let GymnasiumError::EnvironmentOperationError {
            operation: source_operation,
            ..
        } = &source
            && *source_operation == operation
        {
            return source;
        }
        self.health.fail(operation, disposition, source)
    }

    /// Classify action admission at its provider boundary, not from an error's wording.
    /// Invalid metadata or values remain recoverable. A failed validation launch/read (including
    /// a detached cancelled read) makes the provider terminal even before simulation commits.
    pub(crate) fn validation_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        if self.action_validation.provider_failed() {
            self.provider_failure(EnvironmentOperation::Step, source)
        } else {
            Self::unchanged_failure(EnvironmentOperation::Step, source)
        }
    }

    /// Wrap a recoverable operation failure that did not touch resident state.
    pub(crate) fn unchanged_failure(
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        GymnasiumError::environment_operation(operation, MutationDisposition::Unchanged, source)
    }

    /// Re-label a failure from the shared step helper as a reset failure while preserving the
    /// health disposition already recorded by the owner.
    pub(crate) fn reset_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
        if let GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            ..
        } = &source
        {
            return source;
        }
        if matches!(self.disposition(), MutationDisposition::Unchanged) {
            self.provider_failure(EnvironmentOperation::Reset, source)
        } else {
            GymnasiumError::environment_operation(
                EnvironmentOperation::Reset,
                self.disposition(),
                source,
            )
        }
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        match stage {
            ResidentFailureStage::ValidationProvider => {
                self.action_validation.inject_read_failure(false);
            }
            ResidentFailureStage::ValidationProviderPanic => {
                self.action_validation.inject_read_failure(true);
            }
            _ => self.failure_stage = Some(stage),
        }
    }

    #[cfg(test)]
    fn take_failure(&mut self) -> Option<ResidentFailureStage> {
        // Family post-step hooks belong to each environment's family-specific output boundary,
        // after the shared core commits state. Leave those hooks pending for the family to consume.
        if matches!(
            self.failure_stage,
            Some(
                ResidentFailureStage::FamilyPostCommitPanic
                    | ResidentFailureStage::ClassificationPanic
            )
        ) {
            None
        } else {
            self.failure_stage.take()
        }
    }

    #[cfg(test)]
    pub(crate) fn take_failure_if(&mut self, stage: ResidentFailureStage) -> bool {
        if self.failure_stage == Some(stage) {
            self.failure_stage.take();
            true
        } else {
            false
        }
    }

    /// Run a family-specific post-step boundary after the shared state commit. Production calls
    /// are a no-op; the test hook deliberately panics inside the same synchronous provider catcher
    /// used by each family, proving that a post-commit unwind becomes `Poisoned`.
    #[cfg(test)]
    pub(crate) fn finish_family_step(
        &mut self,
        step: DeviceStep<R>,
        operation: &'static str,
    ) -> GymnasiumResult<DeviceStep<R>> {
        #[cfg(test)]
        if self.take_failure_if(ResidentFailureStage::FamilyPostCommitPanic) {
            let caught: GymnasiumResult<()> = runtime::catch_provider_panic(operation, || {
                panic!("resident family post-commit failure injection");
            });
            return match caught {
                Ok(()) => Ok(step),
                Err(source) => Err(self.poisoned_failure(EnvironmentOperation::Step, source)),
            };
        }
        let _ = operation;
        Ok(step)
    }

    /// Reset the shared autoreset flags for an all-lanes reset: `done` and the counter buffer's
    /// flag block all-1s (so the next launch autoresets every lane) and every counter slot all-0s. Flag-buffer replacement is a synchronous
    /// provider boundary: a provider error or recoverable panic is classified as
    /// `ProviderUnknown` and gates the environment because CubeCL exposes no rollback proof.
    /// The caller then launches one zero-action step (its own kernel) to draw on-device init
    /// states. Zeroing the episode counter (slot 0) makes that draw repeat the construction's
    /// first-episode starts for the same seed. Re-zeroing the merged counter buffer covers the continuous envs' `step_count` and
    /// Flappy's `pipe_serial` as well, because those share this buffer's second slot.
    pub(crate) fn reset_flags(&mut self) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::Reset)?;
        #[cfg(test)]
        let failure = self.take_failure();
        let result = runtime::catch_provider_panic("resident reset flag allocation", || {
            let client = self.client();
            let done = runtime::fresh_u32_flag_buffer(&client, self.num_envs, 1);
            let counters = fresh_counters(&client, self.num_envs, self.counter_slots);
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ResetProvider)) {
                return Err(injected_failure(ResidentFailureStage::ResetProvider));
            }
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ResetProviderPanic)) {
                panic!("resident reset provider failure injection");
            }
            Ok((done, counters))
        });
        match result {
            Ok((done, counters)) => {
                self.done = done;
                self.counters = counters;
                Ok(())
            }
            Err(source) => Err(self.provider_failure(EnvironmentOperation::Reset, source)),
        }
    }

    /// Give every lane the same parameter row.
    ///
    /// The write lands before the next launch, so a lane whose in-kernel reset happens on that
    /// launch draws from the new bounds with no host synchronisation. That is the whole point of
    /// keeping the parameters on the device.
    pub(crate) fn set_all_params(&mut self, lane_params: &[f32]) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::SetParams)?;
        self.check_row(lane_params)?;
        let mut tiled = Vec::with_capacity(self.host_params.len());
        for _ in 0..self.num_envs {
            tiled.extend_from_slice(lane_params);
        }
        self.upload_params(tiled)
    }

    /// Give one lane its own parameter row, leaving every other lane untouched.
    pub(crate) fn set_lane_params(
        &mut self,
        lane: usize,
        lane_params: &[f32],
    ) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::SetParams)?;
        self.check_row(lane_params)?;
        if lane >= self.num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "lane {lane} is out of range for {} lanes",
                self.num_envs
            )));
        }
        let width = lane_params.len();
        #[cfg(test)]
        {
            self.param_mirror_clones += 1;
        }
        let mut next = self.host_params.clone();
        next[lane * width..(lane + 1) * width].copy_from_slice(lane_params);
        self.upload_params(next)
    }

    /// Give several lanes their own parameter rows with one replacement upload.
    ///
    /// Every row is checked for width, finite values, and an in-range, unique lane index before
    /// the host mirror is cloned or the provider is touched. On success the replacement handle is
    /// swapped in only after its upload completes, so handles retained by an earlier step/render
    /// remain valid and keep their old contents. An empty update is a gated no-op and performs no
    /// provider work.
    pub(crate) fn set_lanes_params(
        &mut self,
        updates: &[(usize, Vec<f32>)],
    ) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::SetParams)?;
        if updates.is_empty() {
            return Ok(());
        }
        let width = self.param_width();
        let mut seen = HashSet::with_capacity(updates.len());

        for (position, (lane, lane_params)) in updates.iter().enumerate() {
            if *lane >= self.num_envs {
                return Err(GymnasiumError::ValueError(format!(
                    "lane {lane} at batch position {position} is out of range for {} lanes",
                    self.num_envs
                )));
            }
            if !seen.insert(*lane) {
                return Err(GymnasiumError::ValueError(format!(
                    "resident parameter batch contains duplicate lane index {lane}"
                )));
            }
            if lane_params.len() != width {
                return Err(GymnasiumError::ValueError(format!(
                    "a resident parameter row at batch position {position} must hold {width} values, got {}",
                    lane_params.len()
                )));
            }
            if let Some(value) = lane_params.iter().find(|value| !value.is_finite()) {
                return Err(GymnasiumError::ValueError(format!(
                    "a resident parameter row at batch position {position} must be finite, got {value}"
                )));
            }
        }

        #[cfg(test)]
        {
            self.param_mirror_clones += 1;
        }
        let mut next = self.host_params.clone();
        for (lane, lane_params) in updates {
            next[*lane * width..(*lane + 1) * width].copy_from_slice(lane_params);
        }
        self.upload_params(next)
    }

    /// One lane's parameter row, in schema order, as the `f64` the host params owner speaks.
    ///
    /// The device holds `f32` because that is what the kernels read; the host side of a render
    /// needs the same numbers back in the parameter type's own precision so a scene draws the
    /// world the lane simulates rather than the schema default.
    pub(crate) fn lane_params_f64(&self, lane: usize) -> GymnasiumResult<Vec<f64>> {
        if lane >= self.num_envs {
            return Err(GymnasiumError::ValueError(format!(
                "lane {lane} is out of range for {} lanes",
                self.num_envs
            )));
        }
        let width = self.param_width();
        Ok(self.host_params[lane * width..(lane + 1) * width]
            .iter()
            .map(|value| f64::from(*value))
            .collect())
    }

    fn param_width(&self) -> usize {
        self.host_params.len() / self.num_envs
    }

    /// Element count of [`Self::state`], `N · state_dim`.
    pub(crate) const fn state_len(&self) -> usize {
        self.num_envs * self.state_dim
    }

    /// Element count of [`Self::params`], `N · param_count`: the host mirror always holds exactly
    /// the device buffer's values.
    pub(crate) fn params_len(&self) -> usize {
        self.host_params.len()
    }

    /// Element count of the per-lane counter block [`Self::counters`] starts with,
    /// `N · counter_slots`, excluding the autoreset flags that follow it.
    pub(crate) const fn lane_counters_len(&self) -> usize {
        self.num_envs * self.counter_slots
    }

    fn check_row(&self, lane_params: &[f32]) -> GymnasiumResult<()> {
        let width = self.param_width();
        if lane_params.len() != width {
            return Err(GymnasiumError::ValueError(format!(
                "a resident parameter row must hold {width} values, got {}",
                lane_params.len()
            )));
        }
        if let Some(value) = lane_params.iter().find(|value| !value.is_finite()) {
            return Err(GymnasiumError::ValueError(format!(
                "a resident parameter row must be finite, got {value}"
            )));
        }
        Ok(())
    }

    /// Replace the device buffer and its mirror together, so a failed upload changes neither.
    fn upload_params(&mut self, values: Vec<f32>) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::SetParams)?;
        #[cfg(test)]
        {
            self.param_upload_calls += 1;
            self.param_upload_bytes += values.len() * size_of::<f32>();
        }
        #[cfg(test)]
        let failure = self.take_failure();
        let uploaded = runtime::catch_provider_panic("resident parameter upload", || {
            let client = self.client();
            let handle = client.create_from_slice(f32::as_bytes(&values));
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ParameterProvider)) {
                return Err(injected_failure(ResidentFailureStage::ParameterProvider));
            }
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ParameterProviderPanic)) {
                panic!("resident parameter provider failure injection");
            }
            Ok(handle)
        });
        match uploaded {
            Ok(handle) => {
                self.params = handle;
                self.host_params = values;
                Ok(())
            }
            Err(source) => Err(self.provider_failure(EnvironmentOperation::SetParams, source)),
        }
    }

    #[cfg(test)]
    pub(crate) const fn param_upload_stats(&self) -> (usize, usize) {
        (self.param_upload_calls, self.param_upload_bytes)
    }

    #[cfg(test)]
    pub(crate) const fn param_mirror_clone_count(&self) -> usize {
        self.param_mirror_clones
    }

    /// Test-only `(fresh state allocations, spare state reuses)` across this core's steps.
    #[cfg(test)]
    pub(crate) const fn state_buffer_stats(&self) -> (usize, usize) {
        (self.state_allocations, self.state_reuses)
    }

    /// Take the spare state buffer when this core is its only owner and it has the step's byte
    /// extent. `Handle::can_mut` counts handles, not queued kernel bindings: a launch that still
    /// reads the spare as its input is ordered before the next launch that writes it, because
    /// every launch of this core queues on its own stream. The extent is the handle's used size:
    /// the allocator pads the underlying buffer to its alignment and trims the handle back with
    /// offsets. A spare shared with anyone else, or sized differently (a test may install its own
    /// state), is dropped and never written.
    fn take_reusable_state(&mut self, bytes: usize) -> Option<Handle> {
        let spare = self.spare_state.take()?;
        (spare.can_mut() && usize::try_from(spare.size_in_used()).is_ok_and(|size| size == bytes))
            .then_some(spare)
    }

    /// Put every lane mid-episode for an engineered-state test: `lane_counters` (lane-major,
    /// `counter_slots` per lane) replace the counters and every autoreset flag is cleared, so the
    /// next step advances the state the test installed instead of resetting it.
    #[cfg(test)]
    pub(crate) fn engineer_mid_episode(&mut self, lane_counters: &[u32]) {
        assert_eq!(lane_counters.len(), self.num_envs * self.counter_slots);
        let client = self.client();
        let mut values = lane_counters.to_vec();
        values.resize(self.num_envs * (self.counter_slots + 1), 0);
        self.counters = client.create_from_slice(u32::as_bytes(&values));
        self.done = runtime::fresh_u32_flag_buffer(&client, self.num_envs, 0);
    }

    /// Clone the immutable `[N]` all-zero transition signal.
    pub(crate) fn zero_flags(&self) -> Handle {
        self.zero_flags.clone()
    }

    /// Run one on-device autoreset step. Provides this step's three output buffers (`[N·state_dim]`
    /// state + `[N]` terminated/reward, in that order), computes the tiled launch grid at
    /// `block` units per cube, hands the input+output handles to `launch` (which calls the env's own
    /// kernel with its action/step_count extras), then commits the new state (`out_state`→`state`,
    /// `out_terminated`→`done`) and returns this transition's [`DeviceStep`], whose `first` signal
    /// is the `done` buffer the step consumed (see [`StepBuffers`]).
    ///
    /// The state output ping-pongs: it is the state buffer the previous step consumed when this
    /// core is that buffer's only owner, and a fresh allocation otherwise. Every step kernel
    /// writes every element of `out_state` for every lane, so a reused buffer's old contents are
    /// never read. The termination and reward outputs stay fresh per step: they leave the core in
    /// the returned [`DeviceStep`], whose leases must read as unshared once it drops.
    pub(crate) fn step<F>(&mut self, block: u32, launch: F) -> GymnasiumResult<DeviceStep<R>>
    where
        F: FnOnce(&Client, CubeCount, CubeDim, &StepBuffers),
    {
        self.ensure_ready(EnvironmentOperation::Step)?;
        #[cfg(test)]
        let failure = self.take_failure();
        #[cfg(test)]
        if matches!(failure, Some(ResidentFailureStage::Preflight)) {
            return Err(Self::unchanged_failure(
                EnvironmentOperation::Step,
                injected_failure(ResidentFailureStage::Preflight),
            ));
        }
        let n = self.num_envs;
        let state_bytes = self.state_len() * size_of::<f32>();
        let reused_state = self.take_reusable_state(state_bytes);
        #[cfg(test)]
        if reused_state.is_some() {
            self.state_reuses += 1;
        } else {
            self.state_allocations += 1;
        }
        let outputs =
            runtime::catch_provider_panic("resident step allocation and provider launch", || {
                let client = self.client();
                let out_state = reused_state.unwrap_or_else(|| client.empty(state_bytes));
                let out_terminated = client.empty(n * size_of::<u32>());
                let out_reward = client.empty(n * size_of::<f32>());
                let (cubes, dim) = runtime::launch_dims(&client, n as u32, block);
                let buffers = StepBuffers {
                    in_state: self.state.clone(),
                    state_len: self.state_len(),
                    seed: self.seed,
                    counters: self.counters.clone(),
                    counter_len: n * (self.counter_slots + 1),
                    params: self.params.clone(),
                    params_len: self.params_len(),
                    out_state: out_state.clone(),
                    out_terminated: out_terminated.clone(),
                    out_reward: out_reward.clone(),
                };
                launch(&client, cubes, dim, &buffers);
                #[cfg(test)]
                if matches!(failure, Some(ResidentFailureStage::Provider)) {
                    return Err(injected_failure(ResidentFailureStage::Provider));
                }
                #[cfg(test)]
                if matches!(failure, Some(ResidentFailureStage::ProviderPanic)) {
                    panic!("resident provider failure injection");
                }
                Ok((out_state, out_terminated, out_reward))
            });
        let (out_state, out_terminated, out_reward) = match outputs {
            Ok(outputs) => outputs,
            Err(source) => {
                return Err(self.provider_failure(EnvironmentOperation::Step, source));
            }
        };
        // Resident: the packed output becomes the next step's state; `done` = this step's
        // terminated. The consumed state becomes the spare the next step may write. It is
        // written only if nothing else holds it then, so a retained handle (e.g. a rollout's
        // observation clone) is never mutated in place afterwards; consumer observation leases
        // are packed copies and never alias it.
        // The consumed `done` becomes this transition's `first`: the kernel reset exactly the
        // lanes it flags. No kernel writes a `done` buffer after the step that produced it.
        self.spare_state = Some(mem::replace(&mut self.state, out_state));
        let first = mem::replace(&mut self.done, out_terminated.clone());
        let step = DeviceStep::from_signals(
            out_reward,
            out_terminated,
            self.zero_flags(),
            first,
            n,
            self.device.clone(),
        );
        #[cfg(test)]
        {
            let post_commit =
                runtime::catch_provider_panic("resident post-commit transition assembly", || {
                    if matches!(failure, Some(ResidentFailureStage::PostCommit)) {
                        return Err(injected_failure(ResidentFailureStage::PostCommit));
                    }
                    if matches!(failure, Some(ResidentFailureStage::PostCommitPanic)) {
                        panic!("resident post-commit failure injection");
                    }
                    Ok(step)
                });
            match post_commit {
                Ok(step) => Ok(step),
                Err(source) => Err(self.poisoned_failure(EnvironmentOperation::Step, source)),
            }
        }
        #[cfg(not(test))]
        Ok(step)
    }
}

#[cfg(test)]
mod tests {
    use std::thread;

    #[cfg(not(feature = "cubecl-wgpu"))]
    use cubecl::cpu;
    use cubecl::prelude::*;
    use cubecl::server::Handle;
    #[cfg(feature = "cubecl-wgpu")]
    use cubecl::wgpu;
    use cubecl_runtime::runtime::Runtime;

    use super::{ActionValidationSpec, ResidentCore};
    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = wgpu::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = cpu::CpuRuntime;
    type Dev = <Rt as Runtime>::Device;

    fn core() -> ResidentCore<Rt> {
        ResidentCore::try_new_on(
            4,
            2,
            1,
            &[1.0, 2.0],
            17,
            Dev::default(),
            ActionValidationSpec::Discrete { n_actions: 2 },
        )
        .expect("resident test core")
    }

    fn read_params(handle: Handle) -> Vec<f32> {
        let client = Rt::client(&Dev::default());
        f32::from_bytes(&client.read_one_unchecked(handle)).to_vec()
    }

    /// Stands in for a step kernel: the next state is the current one.
    #[cube(launch)]
    fn copy_state(source: &[f32], destination: &mut [f32]) {
        if ABSOLUTE_POS < source.len() {
            destination[ABSOLUTE_POS] = source[ABSOLUTE_POS];
        }
    }

    /// Stands in for a step kernel whose every output differs from its input: the next state is
    /// the current one plus one.
    #[cube(launch)]
    fn increment_state(source: &[f32], destination: &mut [f32]) {
        if ABSOLUTE_POS < source.len() {
            destination[ABSOLUTE_POS] = source[ABSOLUTE_POS] + 1.0f32;
        }
    }

    fn increment(core: &mut ResidentCore<Rt>) {
        let elements = core.num_envs * core.state_dim;
        // SAFETY: the test core's `in_state` and `out_state` each hold `num_envs · state_dim` =
        // `elements` values.
        let step = core
            .step(64, |client, _, _, buffers| unsafe {
                increment_state::launch(
                    client,
                    CubeCount::Static(1, 1, 1),
                    CubeDim::new_1d(elements as u32),
                    BufferArg::from_raw_parts(buffers.in_state.clone(), elements),
                    BufferArg::from_raw_parts(buffers.out_state.clone(), elements),
                );
            })
            .expect("a healthy resident step");
        drop(step);
    }

    /// With no other holder, the state output alternates between two buffers: one allocation
    /// for the first step, then every step writes the buffer the previous step consumed.
    #[test]
    fn state_output_ping_pongs_while_the_core_owns_the_spare() {
        let mut core = core();
        let elements = core.num_envs * core.state_dim;
        for _ in 0..6 {
            increment(&mut core);
        }
        assert_eq!(
            core.state_buffer_stats(),
            (1, 5),
            "six unshared steps must allocate one state output and reuse the spare five times"
        );
        assert_eq!(read_params(core.state.clone()), vec![6.0; elements]);
    }

    /// A state handle someone else still holds (as `step_k` holds each step's observation) is
    /// never a later step's output: the step allocates instead, and the held contents survive.
    #[test]
    fn a_retained_state_handle_is_never_written_by_a_later_step() {
        let mut core = core();
        let elements = core.num_envs * core.state_dim;
        increment(&mut core);
        let retained = core.state.clone();
        for _ in 0..3 {
            increment(&mut core);
        }
        assert_eq!(
            core.state_buffer_stats(),
            (2, 2),
            "the step whose spare is retained must allocate; the others reuse"
        );
        assert_eq!(
            read_params(retained),
            vec![1.0; elements],
            "a retained state handle must keep the contents of the step that produced it"
        );
        assert_eq!(read_params(core.state.clone()), vec![4.0; elements]);
    }

    /// An environment stepped from another thread than the one it was built on frees its old
    /// state while that step is still queued. The building thread's next allocation of the same
    /// size may reuse that memory, so the step must still be ordered before the reuse.
    #[test]
    fn a_step_taken_on_another_thread_reads_the_state_it_was_given() {
        let mut core = core();
        let elements = core.num_envs * core.state_dim;
        thread::scope(|scope| {
            scope
                .spawn(|| {
                    // SAFETY: the test core's `in_state` and `out_state` each hold `num_envs ·
                    // state_dim` = `elements` values.
                    core.step(64, |client, _, _, buffers| unsafe {
                        copy_state::launch(
                            client,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(elements as u32),
                            BufferArg::from_raw_parts(buffers.in_state.clone(), elements),
                            BufferArg::from_raw_parts(buffers.out_state.clone(), elements),
                        );
                    })
                    .expect("a healthy resident step");
                })
                .join()
                .expect("the stepping thread");
        });
        let client = Rt::client(&Dev::default());
        for _ in 0..4 {
            let reused = client.create_from_slice(f32::as_bytes(&vec![9.0; elements]));
            let _ = client.read_one_unchecked(reused);
        }
        assert_eq!(
            read_params(core.state),
            vec![0.0; elements],
            "the step read memory its building thread had reused"
        );
    }

    #[test]
    fn batched_lane_replacement_uploads_once_and_retains_old_lease() {
        let mut core = core();
        let old_params = core.params.clone();
        let before = core.param_upload_stats();
        let updates = vec![(1, vec![3.0, 4.0]), (3, vec![5.0, 6.0])];

        core.set_lanes_params(&updates)
            .expect("valid batched resident parameter update");

        let after = core.param_upload_stats();
        assert_eq!(after.0 - before.0, 1, "batch must upload one replacement");
        assert_eq!(
            core.param_mirror_clone_count(),
            1,
            "batch must clone the host mirror once"
        );
        assert_eq!(
            after.1 - before.1,
            4 * 2 * size_of::<f32>(),
            "batch upload must contain the full lane-major parameter buffer"
        );
        assert_eq!(
            read_params(old_params),
            vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
            "old parameter lease must retain its original contents"
        );
        assert_eq!(
            read_params(core.params.clone()),
            vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 5.0, 6.0],
            "new resident parameters must contain every requested lane row"
        );

        let before_empty = core.param_upload_stats();
        core.set_lanes_params(&[])
            .expect("empty batch is a gated no-op");
        assert_eq!(core.param_upload_stats(), before_empty);
    }

    #[test]
    fn parameter_upload_failure_preserves_buffers_and_gates_future_writes() {
        use gymnasium_core::{EnvironmentOperation, GymnasiumError, MutationDisposition};

        for stage in [
            super::ResidentFailureStage::ParameterProvider,
            super::ResidentFailureStage::ParameterProviderPanic,
        ] {
            let mut core = core();
            let old_params = core.params.clone();
            let original = read_params(old_params.clone());
            let before = core.param_upload_stats();
            core.inject_failure(stage);

            let error = core
                .set_lanes_params(&[(0, vec![3.0, 4.0])])
                .expect_err("injected parameter upload failure");
            assert!(matches!(
                &error,
                GymnasiumError::EnvironmentOperationError {
                    operation: EnvironmentOperation::SetParams,
                    disposition: MutationDisposition::ProviderUnknown,
                    ..
                }
            ));
            if stage == super::ResidentFailureStage::ParameterProviderPanic {
                assert!(
                    error.to_string().contains("panicked"),
                    "parameter provider panic must be contained: {error}"
                );
            }
            let after = core.param_upload_stats();
            assert_eq!(after.0 - before.0, 1);
            assert_eq!(
                core.param_mirror_clone_count(),
                1,
                "the replacement is cloned once before the provider boundary"
            );
            assert_eq!(
                read_params(old_params),
                original,
                "failed upload must preserve retained old leases"
            );
            assert_eq!(
                read_params(core.params.clone()),
                original,
                "failed upload must not swap the current handle"
            );
            assert_eq!(
                core.lane_params_f64(0).expect("host parameter mirror"),
                vec![1.0, 2.0],
                "failed upload must preserve the host mirror"
            );

            let gated = core
                .set_lanes_params(&[])
                .expect_err("empty parameter batch must respect terminal health");
            assert!(matches!(
                &gated,
                GymnasiumError::EnvironmentOperationError {
                    operation: EnvironmentOperation::SetParams,
                    disposition: MutationDisposition::ProviderUnknown,
                    ..
                }
            ));
        }
    }

    #[test]
    fn batched_lane_validation_rejects_before_clone_or_upload() {
        let mut core = core();
        let original = read_params(core.params.clone());
        let cases = [
            (vec![(4, vec![3.0, 4.0])], "out of range"),
            (vec![(1, vec![3.0]), (2, vec![4.0])], "must hold 2 values"),
            (vec![(1, vec![3.0, f32::NAN])], "must be finite"),
            (
                vec![(1, vec![3.0, 4.0]), (1, vec![5.0, 6.0])],
                "duplicate lane",
            ),
        ];

        for (updates, label) in cases {
            let before = core.param_upload_stats();
            let error = core
                .set_lanes_params(&updates)
                .expect_err("invalid batch must be rejected");
            assert!(error.to_string().contains(label), "{label}: {error}");
            assert_eq!(
                core.param_upload_stats(),
                before,
                "{label} validation must not reach the upload boundary"
            );
            assert_eq!(
                core.param_mirror_clone_count(),
                0,
                "{label} validation must not clone the host mirror"
            );
            assert_eq!(
                read_params(core.params.clone()),
                original,
                "{label} validation must preserve current parameters"
            );
        }
    }
}
