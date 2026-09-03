//! PRIVATE simulation-policy owner for the resident area: the shared resident state/autoreset
//! buffer lifecycle ([`ResidentCore`]), the per-step buffer protocol ([`StepBuffers`]), and the
//! in-kernel [`hash_draw()`] PRNG every reset/respawn draw maps onto (`#[cube]` also emits a
//! same-named module, so the link is disambiguated to the function). Each resident env keeps only
//! its own `#[cube(launch)]` kernels and env-specific extras (action handles, `step_count`,
//! `pipe_serial`); the alloc/commit/transition-assembly policy lives here once.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition};

use super::lease::{ActionValidationCache, ActionValidationSpec};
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

/// Failure points used by the resident disposition tests. The hook is deliberately owned by the
/// shared core so every resident family exercises the same commit boundary. It is compiled only
/// into unit tests and is not a production control surface.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum ResidentFailureStage {
    /// A checked preflight failure: no provider call or resident mutation has begun.
    Preflight,
    /// A provider failure after the kernel launch boundary but before the state-handle commit.
    Provider,
    /// A provider panic after launch, contained by the synchronous provider boundary.
    ProviderPanic,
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
/// `ProviderUnknown` means CubeCL/WGPU failed at a boundary where launch progress cannot be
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
            Err(environment_operation_error(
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
        environment_operation_error(operation, disposition, source)
    }
}

fn environment_operation_error(
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
    source: GymnasiumError,
) -> GymnasiumError {
    GymnasiumError::EnvironmentOperationError {
        operation,
        disposition,
        source: Box::new(source),
    }
}

#[cfg(test)]
fn injected_failure(stage: ResidentFailureStage) -> GymnasiumError {
    GymnasiumError::DependencyError(format!("resident failure injection reached {stage:?}"))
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
    /// Per-environment validation scratch and immutable continuous bounds. The checked action
    /// door reuses these handles on every call; it never allocates or uploads validation data in
    /// the hot path.
    action_validation: ActionValidationCache,
    /// WGPU device selector used for every allocation and launch owned by this environment.
    device: WgpuDevice,
    /// Shared resident provider-health owner. All five families route stateful operation gating
    /// and failure disposition through this field.
    health: ResidentHealth,
    #[cfg(test)]
    failure_stage: Option<ResidentFailureStage>,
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
        // All action-shape, bound, and launch arithmetic checks happen before the provider client
        // is acquired. The cache constructor repeats the pure checks defensively while creating
        // its handles inside the panic-containing provider boundary.
        let action_elements = action_validation.validate(num_envs)?;
        let action_validation_bytes = validate_buffer_bytes(
            action_elements,
            core::mem::size_of::<u32>(),
            "action validation scratch",
        )?;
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
                let action_validation = ActionValidationCache::try_new(
                    &client,
                    num_envs,
                    action_validation,
                    action_validation_bytes,
                )?;
                Ok(Self {
                    num_envs,
                    state_dim,
                    state: client.create_from_slice(&zeros_state),
                    done: fresh_u32_flag_buffer(&client, num_envs, 1),
                    zero_flags: fresh_u32_flag_buffer(&client, num_envs, 0),
                    episode: fresh_u32_flag_buffer(&client, num_envs, 0),
                    seed_handle: client.create_from_slice(u32::as_bytes(&[fold_seed(seed)])),
                    action_validation,
                    device,
                    health: ResidentHealth::new(),
                    #[cfg(test)]
                    failure_stage: None,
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

    /// Reusable action-validation storage owned by this resident environment.
    pub fn action_validation(&self) -> &ActionValidationCache {
        &self.action_validation
    }

    /// Last known resident mutation disposition. Validation/preflight failures remain
    /// [`MutationDisposition::Unchanged`]; provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`.
    pub const fn disposition(&self) -> MutationDisposition {
        self.health.disposition()
    }

    /// Gate a stateful resident operation after a provider failure. A full reset is deliberately
    /// not accepted after `ProviderUnknown`/`Poisoned`: CubeCL 0.10 exposes neither cancellation
    /// nor completion proof for a failed launch, so reconstruction is the only sound recovery.
    pub fn ensure_ready(&self, operation: EnvironmentOperation) -> GymnasiumResult<()> {
        self.health.ensure_ready(operation)
    }

    /// Wrap a provider failure whose launch/commit state is not knowable.
    pub fn provider_failure(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.failure_with_disposition(operation, MutationDisposition::ProviderUnknown, source)
    }

    /// Wrap a failure after resident state has been committed. This is terminally poisoned.
    pub fn poisoned_failure(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        self.failure_with_disposition(operation, MutationDisposition::Poisoned, source)
    }

    /// Convert an outer synchronous provider boundary into `ProviderUnknown`, while preserving a
    /// typed failure already classified by this core. This avoids replacing a post-commit poison
    /// (or a preflight unchanged error) when an outer family wrapper adds its own catch boundary.
    pub fn provider_result<T>(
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
        {
            if *source_operation == operation {
                return source;
            }
        }
        self.health.fail(operation, disposition, source)
    }

    /// Wrap a recoverable operation failure that did not touch resident state.
    pub fn unchanged_failure(
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> GymnasiumError {
        environment_operation_error(operation, MutationDisposition::Unchanged, source)
    }

    /// Re-label a failure from the shared step helper as a reset failure while preserving the
    /// health disposition already recorded by the owner.
    pub fn reset_failure(&mut self, source: GymnasiumError) -> GymnasiumError {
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
            environment_operation_error(EnvironmentOperation::Reset, self.disposition(), source)
        }
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.failure_stage = Some(stage);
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
    pub fn finish_family_step(
        &mut self,
        step: DeviceStep,
        operation: &'static str,
    ) -> GymnasiumResult<DeviceStep> {
        #[cfg(test)]
        if self.take_failure_if(ResidentFailureStage::FamilyPostCommitPanic) {
            let caught: GymnasiumResult<()> = catch_provider_panic(operation, || {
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

    /// Reset the shared autoreset flags for an all-lanes reset: `done` all-1s (so the next launch
    /// autoresets every lane) and `episode` all-0s. Flag-buffer replacement is a synchronous
    /// provider boundary: a provider error or recoverable panic is classified as
    /// `ProviderUnknown` and gates the environment because CubeCL exposes no rollback proof.
    /// The caller then launches one zero-action step (its own kernel) to draw fresh on-device init
    /// states; the continuous envs additionally re-zero their `step_count` (and Flappy its
    /// `pipe_serial`).
    pub fn reset_flags(&mut self) -> GymnasiumResult<()> {
        self.ensure_ready(EnvironmentOperation::Reset)?;
        #[cfg(test)]
        let failure = self.take_failure();
        let result = catch_provider_panic("resident reset flag allocation", || {
            let client = self.client();
            let done = fresh_u32_flag_buffer(&client, self.num_envs, 1);
            let episode = fresh_u32_flag_buffer(&client, self.num_envs, 0);
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ResetProvider)) {
                return Err(injected_failure(ResidentFailureStage::ResetProvider));
            }
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ResetProviderPanic)) {
                panic!("resident reset provider failure injection");
            }
            Ok((done, episode))
        });
        match result {
            Ok((done, episode)) => {
                self.done = done;
                self.episode = episode;
                Ok(())
            }
            Err(source) => Err(self.provider_failure(EnvironmentOperation::Reset, source)),
        }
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
    pub fn step<F>(&mut self, block: u32, launch: F) -> GymnasiumResult<DeviceStep>
    where
        F: FnOnce(&ComputeClient<WgpuRuntime>, CubeCount, CubeDim, &StepBuffers),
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
        let outputs = catch_provider_panic("resident step allocation and provider launch", || {
            let client = self.client();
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
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::Provider)) {
                return Err(injected_failure(ResidentFailureStage::Provider));
            }
            #[cfg(test)]
            if matches!(failure, Some(ResidentFailureStage::ProviderPanic)) {
                panic!("resident provider failure injection");
            }
            Ok((out_state, out_terminated, out_reward, out_first))
        });
        let (out_state, out_terminated, out_reward, out_first) = match outputs {
            Ok(outputs) => outputs,
            Err(source) => {
                return Err(self.provider_failure(EnvironmentOperation::Step, source));
            }
        };
        // Resident: the packed output becomes the next step's state; `done` = this step's
        // terminated. A fresh `out_state` is allocated each launch, so a handle returned to a
        // consumer (e.g. `obs_packed_buffer`'s copy source) is never mutated in place afterwards.
        self.state = out_state;
        self.done = out_terminated.clone();
        let step = DeviceStep::from_signals(
            out_reward,
            out_terminated,
            self.zero_flags(),
            out_first,
            n,
            self.device.clone(),
        );
        #[cfg(test)]
        {
            let post_commit =
                catch_provider_panic("resident post-commit transition assembly", || {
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
