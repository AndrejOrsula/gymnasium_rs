//! PRIVATE device-lease owner for the resident area: minting typed [`CubeClBuffer<R>`] leases
//! over producer-allocated handles, and validating host- and device-side actions (shape, dtype,
//! recorded device selector, and exact values) BEFORE any environment kernel launch — so an
//! action-validation `Err` always leaves resident state unmutated.

#[cfg(test)]
use core::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_environment::stream::StreamId;
use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult};

use super::{host, runtime};

#[cfg(test)]
thread_local! {
    static VALIDATION_PROVIDER_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Upload a host action row (`[N]` discrete `u32` or `[N, ACT_DIM]` continuous `f32`) as a
/// typed device lease of `shape` and `dtype` on `device`.
pub(super) fn upload_action_lease<R: CubeClBackend, E: CubeElement>(
    actions: &[E],
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &R::Device,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let handle = runtime::catch_provider_panic("resident host action upload", || {
        let client = runtime::runtime_client::<R>(device);
        Ok(client.create_from_slice(E::as_bytes(actions)))
    })?;
    // SAFETY: the handle was just allocated from the runtime client for `device`, which is the
    // selector recorded on the lease.
    unsafe { resident_lease(handle, shape, dtype, device) }
}

/// Mint a typed lease over a handle a resident producer just allocated.
///
/// The ONE `unsafe` import point the resident environments share: each of them hands out its
/// observation / render / action-driven signals as typed [`CubeClBuffer<R>`] leases, and this is
/// where the shape, dtype and device selector get attached.
///
/// # Safety
///
/// `handle` must have been allocated by `R::client(device)`. Resident producers satisfy
/// this by construction — every handle they lease out comes from their own `ResidentCore::client()`,
/// whose selector IS the `device` they pass here. The byte extent against `shape`/`dtype` is the
/// only part checked (by `try_from_handle`).
pub(crate) unsafe fn resident_lease<R: CubeClBackend>(
    handle: Handle,
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &R::Device,
) -> GymnasiumResult<CubeClBuffer<R>> {
    // SAFETY: forwarded to this function's own caller contract, discharged at each producer.
    unsafe { CubeClBuffer::<R>::try_from_handle(handle, shape, dtype, device.clone()) }
}

/// Device-side action-validation resources selected once when a resident environment is built.
///
/// The checked action method still synchronizes the validity flags to the host, but it does not
/// allocate a flag buffer or upload continuous bounds on a hot call. The handles are private so
/// callers cannot mutate the immutable bounds or accidentally share the scratch buffer across
/// environments.
#[derive(Clone, Copy)]
pub(crate) enum ActionValidationSpec {
    Discrete {
        n_actions: usize,
    },
    Continuous {
        low: &'static [f32],
        high: &'static [f32],
    },
}

impl ActionValidationSpec {
    /// Action values per lane: one discrete index, or one value per continuous dimension.
    pub(crate) const fn lane_width(self) -> usize {
        match self {
            Self::Discrete { .. } => 1,
            Self::Continuous { low, .. } => low.len(),
        }
    }

    /// Validate the fixed action layout before the provider runtime is acquired.
    pub(super) fn validate(self, num_envs: usize) -> GymnasiumResult<usize> {
        match self {
            Self::Discrete { n_actions } => {
                if discrete_action_count(n_actions)? == 0 {
                    return Err(GymnasiumError::InvalidConfigError(
                        "resident discrete action count must be at least 1".to_string(),
                    ));
                }
                let elements = checked_action_elements(&[num_envs], "discrete action")?;
                runtime::validate_buffer_bytes(
                    elements,
                    size_of::<u32>(),
                    "action validation scratch",
                )?;
                Ok(elements)
            }
            Self::Continuous { low, high } => {
                validate_continuous_bounds(low, high)?;
                let elements =
                    checked_action_elements(&[num_envs, low.len()], "continuous action")?;
                runtime::validate_buffer_bytes(
                    elements,
                    size_of::<u32>(),
                    "action validation scratch",
                )?;
                runtime::validate_buffer_bytes(
                    low.len(),
                    size_of::<f32>(),
                    "continuous action lower bounds",
                )?;
                runtime::validate_buffer_bytes(
                    high.len(),
                    size_of::<f32>(),
                    "continuous action upper bounds",
                )?;
                Ok(elements)
            }
        }
    }
}

/// The discrete action count in the kernel's `u32` action representation.
fn discrete_action_count(n_actions: usize) -> GymnasiumResult<u32> {
    u32::try_from(n_actions).map_err(|_| {
        GymnasiumError::InvalidConfigError(format!(
            "resident discrete action count {n_actions} exceeds the u32 action representation"
        ))
    })
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "one cache per resident environment keeps CubeCL 0.11 handles inline without extra allocations"
)]
enum ActionValidationKind {
    Discrete {
        n_actions: u32,
    },
    Continuous {
        low: &'static [f32],
        high: &'static [f32],
        low_handle: Handle,
        high_handle: Handle,
    },
}

/// Per-environment, per-device storage used by the checked action validator.
#[derive(Debug)]
pub(crate) struct ActionValidationCache {
    invalid: Handle,
    elements: usize,
    kind: ActionValidationKind,
    /// The owning environment's stream, which every validation launch and read queues on.
    stream: StreamId,
    provider_failed: Arc<AtomicBool>,
    #[cfg(test)]
    failure: Cell<Option<bool>>,
}

impl ActionValidationCache {
    /// Allocate the reusable invalid-flag scratch and, for continuous actions, the immutable
    /// bound buffers. Callers must run [`ActionValidationSpec::validate`] before entering this
    /// constructor so all configuration checks precede provider acquisition.
    pub(super) fn try_new(
        client: &Client,
        stream: StreamId,
        num_envs: usize,
        spec: ActionValidationSpec,
        invalid_bytes: usize,
    ) -> GymnasiumResult<Self> {
        let elements = spec.validate(num_envs)?;
        let invalid = validation_empty(client, invalid_bytes);
        let kind = match spec {
            ActionValidationSpec::Discrete { n_actions } => ActionValidationKind::Discrete {
                n_actions: discrete_action_count(n_actions)?,
            },
            ActionValidationSpec::Continuous { low, high } => {
                // These are the only bound uploads for this environment. Every later validation
                // launch reuses these handles without calling `create_from_slice`.
                ActionValidationKind::Continuous {
                    low,
                    high,
                    low_handle: validation_upload(client, f32::as_bytes(low)),
                    high_handle: validation_upload(client, f32::as_bytes(high)),
                }
            }
        };
        Ok(Self {
            invalid,
            elements,
            kind,
            stream,
            provider_failed: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            failure: Cell::new(None),
        })
    }

    /// Provider failure survives a cancelled caller because the read drain retains this latch.
    pub(super) fn provider_failed(&self) -> bool {
        self.provider_failed.load(Ordering::Acquire)
    }

    /// The client every validation launch and read uses, on the owning environment's stream.
    fn client<R: CubeClBackend>(&self, device: &R::Device) -> GymnasiumResult<Client> {
        self.provider_result(runtime::catch_provider_panic(
            "action validation client",
            || Ok(runtime::stream_client::<R>(device, self.stream)),
        ))
    }

    fn provider_result<T>(&self, result: GymnasiumResult<T>) -> GymnasiumResult<T> {
        if result.is_err() {
            self.provider_failed.store(true, Ordering::Release);
        }
        result
    }

    #[cfg(test)]
    pub(super) fn inject_read_failure(&self, panic: bool) {
        self.failure.set(Some(panic));
    }

    #[cfg(test)]
    fn read_failure_hook(&self) -> GymnasiumResult<()> {
        self.provider_result(runtime::catch_provider_panic(
            "action validation read",
            || match self.failure.take() {
                Some(true) => panic!("resident validation provider failure injection"),
                Some(false) => Err(GymnasiumError::DependencyError(
                    "resident validation provider failure injection".to_string(),
                )),
                None => Ok(()),
            },
        ))
    }

    /// Return the cache's fixed continuous bounds, if this is a continuous action cache.
    pub(super) fn continuous_bounds(&self) -> Option<(&'static [f32], &'static [f32])> {
        match &self.kind {
            ActionValidationKind::Discrete { .. } => None,
            ActionValidationKind::Continuous { low, high, .. } => Some((low, high)),
        }
    }

    /// Number of elements represented by the reusable validation scratch.
    fn elements(&self) -> usize {
        self.elements
    }

    /// Discrete action count represented by this cache.
    fn discrete_count(&self) -> Option<u32> {
        match &self.kind {
            ActionValidationKind::Discrete { n_actions } => Some(*n_actions),
            ActionValidationKind::Continuous { .. } => None,
        }
    }

    /// Reusable invalid flag handle. The validation kernels overwrite every element before the
    /// synchronous read, so a prior invalid call cannot leave stale flags behind.
    fn invalid_handle(&self) -> Handle {
        self.invalid.clone()
    }

    /// Continuous bound handles, retained for every checked call.
    fn continuous_handles(&self) -> Option<(Handle, Handle)> {
        match &self.kind {
            ActionValidationKind::Discrete { .. } => None,
            ActionValidationKind::Continuous {
                low_handle,
                high_handle,
                ..
            } => Some((low_handle.clone(), high_handle.clone())),
        }
    }
}

/// Allocate one validation-owned provider buffer. The test-only counter is source-owned evidence
/// that construction performs the fixed allocation set and hot validation only its fresh snapshot.
fn validation_empty(client: &Client, bytes: usize) -> Handle {
    #[cfg(test)]
    VALIDATION_PROVIDER_ALLOCATIONS.with(|count| count.set(count.get() + 1));
    client.empty(bytes)
}

/// Allocate the private copy one validation launch writes and its step reads.
///
/// It is fresh per call rather than cached like `invalid`: the step consumes it as its action
/// lease, and `step_device_unchecked` requires that nothing else retains that lease. A fresh
/// handle has exactly one writer and one reader. Both action dtypes are four bytes wide.
fn snapshot_empty(client: &Client, elements: usize) -> Handle {
    validation_empty(client, elements * size_of::<u32>())
}

/// Upload one immutable validation buffer. Kept separate from the hot validator so its test-only
/// allocation counter can pin the construction-versus-validation boundary.
fn validation_upload(client: &Client, bytes: &[u8]) -> Handle {
    #[cfg(test)]
    VALIDATION_PROVIDER_ALLOCATIONS.with(|count| count.set(count.get() + 1));
    client.create_from_slice(bytes)
}

#[cfg(test)]
fn validation_provider_allocations() -> usize {
    VALIDATION_PROVIDER_ALLOCATIONS.with(Cell::get)
}

/// Validate a host-provided discrete action row before any device launch or resident mutation.
pub(crate) fn validate_host_discrete_action_row(
    actions: &[u32],
    num_envs: usize,
    n_actions: usize,
    label: &str,
) -> GymnasiumResult<()> {
    if actions.len() != num_envs {
        return Err(GymnasiumError::ValueError(format!(
            "resident {label} action shape must be [{num_envs}], got [{}]",
            actions.len()
        )));
    }
    let n_actions = u32::try_from(n_actions).map_err(|_| {
        GymnasiumError::InvalidConfigError(format!(
            "resident {label} action count {n_actions} exceeds the u32 action representation"
        ))
    })?;
    if n_actions == 0 {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "resident {label} action count must be at least 1"
        )));
    }
    for (lane, &action) in actions.iter().enumerate() {
        if action >= n_actions {
            return Err(GymnasiumError::SpaceError(format!(
                "resident {label} action at lane {lane} must be in [0, {n_actions}), got {action}"
            )));
        }
    }
    Ok(())
}

/// Validate every host row before a resident rollout starts. This keeps malformed later rows
/// from allowing earlier rows to commit device state.
pub(crate) fn validate_host_discrete_action_rows(
    rows: &[Vec<u32>],
    num_envs: usize,
    n_actions: usize,
    label: &str,
) -> GymnasiumResult<()> {
    for (step, row) in rows.iter().enumerate() {
        validate_host_discrete_action_row(
            row,
            num_envs,
            n_actions,
            &format!("{label} step {step}"),
        )?;
    }
    Ok(())
}

/// Validate a flattened host continuous action row before any device launch or resident
/// mutation. Values are checked for finiteness as well as the exact per-dimension domain.
#[cfg(test)]
pub(crate) fn validate_host_continuous_action_row(
    actions: &[f32],
    num_envs: usize,
    action_dim: usize,
    low: &[f32],
    high: &[f32],
    label: &str,
) -> GymnasiumResult<()> {
    if action_dim == 0 || low.len() != action_dim || high.len() != action_dim {
        return Err(GymnasiumError::InvalidConfigError(format!(
            "resident {label} action bounds must contain one ordered interval per action dimension"
        )));
    }
    for (dimension, (&lower, &upper)) in low.iter().zip(high).enumerate() {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "resident {label} action bounds at dimension {dimension} must be finite and ordered, got [{lower}, {upper}]"
            )));
        }
    }
    let expected_len = num_envs.checked_mul(action_dim).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "resident {label} action shape [{num_envs}, {action_dim}] overflows element count"
        ))
    })?;
    if actions.len() != expected_len {
        return Err(GymnasiumError::ValueError(format!(
            "resident {label} action shape must be [{num_envs}, {action_dim}], got [{}] flat values",
            actions.len()
        )));
    }
    for (flat_index, &action) in actions.iter().enumerate() {
        let dimension = flat_index % action_dim;
        if !action.is_finite() || action < low[dimension] || action > high[dimension] {
            return Err(GymnasiumError::SpaceError(format!(
                "resident {label} action at flat index {flat_index} must be finite and in [{}, {}], got {action}",
                low[dimension], high[dimension]
            )));
        }
    }
    Ok(())
}

fn validate_continuous_bounds(low: &[f32], high: &[f32]) -> GymnasiumResult<()> {
    if low.is_empty() || low.len() != high.len() {
        return Err(GymnasiumError::InvalidConfigError(
            "resident continuous action bounds must contain matching non-empty arrays".to_string(),
        ));
    }
    for (dimension, (&lower, &upper)) in low.iter().zip(high).enumerate() {
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "resident continuous action bounds at dimension {dimension} must be finite and ordered, got [{lower}, {upper}]"
            )));
        }
    }
    Ok(())
}

/// Device-side validation kernels. `CubeClBuffer<R>` deliberately carries metadata, not host
/// values, so the exact value check must inspect the provider buffer itself. Each invocation
/// writes a private flag slot; there is no shared atomic/racy accumulator. It also copies the value
/// it checked into the private snapshot the environment steps on, so the stepped value is the
/// checked one even if the caller's buffer changes afterwards.
#[cube(launch)]
fn validate_u32_action_values(
    action: &[u32],
    invalid: &mut [u32],
    snapshot: &mut [u32],
    n_actions: u32,
) {
    if ABSOLUTE_POS < action.len() {
        let value = action[ABSOLUTE_POS];
        snapshot[ABSOLUTE_POS] = value;
        invalid[ABSOLUTE_POS] = select(value < n_actions, 0u32, 1u32);
    }
}

#[cube(launch)]
fn validate_f32_action_values(
    action: &[f32],
    low: &[f32],
    high: &[f32],
    invalid: &mut [u32],
    snapshot: &mut [f32],
) {
    if ABSOLUTE_POS < action.len() {
        let dimension = ABSOLUTE_POS % low.len();
        let value = action[ABSOLUTE_POS];
        snapshot[ABSOLUTE_POS] = value;
        let non_finite = select(value.is_nan(), 1u32, select(value.is_inf(), 1u32, 0u32));
        let out_of_bounds = select(
            value < low[dimension],
            1u32,
            select(value > high[dimension], 1u32, 0u32),
        );
        invalid[ABSOLUTE_POS] = select(non_finite + out_of_bounds > 0u32, 1u32, 0u32);
    }
}

/// Reject an action lease whose shape, dtype or recorded device selector does not match what the
/// resident kernel expects, BEFORE the validation or environment launch. Every resident env's
/// `step_device` calls this first, so invalid metadata leaves resident state untouched.
///
/// This admission check compares the lease's recorded device selector; CubeCL 0.11 also checks
/// its raw handle's service identity when submitting provider operations. A `CubeClBuffer<R>` made through its
/// unsafe constructor must therefore still obey that constructor's provider-origin contract.
pub(crate) fn validate_action_buffer<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_dtype: DeviceDType,
    expected_device: &R::Device,
) -> GymnasiumResult<()> {
    if action.shape() != expected_shape {
        return Err(GymnasiumError::ValueError(format!(
            "resident action shape must be {expected_shape:?}, got {:?}",
            action.shape()
        )));
    }
    if action.dtype() != expected_dtype {
        return Err(GymnasiumError::TypeError(format!(
            "resident action dtype must be {}, got {}",
            expected_dtype.as_str(),
            action.dtype().as_str()
        )));
    }
    if action.device() != expected_device {
        return Err(GymnasiumError::ValueError(format!(
            "resident action device must be {expected_device:?}, got {:?}",
            action.device()
        )));
    }
    Ok(())
}

fn checked_action_elements(expected_shape: &[usize], label: &str) -> GymnasiumResult<usize> {
    let elements = expected_shape.iter().try_fold(1usize, |elements, &size| {
        elements.checked_mul(size).ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "resident {label} shape {expected_shape:?} overflows element count"
            ))
        })
    })?;
    if elements == 0 {
        return Err(GymnasiumError::ValueError(format!(
            "resident {label} shape {expected_shape:?} must contain at least one element"
        )));
    }
    u32::try_from(elements).map_err(|_| {
        GymnasiumError::ValueError(format!(
            "resident {label} element count {elements} exceeds the u32 kernel-index limit"
        ))
    })?;
    Ok(elements)
}

/// The lease a checked method steps on: this call's fresh snapshot, which its validation launch
/// filled with the values it accepted.
fn validated_snapshot<R: CubeClBackend>(
    snapshot: Handle,
    expected_shape: &[usize],
    dtype: DeviceDType,
    expected_device: &R::Device,
) -> GymnasiumResult<CubeClBuffer<R>> {
    // SAFETY: the validation launch allocated the snapshot with the runtime client of
    // `expected_device`, the device it validates for (pinned to the owner's stream).
    unsafe {
        CubeClBuffer::<R>::try_from_handle(
            snapshot,
            expected_shape.to_vec(),
            dtype,
            expected_device.clone(),
        )
    }
}

/// Validate discrete values in a device-resident action without copying the action itself to the
/// host. A provider validation kernel writes per-element validity flags; only those flags are read
/// back, and the environment kernel is launched only after every flag is clear.
fn discrete_validation_inputs<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<(Handle, Handle, usize, u32)> {
    validate_action_buffer(action, expected_shape, DeviceDType::U32, expected_device)?;
    let n_actions = cache.discrete_count().ok_or_else(|| {
        GymnasiumError::InvalidConfigError(
            "resident discrete action validator received a continuous cache".to_string(),
        )
    })?;
    let elements = checked_action_elements(expected_shape, "discrete action")?;
    if elements != cache.elements() {
        return Err(GymnasiumError::InvalidConfigError(
            "resident discrete action validator cache shape does not match the environment"
                .to_string(),
        ));
    }
    Ok((
        action.clone_handle(),
        cache.invalid_handle(),
        elements,
        n_actions,
    ))
}

fn launch_discrete_validation(
    client: &Client,
    action_handle: Handle,
    invalid_handle: Handle,
    elements: usize,
    n_actions: u32,
) -> GymnasiumResult<Handle> {
    runtime::catch_provider_panic("discrete action validation", || {
        let snapshot_handle = snapshot_empty(client, elements);
        let (cubes, dim) = runtime::launch_dims(client, elements as u32, 64);
        // `discrete_validation_inputs` checked the action lease's shape against `elements`, which
        // also equals the cache's invalid-flag scratch length; the snapshot was just allocated for
        // `elements` `u32` values on this client. `runtime::kernel_array` re-checks each extent.
        validate_u32_action_values::launch(
            client,
            cubes,
            dim,
            runtime::kernel_array::<u32>(action_handle, elements),
            runtime::kernel_array::<u32>(invalid_handle.clone(), elements),
            runtime::kernel_array::<u32>(snapshot_handle.clone(), elements),
            n_actions,
        );
        Ok(snapshot_handle)
    })
}

fn interpret_discrete_validation(invalid: &[u32], n_actions: u32) -> GymnasiumResult<()> {
    if let Some(flat_index) = invalid.iter().position(|&flag| flag != 0) {
        return Err(GymnasiumError::SpaceError(format!(
            "resident device discrete action at flat index {flat_index} is outside [0, {n_actions})"
        )));
    }
    Ok(())
}

pub(crate) fn validate_device_discrete_action_buffer<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let (action_handle, invalid_handle, elements, n_actions) =
        discrete_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.client::<R>(expected_device)?;
    let snapshot_handle = cache.provider_result(launch_discrete_validation(
        &client,
        action_handle,
        invalid_handle.clone(),
        elements,
        n_actions,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = cache.provider_result(host::read_device_values::<R, u32>(
        &client,
        invalid_handle,
        elements,
        "discrete action validation",
    ))?;
    interpret_discrete_validation(&invalid, n_actions)?;
    validated_snapshot(
        snapshot_handle,
        expected_shape,
        DeviceDType::U32,
        expected_device,
    )
}

/// Async counterpart to [`validate_device_discrete_action_buffer`]. Metadata and launch checks
/// are shared with the synchronous method; only the reusable flag readback is awaited.
pub(crate) async fn validate_device_discrete_action_buffer_async<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let (action_handle, invalid_handle, elements, n_actions) =
        discrete_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.client::<R>(expected_device)?;
    let snapshot_handle = cache.provider_result(launch_discrete_validation(
        &client,
        action_handle,
        invalid_handle.clone(),
        elements,
        n_actions,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = host::read_device_values_async::<R, u32>(
        &client,
        invalid_handle,
        elements,
        "discrete action validation",
        cache.provider_failed.clone(),
    )
    .await?;
    interpret_discrete_validation(&invalid, n_actions)?;
    validated_snapshot(
        snapshot_handle,
        expected_shape,
        DeviceDType::U32,
        expected_device,
    )
}

type ContinuousValidationInputs = (
    Handle,
    Handle,
    Handle,
    Handle,
    usize,
    &'static [f32],
    &'static [f32],
);

fn continuous_validation_inputs<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<ContinuousValidationInputs> {
    validate_action_buffer(action, expected_shape, DeviceDType::F32, expected_device)?;
    let (low, high) = cache.continuous_bounds().ok_or_else(|| {
        GymnasiumError::InvalidConfigError(
            "resident continuous action validator received a discrete cache".to_string(),
        )
    })?;
    if expected_shape.last().copied() != Some(low.len()) {
        return Err(GymnasiumError::ValueError(format!(
            "resident continuous action shape {expected_shape:?} does not match {} action bounds",
            low.len()
        )));
    }
    let elements = checked_action_elements(expected_shape, "continuous action")?;
    if elements != cache.elements() {
        return Err(GymnasiumError::InvalidConfigError(
            "resident continuous action validator cache shape does not match the environment"
                .to_string(),
        ));
    }
    let (low_handle, high_handle) = cache.continuous_handles().ok_or_else(|| {
        GymnasiumError::InvalidConfigError(
            "resident continuous action validator is missing bound handles".to_string(),
        )
    })?;
    Ok((
        action.clone_handle(),
        cache.invalid_handle(),
        low_handle,
        high_handle,
        elements,
        low,
        high,
    ))
}

fn launch_continuous_validation(
    client: &Client,
    action_handle: Handle,
    invalid_handle: Handle,
    low_handle: Handle,
    high_handle: Handle,
    elements: usize,
    low_len: usize,
) -> GymnasiumResult<Handle> {
    runtime::catch_provider_panic("continuous action validation", || {
        let snapshot_handle = snapshot_empty(client, elements);
        let (cubes, dim) = runtime::launch_dims(client, elements as u32, 64);
        // `continuous_validation_inputs` checked the action lease's shape against `elements`,
        // which also equals the cache's invalid-flag scratch length; the bound handles were
        // uploaded from the cache's `low`/`high` slices, whose shared length is `low_len`; and the
        // snapshot was just allocated for `elements` `u32` values on this client. `runtime::kernel_array`
        // re-checks each extent.
        validate_f32_action_values::launch(
            client,
            cubes,
            dim,
            runtime::kernel_array::<f32>(action_handle, elements),
            runtime::kernel_array::<f32>(low_handle, low_len),
            runtime::kernel_array::<f32>(high_handle, low_len),
            runtime::kernel_array::<u32>(invalid_handle.clone(), elements),
            runtime::kernel_array::<u32>(snapshot_handle.clone(), elements),
        );
        Ok(snapshot_handle)
    })
}

fn interpret_continuous_validation(
    invalid: &[u32],
    low: &[f32],
    high: &[f32],
) -> GymnasiumResult<()> {
    if let Some(flat_index) = invalid.iter().position(|&flag| flag != 0) {
        let dimension = flat_index % low.len();
        return Err(GymnasiumError::SpaceError(format!(
            "resident device continuous action at flat index {flat_index} is not finite or is outside [{}, {}] for dimension {dimension}",
            low[dimension], high[dimension]
        )));
    }
    Ok(())
}

/// Validate continuous values in a device-resident action without copying the action itself to
/// the host. Exact f32 comparisons, including NaN/infinity rejection, run in the provider kernel;
/// only per-element validity flags are read back.
pub(crate) fn validate_device_continuous_action_buffer<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let (action_handle, invalid_handle, low_handle, high_handle, elements, low, high) =
        continuous_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.client::<R>(expected_device)?;
    let snapshot_handle = cache.provider_result(launch_continuous_validation(
        &client,
        action_handle,
        invalid_handle.clone(),
        low_handle,
        high_handle,
        elements,
        low.len(),
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = cache.provider_result(host::read_device_values::<R, u32>(
        &client,
        invalid_handle,
        elements,
        "continuous action validation",
    ))?;
    interpret_continuous_validation(&invalid, low, high)?;
    validated_snapshot(
        snapshot_handle,
        expected_shape,
        DeviceDType::F32,
        expected_device,
    )
}

/// Async counterpart to [`validate_device_continuous_action_buffer`]. Metadata, bounds, launch,
/// and flag interpretation all use the same private seams as the synchronous validator.
pub(crate) async fn validate_device_continuous_action_buffer_async<R: CubeClBackend>(
    action: &CubeClBuffer<R>,
    expected_shape: &[usize],
    expected_device: &R::Device,
    cache: &ActionValidationCache,
) -> GymnasiumResult<CubeClBuffer<R>> {
    let (action_handle, invalid_handle, low_handle, high_handle, elements, low, high) =
        continuous_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.client::<R>(expected_device)?;
    let snapshot_handle = cache.provider_result(launch_continuous_validation(
        &client,
        action_handle,
        invalid_handle.clone(),
        low_handle,
        high_handle,
        elements,
        low.len(),
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = host::read_device_values_async::<R, u32>(
        &client,
        invalid_handle,
        elements,
        "continuous action validation",
        cache.provider_failed.clone(),
    )
    .await?;
    interpret_continuous_validation(&invalid, low, high)?;
    validated_snapshot(
        snapshot_handle,
        expected_shape,
        DeviceDType::F32,
        expected_device,
    )
}

#[cfg(test)]
mod tests {
    use std::thread;

    #[cfg(not(feature = "cubecl-wgpu"))]
    use cubecl::cpu;
    use cubecl::prelude::*;
    #[cfg(feature = "cubecl-wgpu")]
    use cubecl::wgpu;
    use cubecl_environment::stream::StreamId;
    use cubecl_runtime::runtime::Runtime;
    use gymnasium_core::DeviceDType;

    use super::{ActionValidationCache, ActionValidationSpec};
    // One runtime per feature profile: WGPU when enabled, else CubeCL CPU; the feature matrix
    // runs both.
    #[cfg(feature = "cubecl-wgpu")]
    type Rt = wgpu::WgpuRuntime;
    #[cfg(not(feature = "cubecl-wgpu"))]
    type Rt = cpu::CpuRuntime;
    type Dev = <Rt as Runtime>::Device;
    type Lease = gymnasium_core::CubeClBuffer<Rt>;

    /// Stands in for another task writing the caller's action buffer after validation returned.
    #[cube(launch)]
    fn overwrite_u32(values: &mut [u32], value: u32) {
        if ABSOLUTE_POS < values.len() {
            values[ABSOLUTE_POS] = value;
        }
    }

    /// Stands in for a step kernel that reads the validated snapshot.
    #[cube(launch)]
    fn copy_u32(source: &[u32], destination: &mut [u32]) {
        if ABSOLUTE_POS < source.len() {
            destination[ABSOLUTE_POS] = source[ABSOLUTE_POS];
        }
    }

    /// A method can run on another thread than the one its environment was built on. Validation and
    /// step both queue on the environment's stream, so the step still reads the values it was
    /// given after a later validation reuses the freed snapshot's memory.
    #[test]
    fn a_step_queued_on_another_thread_reads_its_own_validated_values() {
        let device = Dev::default();
        let client = Rt::client(&device);
        let cache = ActionValidationCache::try_new(
            &client,
            StreamId::current(),
            2,
            ActionValidationSpec::Discrete { n_actions: 2 },
            2 * size_of::<u32>(),
        )
        .expect("valid discrete validation cache");
        let lease = |values: [u32; 2]| {
            // SAFETY: the handle comes from `Rt::client(&device)`, the runtime client for `device`,
            // and holds the two `u32` values the `[2]` shape records.
            unsafe {
                Lease::try_from_handle(
                    client.create_from_slice(u32::as_bytes(&values)),
                    vec![2],
                    DeviceDType::U32,
                    device.clone(),
                )
            }
            .expect("typed discrete test action")
        };

        let first =
            super::validate_device_discrete_action_buffer(&lease([1, 1]), &[2], &device, &cache)
                .expect("an in-domain action validates");
        // The environment's client, as a method driven from another thread uses it.
        let owner = cache.client::<Rt>(&device).expect("the owner's client");
        let stepped = thread::scope(|scope| {
            scope
                .spawn(|| {
                    // A step launched from this thread, which then releases the snapshot.
                    let out = owner.empty(2 * size_of::<u32>());
                    // SAFETY: `first` is a validated two-element `u32` snapshot and `out` was just
                    // allocated for two `u32` values.
                    unsafe {
                        copy_u32::launch(
                            &owner,
                            CubeCount::Static(1, 1, 1),
                            CubeDim::new_1d(2),
                            BufferArg::from_raw_parts(first.into_handle(), 2),
                            BufferArg::from_raw_parts(out.clone(), 2),
                        );
                    }
                    out
                })
                .join()
                .expect("the stepping thread")
        });
        for _ in 0..4 {
            super::validate_device_discrete_action_buffer(&lease([0, 0]), &[2], &device, &cache)
                .expect("an in-domain action validates");
        }
        assert_eq!(
            u32::from_bytes(&client.read_one_unchecked(stepped)).to_vec(),
            vec![1, 1],
            "the queued step read a later validation's values"
        );
    }

    #[test]
    fn the_checked_door_steps_on_a_private_copy_of_the_values_it_validated() {
        let client = Rt::client(&Dev::default());
        let cache = ActionValidationCache::try_new(
            &client,
            StreamId::current(),
            2,
            ActionValidationSpec::Discrete { n_actions: 2 },
            2 * size_of::<u32>(),
        )
        .expect("valid discrete validation cache");
        let caller = client.create_from_slice(u32::as_bytes(&[1, 0]));
        // SAFETY: `caller` was created from `Rt::client(&Dev::default())`, the runtime client for
        // the recorded device, and holds the two `u32` values the `[2]` shape records.
        let action = unsafe {
            Lease::try_from_handle(caller.clone(), vec![2], DeviceDType::U32, Dev::default())
        }
        .expect("typed discrete test action");
        let validated =
            super::validate_device_discrete_action_buffer(&action, &[2], &Dev::default(), &cache)
                .expect("an in-domain action validates");

        // SAFETY: `caller` holds the two `u32` values the launch overwrites.
        unsafe {
            overwrite_u32::launch(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(2),
                BufferArg::from_raw_parts(caller.clone(), 2),
                7,
            );
        }
        // A later validation, possibly from another thread whose stream the earlier step's queue
        // is not flushed against, writes its own copy and leaves the earlier one alone.
        // SAFETY: the handle was created from the runtime client for the recorded device and holds
        // the two `u32` values the `[2]` shape records.
        let next = unsafe {
            Lease::try_from_handle(
                client.create_from_slice(u32::as_bytes(&[0, 0])),
                vec![2],
                DeviceDType::U32,
                Dev::default(),
            )
        }
        .expect("typed discrete test action");
        let next_validated =
            super::validate_device_discrete_action_buffer(&next, &[2], &Dev::default(), &cache)
                .expect("an in-domain action validates");

        let read = |handle| u32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
        assert_eq!(read(caller), vec![7, 7], "the caller's buffer did change");
        assert_eq!(
            read(validated.into_handle()),
            vec![1, 0],
            "the stepped lease keeps exactly the validated values"
        );
        assert_eq!(read(next_validated.into_handle()), vec![0, 0]);
    }

    #[test]
    fn action_validation_cache_layout_is_checked_before_provider_work() {
        let discrete = ActionValidationSpec::Discrete { n_actions: 2 };
        assert_eq!(discrete.validate(4).expect("valid discrete layout"), 4);

        let continuous = ActionValidationSpec::Continuous {
            low: &[-1.0, -2.0],
            high: &[1.0, 2.0],
        };
        assert_eq!(continuous.validate(4).expect("valid continuous layout"), 8);
    }

    #[test]
    fn action_validation_cache_reuses_provider_storage_on_hot_calls() {
        let client = Rt::client(&Dev::default());
        let before = super::validation_provider_allocations();
        let cache = ActionValidationCache::try_new(
            &client,
            StreamId::current(),
            2,
            ActionValidationSpec::Continuous {
                low: &[-1.0, -2.0],
                high: &[1.0, 2.0],
            },
            2 * 2 * size_of::<u32>(),
        )
        .expect("valid validation cache");
        assert_eq!(
            super::validation_provider_allocations() - before,
            3,
            "one scratch plus immutable lower/upper buffers allocated at construction"
        );

        // SAFETY: the handle was created from the runtime client for the recorded device and holds
        // the four `f32` values the `[2, 2]` shape records.
        let action = unsafe {
            Lease::try_from_handle(
                client.create_from_slice(f32::as_bytes(&[0.0, 2.5, 0.0, 2.5])),
                vec![2, 2],
                DeviceDType::F32,
                Dev::default(),
            )
        }
        .expect("typed test action");
        let hot_before = super::validation_provider_allocations();
        assert!(
            super::validate_device_continuous_action_buffer(
                &action,
                &[2, 2],
                &Dev::default(),
                &cache,
            )
            .is_err()
        );
        assert_eq!(
            super::validation_provider_allocations(),
            hot_before + 1,
            "invalid hot validation reuses its scratch and allocates only its snapshot"
        );

        // SAFETY: as for the invalid action above, the handle holds the four `f32` values the
        // `[2, 2]` shape records, on the runtime client for the recorded device.
        let action = unsafe {
            Lease::try_from_handle(
                client.create_from_slice(f32::as_bytes(&[0.0, 1.5, 0.0, 1.5])),
                vec![2, 2],
                DeviceDType::F32,
                Dev::default(),
            )
        }
        .expect("typed valid test action");
        assert!(
            super::validate_device_continuous_action_buffer(
                &action,
                &[2, 2],
                &Dev::default(),
                &cache,
            )
            .is_ok()
        );
        assert_eq!(
            super::validation_provider_allocations(),
            hot_before + 2,
            "valid hot validation reuses its scratch and allocates only its snapshot"
        );

        let discrete_before = super::validation_provider_allocations();
        let discrete = ActionValidationCache::try_new(
            &client,
            StreamId::current(),
            2,
            ActionValidationSpec::Discrete { n_actions: 2 },
            2 * size_of::<u32>(),
        )
        .expect("valid discrete validation cache");
        assert_eq!(
            super::validation_provider_allocations() - discrete_before,
            1,
            "discrete construction allocates one reusable scratch buffer"
        );
        // SAFETY: the handle was created from the runtime client for the recorded device and holds
        // the two `u32` values the `[2]` shape records.
        let discrete_action = unsafe {
            Lease::try_from_handle(
                client.create_from_slice(u32::as_bytes(&[0, 2])),
                vec![2],
                DeviceDType::U32,
                Dev::default(),
            )
        }
        .expect("typed discrete test action");
        let discrete_hot_before = super::validation_provider_allocations();
        assert!(
            super::validate_device_discrete_action_buffer(
                &discrete_action,
                &[2],
                &Dev::default(),
                &discrete,
            )
            .is_err()
        );
        assert_eq!(
            super::validation_provider_allocations(),
            discrete_hot_before + 1,
            "discrete hot validation reuses its scratch and allocates only its snapshot"
        );
    }

    #[test]
    fn action_validation_cache_rejects_invalid_continuous_bounds_before_provider_work() {
        let invalid = ActionValidationSpec::Continuous {
            low: &[f32::NAN],
            high: &[1.0],
        };
        let error = invalid
            .validate(1)
            .expect_err("non-finite cache bounds must fail before allocation");
        assert!(error.to_string().contains("must be finite and ordered"));
    }

    #[test]
    fn resident_host_action_validation_rejects_bad_shapes_domains_and_values() {
        let error = super::validate_host_discrete_action_row(&[0, 2], 2, 2, "CartPole")
            .expect_err("out-of-domain discrete action must be rejected");
        assert!(error.to_string().contains("must be in [0, 2)"));

        let error = super::validate_host_discrete_action_row(&[0], 2, 2, "CartPole")
            .expect_err("short discrete action row must be rejected");
        assert!(error.to_string().contains("shape must be [2], got [1]"));

        let error = super::validate_host_continuous_action_row(
            &[f32::NAN],
            1,
            1,
            &[-1.0],
            &[1.0],
            "Pendulum",
        )
        .expect_err("non-finite continuous action must be rejected");
        assert!(error.to_string().contains("must be finite"));

        let error = super::validate_host_continuous_action_row(
            &[1.5],
            1,
            1,
            &[-1.0],
            &[1.0],
            "MountainCarContinuous",
        )
        .expect_err("out-of-domain continuous action must be rejected");
        assert!(error.to_string().contains("must be finite and in [-1, 1]"));
    }
}
