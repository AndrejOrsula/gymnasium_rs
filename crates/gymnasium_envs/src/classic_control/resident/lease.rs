//! PRIVATE device-lease owner for the resident area: minting typed [`CubeClWgpuBuffer`] leases
//! over producer-allocated handles, and validating host- and device-side actions (shape, dtype,
//! recorded device selector, and exact values) BEFORE any environment kernel launch — so an
//! action-validation `Err` always leaves resident state unmutated.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, GymnasiumError, GymnasiumResult};

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::host::{read_device_values, read_device_values_async};
use super::runtime::{catch_provider_panic, launch_dims, runtime_client, validate_buffer_bytes};

#[cfg(test)]
use core::cell::Cell;

#[cfg(test)]
thread_local! {
    static VALIDATION_PROVIDER_ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// Mint a typed lease over a handle a resident producer just allocated.
///
/// The ONE `unsafe` import point the resident environments share: each of them hands out its
/// observation / render / action-driven signals as typed [`CubeClWgpuBuffer`] leases, and this is
/// where the shape, dtype and device selector get attached.
///
/// # Safety
///
/// `handle` must have been allocated by `WgpuRuntime::client(device)`. Resident producers satisfy
/// this by construction — every handle they lease out comes from their own `ResidentCore::client()`,
/// whose selector IS the `device` they pass here. The byte extent against `shape`/`dtype` is the
/// only part checked (by `try_from_handle`).
pub(crate) unsafe fn resident_lease(
    handle: Handle,
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &WgpuDevice,
) -> GymnasiumResult<CubeClWgpuBuffer> {
    // SAFETY: forwarded to this function's own caller contract, discharged at each producer.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, device.clone()) }
}

/// Device-side action-validation resources selected once when a resident environment is built.
///
/// The checked action door still synchronizes the validity flags to the host, but it does not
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
    /// Validate the fixed action layout before the provider runtime is acquired.
    pub(super) fn validate(self, num_envs: usize) -> GymnasiumResult<usize> {
        match self {
            Self::Discrete { n_actions } => {
                let n_actions = u32::try_from(n_actions).map_err(|_| {
                    GymnasiumError::InvalidConfigError(format!(
                        "resident discrete action count {n_actions} exceeds the u32 action representation"
                    ))
                })?;
                if n_actions == 0 {
                    return Err(GymnasiumError::InvalidConfigError(
                        "resident discrete action count must be at least 1".to_string(),
                    ));
                }
                let elements = checked_action_elements(&[num_envs], "discrete action")?;
                validate_buffer_bytes(
                    elements,
                    core::mem::size_of::<u32>(),
                    "action validation scratch",
                )?;
                Ok(elements)
            }
            Self::Continuous { low, high } => {
                validate_continuous_bounds(low, high)?;
                let elements =
                    checked_action_elements(&[num_envs, low.len()], "continuous action")?;
                validate_buffer_bytes(
                    elements,
                    core::mem::size_of::<u32>(),
                    "action validation scratch",
                )?;
                validate_buffer_bytes(
                    low.len(),
                    core::mem::size_of::<f32>(),
                    "continuous action lower bounds",
                )?;
                validate_buffer_bytes(
                    high.len(),
                    core::mem::size_of::<f32>(),
                    "continuous action upper bounds",
                )?;
                Ok(elements)
            }
        }
    }
}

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
pub(crate) struct ActionValidationCache {
    invalid: Handle,
    elements: usize,
    kind: ActionValidationKind,
    provider_failed: Arc<AtomicBool>,
    #[cfg(test)]
    failure: Cell<Option<bool>>,
}

impl ActionValidationCache {
    /// Allocate the reusable invalid-flag scratch and, for continuous actions, the immutable
    /// bound buffers. Callers must run [`ActionValidationSpec::validate`] before entering this
    /// constructor so all configuration checks precede provider acquisition.
    pub(super) fn try_new(
        client: &ComputeClient<WgpuRuntime>,
        num_envs: usize,
        spec: ActionValidationSpec,
        invalid_bytes: usize,
    ) -> GymnasiumResult<Self> {
        let elements = spec.validate(num_envs)?;
        let invalid = validation_empty(client, invalid_bytes);
        let kind = match spec {
            ActionValidationSpec::Discrete { n_actions } => {
                ActionValidationKind::Discrete {
                    n_actions: u32::try_from(n_actions).map_err(|_| {
                        GymnasiumError::InvalidConfigError(format!(
                            "resident discrete action count {n_actions} exceeds the u32 action representation"
                        ))
                    })?,
                }
            }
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
            provider_failed: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            failure: Cell::new(None),
        })
    }

    /// Provider failure survives a cancelled caller because the read drain retains this latch.
    pub(super) fn provider_failed(&self) -> bool {
        self.provider_failed.load(Ordering::Acquire)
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
        self.provider_result(catch_provider_panic(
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
/// that construction performs the fixed allocation set and hot validation performs none.
fn validation_empty(client: &ComputeClient<WgpuRuntime>, bytes: usize) -> Handle {
    #[cfg(test)]
    VALIDATION_PROVIDER_ALLOCATIONS.with(|count| count.set(count.get() + 1));
    client.empty(bytes)
}

/// Upload one immutable validation buffer. Kept separate from the hot validator so its test-only
/// allocation counter can pin the construction-versus-validation boundary.
fn validation_upload(client: &ComputeClient<WgpuRuntime>, bytes: &[u8]) -> Handle {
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

/// Device-side validation kernels. `CubeClWgpuBuffer` deliberately carries metadata, not host
/// values, so the exact value check must inspect the provider buffer itself. Each invocation
/// writes a private flag slot; there is no shared atomic/racy accumulator.
#[cube(launch)]
fn validate_u32_action_values(action: &Array<u32>, invalid: &mut Array<u32>, n_actions: u32) {
    if ABSOLUTE_POS < action.len() {
        invalid[ABSOLUTE_POS] = select(action[ABSOLUTE_POS] < n_actions, 0u32, 1u32);
    }
}

#[cube(launch)]
fn validate_f32_action_values(
    action: &Array<f32>,
    low: &Array<f32>,
    high: &Array<f32>,
    invalid: &mut Array<u32>,
) {
    if ABSOLUTE_POS < action.len() {
        let dimension = ABSOLUTE_POS % low.len();
        let value = action[ABSOLUTE_POS];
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
/// The device selector check is necessarily metadata-only: CubeCL 0.10's raw `Handle` carries no
/// public runtime/device identity or allocation extent. A `CubeClWgpuBuffer` made through its
/// unsafe constructor must therefore still obey that constructor's provider-origin contract.
pub(crate) fn validate_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_dtype: DeviceDType,
    expected_device: &WgpuDevice,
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

/// Validate discrete values in a device-resident action without copying the action itself to the
/// host. A provider validation kernel writes per-element validity flags; only those flags are read
/// back, and the environment kernel is launched only after every flag is clear.
fn discrete_validation_inputs(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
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
    action_handle: Handle,
    invalid_handle: Handle,
    elements: usize,
    n_actions: u32,
    expected_device: &WgpuDevice,
) -> GymnasiumResult<ComputeClient<WgpuRuntime>> {
    catch_provider_panic("discrete action validation", || {
        let client = runtime_client(expected_device);
        let (cubes, dim) = launch_dims(elements as u32, 64);
        unsafe {
            validate_u32_action_values::launch::<WgpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(action_handle, elements),
                ArrayArg::from_raw_parts(invalid_handle.clone(), elements),
                n_actions,
            );
        }
        Ok(client)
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

pub(crate) fn validate_device_discrete_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
    cache: &ActionValidationCache,
) -> GymnasiumResult<()> {
    let (action_handle, invalid_handle, elements, n_actions) =
        discrete_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.provider_result(launch_discrete_validation(
        action_handle,
        invalid_handle.clone(),
        elements,
        n_actions,
        expected_device,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = cache.provider_result(read_device_values::<u32>(
        &client,
        invalid_handle,
        elements,
        "discrete action validation",
    ))?;
    interpret_discrete_validation(&invalid, n_actions)
}

/// Async counterpart to [`validate_device_discrete_action_buffer`]. Metadata and launch checks
/// are shared with the synchronous door; only the reusable flag readback is awaited.
pub(crate) async fn validate_device_discrete_action_buffer_async(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
    cache: &ActionValidationCache,
) -> GymnasiumResult<()> {
    let (action_handle, invalid_handle, elements, n_actions) =
        discrete_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.provider_result(launch_discrete_validation(
        action_handle,
        invalid_handle.clone(),
        elements,
        n_actions,
        expected_device,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = read_device_values_async::<u32>(
        &client,
        invalid_handle,
        elements,
        "discrete action validation",
        cache.provider_failed.clone(),
    )
    .await?;
    interpret_discrete_validation(&invalid, n_actions)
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

fn continuous_validation_inputs(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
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
    action_handle: Handle,
    invalid_handle: Handle,
    low_handle: Handle,
    high_handle: Handle,
    elements: usize,
    low_len: usize,
    expected_device: &WgpuDevice,
) -> GymnasiumResult<ComputeClient<WgpuRuntime>> {
    catch_provider_panic("continuous action validation", || {
        let client = runtime_client(expected_device);
        let (cubes, dim) = launch_dims(elements as u32, 64);
        unsafe {
            validate_f32_action_values::launch::<WgpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(action_handle, elements),
                ArrayArg::from_raw_parts(low_handle, low_len),
                ArrayArg::from_raw_parts(high_handle, low_len),
                ArrayArg::from_raw_parts(invalid_handle.clone(), elements),
            );
        }
        Ok(client)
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
pub(crate) fn validate_device_continuous_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
    cache: &ActionValidationCache,
) -> GymnasiumResult<()> {
    let (action_handle, invalid_handle, low_handle, high_handle, elements, low, high) =
        continuous_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.provider_result(launch_continuous_validation(
        action_handle,
        invalid_handle.clone(),
        low_handle,
        high_handle,
        elements,
        low.len(),
        expected_device,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = cache.provider_result(read_device_values::<u32>(
        &client,
        invalid_handle,
        elements,
        "continuous action validation",
    ))?;
    interpret_continuous_validation(&invalid, low, high)
}

/// Async counterpart to [`validate_device_continuous_action_buffer`]. Metadata, bounds, launch,
/// and flag interpretation all use the same private seams as the synchronous validator.
pub(crate) async fn validate_device_continuous_action_buffer_async(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    expected_device: &WgpuDevice,
    cache: &ActionValidationCache,
) -> GymnasiumResult<()> {
    let (action_handle, invalid_handle, low_handle, high_handle, elements, low, high) =
        continuous_validation_inputs(action, expected_shape, expected_device, cache)?;
    let client = cache.provider_result(launch_continuous_validation(
        action_handle,
        invalid_handle.clone(),
        low_handle,
        high_handle,
        elements,
        low.len(),
        expected_device,
    ))?;
    #[cfg(test)]
    cache.read_failure_hook()?;
    let invalid = read_device_values_async::<u32>(
        &client,
        invalid_handle,
        elements,
        "continuous action validation",
        cache.provider_failed.clone(),
    )
    .await?;
    interpret_continuous_validation(&invalid, low, high)
}

#[cfg(test)]
mod tests {
    use super::{
        ActionValidationCache, ActionValidationSpec, validate_device_continuous_action_buffer,
        validate_device_discrete_action_buffer, validate_host_continuous_action_row,
        validate_host_discrete_action_row, validation_provider_allocations,
    };
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
    use gymnasium_core::{CubeClWgpuBuffer, DeviceDType};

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
        let client = WgpuRuntime::client(&WgpuDevice::default());
        let before = validation_provider_allocations();
        let cache = ActionValidationCache::try_new(
            &client,
            2,
            ActionValidationSpec::Continuous {
                low: &[-1.0, -2.0],
                high: &[1.0, 2.0],
            },
            2 * 2 * core::mem::size_of::<u32>(),
        )
        .expect("valid validation cache");
        assert_eq!(
            validation_provider_allocations() - before,
            3,
            "one scratch plus immutable lower/upper buffers allocated at construction"
        );

        let action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                client.create_from_slice(f32::as_bytes(&[0.0, 2.5, 0.0, 2.5])),
                vec![2, 2],
                DeviceDType::F32,
                WgpuDevice::default(),
            )
        }
        .expect("typed test action");
        let hot_before = validation_provider_allocations();
        assert!(
            validate_device_continuous_action_buffer(
                &action,
                &[2, 2],
                &WgpuDevice::default(),
                &cache,
            )
            .is_err()
        );
        assert_eq!(
            validation_provider_allocations(),
            hot_before,
            "invalid hot validation reuses all provider buffers"
        );

        let action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                client.create_from_slice(f32::as_bytes(&[0.0, 1.5, 0.0, 1.5])),
                vec![2, 2],
                DeviceDType::F32,
                WgpuDevice::default(),
            )
        }
        .expect("typed valid test action");
        assert!(
            validate_device_continuous_action_buffer(
                &action,
                &[2, 2],
                &WgpuDevice::default(),
                &cache,
            )
            .is_ok()
        );
        assert_eq!(
            validation_provider_allocations(),
            hot_before,
            "valid hot validation reuses all provider buffers"
        );

        let discrete_before = validation_provider_allocations();
        let discrete = ActionValidationCache::try_new(
            &client,
            2,
            ActionValidationSpec::Discrete { n_actions: 2 },
            2 * core::mem::size_of::<u32>(),
        )
        .expect("valid discrete validation cache");
        assert_eq!(
            validation_provider_allocations() - discrete_before,
            1,
            "discrete construction allocates one reusable scratch buffer"
        );
        let discrete_action = unsafe {
            CubeClWgpuBuffer::try_from_handle(
                client.create_from_slice(u32::as_bytes(&[0, 2])),
                vec![2],
                DeviceDType::U32,
                WgpuDevice::default(),
            )
        }
        .expect("typed discrete test action");
        let discrete_hot_before = validation_provider_allocations();
        assert!(
            validate_device_discrete_action_buffer(
                &discrete_action,
                &[2],
                &WgpuDevice::default(),
                &discrete,
            )
            .is_err()
        );
        assert_eq!(
            validation_provider_allocations(),
            discrete_hot_before,
            "discrete hot validation reuses its scratch buffer"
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
        let error = validate_host_discrete_action_row(&[0, 2], 2, 2, "CartPole")
            .expect_err("out-of-domain discrete action must be rejected");
        assert!(error.to_string().contains("must be in [0, 2)"));

        let error = validate_host_discrete_action_row(&[0], 2, 2, "CartPole")
            .expect_err("short discrete action row must be rejected");
        assert!(error.to_string().contains("shape must be [2], got [1]"));

        let error =
            validate_host_continuous_action_row(&[f32::NAN], 1, 1, &[-1.0], &[1.0], "Pendulum")
                .expect_err("non-finite continuous action must be rejected");
        assert!(error.to_string().contains("must be finite"));

        let error = validate_host_continuous_action_row(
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
