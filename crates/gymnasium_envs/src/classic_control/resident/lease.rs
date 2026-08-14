//! PRIVATE device-lease owner for the resident area: minting typed [`CubeClWgpuBuffer`] leases
//! over producer-allocated handles, and validating host- and device-side actions (shape, dtype,
//! recorded device selector, and exact values) BEFORE any environment kernel launch — so an
//! action-validation `Err` always leaves resident state unmutated.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{CubeClWgpuBuffer, DeviceDType, GymnasiumError, GymnasiumResult};

use super::host::read_device_values;
use super::runtime::{catch_provider_panic, launch_dims, runtime_client, validate_buffer_bytes};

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
pub(crate) fn validate_device_discrete_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    n_actions: usize,
    expected_device: &WgpuDevice,
) -> GymnasiumResult<()> {
    validate_action_buffer(action, expected_shape, DeviceDType::U32, expected_device)?;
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
    let elements = checked_action_elements(expected_shape, "discrete action")?;
    let invalid_bytes = validate_buffer_bytes(
        elements,
        core::mem::size_of::<u32>(),
        "discrete action validation",
    )?;
    let action_handle = action.clone_handle();
    catch_provider_panic("discrete action validation", || {
        let client = runtime_client(expected_device);
        let invalid = client.empty(invalid_bytes);
        let (cubes, dim) = launch_dims(elements as u32, 64);
        unsafe {
            validate_u32_action_values::launch::<WgpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(action_handle, elements),
                ArrayArg::from_raw_parts(invalid.clone(), elements),
                n_actions,
            );
        }
        let invalid =
            read_device_values::<u32>(&client, invalid, elements, "discrete action validation")?;
        if let Some(flat_index) = invalid.iter().position(|&flag| flag != 0) {
            return Err(GymnasiumError::SpaceError(format!(
                "resident device discrete action at flat index {flat_index} is outside [0, {n_actions})"
            )));
        }
        Ok(())
    })
}

/// Validate continuous values in a device-resident action without copying the action itself to
/// the host. Exact f32 comparisons, including NaN/infinity rejection, run in the provider kernel;
/// only per-element validity flags are read back.
pub(crate) fn validate_device_continuous_action_buffer(
    action: &CubeClWgpuBuffer,
    expected_shape: &[usize],
    low: &[f32],
    high: &[f32],
    expected_device: &WgpuDevice,
) -> GymnasiumResult<()> {
    validate_action_buffer(action, expected_shape, DeviceDType::F32, expected_device)?;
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
    if expected_shape.last().copied() != Some(low.len()) {
        return Err(GymnasiumError::ValueError(format!(
            "resident continuous action shape {expected_shape:?} does not match {} action bounds",
            low.len()
        )));
    }
    let elements = checked_action_elements(expected_shape, "continuous action")?;
    let invalid_bytes = validate_buffer_bytes(
        elements,
        core::mem::size_of::<u32>(),
        "continuous action validation",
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
    let action_handle = action.clone_handle();
    catch_provider_panic("continuous action validation", || {
        let client = runtime_client(expected_device);
        let low_handle = client.create_from_slice(f32::as_bytes(low));
        let high_handle = client.create_from_slice(f32::as_bytes(high));
        let invalid = client.empty(invalid_bytes);
        let (cubes, dim) = launch_dims(elements as u32, 64);
        unsafe {
            validate_f32_action_values::launch::<WgpuRuntime>(
                &client,
                cubes,
                dim,
                ArrayArg::from_raw_parts(action_handle, elements),
                ArrayArg::from_raw_parts(low_handle, low.len()),
                ArrayArg::from_raw_parts(high_handle, high.len()),
                ArrayArg::from_raw_parts(invalid.clone(), elements),
            );
        }
        let invalid =
            read_device_values::<u32>(&client, invalid, elements, "continuous action validation")?;
        if let Some(flat_index) = invalid.iter().position(|&flag| flag != 0) {
            let dimension = flat_index % low.len();
            return Err(GymnasiumError::SpaceError(format!(
                "resident device continuous action at flat index {flat_index} is not finite or is outside [{}, {}] for dimension {dimension}",
                low[dimension], high[dimension]
            )));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::{validate_host_continuous_action_row, validate_host_discrete_action_row};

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
