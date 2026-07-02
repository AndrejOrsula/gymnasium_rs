//! Classic-control environments with Gymnasium-compatible physics.

pub mod acrobot;
pub mod cart_pole;
#[cfg(feature = "cubecl-cpu")]
pub mod cart_pole_cubecl;
pub mod mountain_car;
pub mod pendulum;

pub use acrobot::{
    register as register_acrobot, AcrobotConfig, AcrobotEnv, AcrobotState, ACROBOT_ID,
    ACROBOT_MAX_EPISODE_STEPS,
};
pub use cart_pole::{
    register as register_cart_pole, CartPoleConfig, CartPoleEnv, CartPoleState, CART_POLE_ID,
    CART_POLE_MAX_EPISODE_STEPS,
};
pub use mountain_car::{
    register as register_mountain_car, MountainCarConfig, MountainCarEnv, MountainCarState,
    MOUNTAIN_CAR_ID, MOUNTAIN_CAR_MAX_EPISODE_STEPS,
};
pub use pendulum::{
    register as register_pendulum, PendulumConfig, PendulumEnv, PendulumState, PENDULUM_ID,
    PENDULUM_MAX_EPISODE_STEPS,
};

pub type Observation = ndarray::Array<f32, ndarray::IxDyn>;
pub type DiscreteAction = ndarray::Array<usize, ndarray::IxDyn>;
/// Action tensor for continuous-control envs (e.g. Pendulum's 1-dim torque).
pub type ContinuousAction = ndarray::Array<f32, ndarray::IxDyn>;

pub fn register_all(
    registry: &mut gymnasium_core::Registry,
) -> gymnasium_core::GymnasiumResult<()> {
    register_acrobot(registry)?;
    register_cart_pole(registry)?;
    register_mountain_car(registry)?;
    register_pendulum(registry)?;
    Ok(())
}

pub(crate) fn observation(
    values: impl IntoIterator<Item = f64>,
) -> gymnasium_core::GymnasiumResult<Observation> {
    let values = values
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    gymnasium_core::backend::TensorLike::from_shape_vec(&[values.len()], values)
}

pub(crate) fn discrete_action(action: usize) -> gymnasium_core::GymnasiumResult<DiscreteAction> {
    gymnasium_core::backend::TensorLike::from_shape_vec(&[1], vec![action])
}

pub(crate) fn extract_discrete_action(
    action_space: &gymnasium_core::space::DiscreteSpace,
    action: &DiscreteAction,
    env_name: &str,
) -> gymnasium_core::GymnasiumResult<usize> {
    use gymnasium_core::Space;

    if let Some(issue) = action_space.check(action).issue() {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action rejected by action_space: {issue}",
        )));
    }

    let Some(values) = action.as_slice_memory_order() else {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must be contiguous",
        )));
    };

    Ok(values[0])
}

pub(crate) fn continuous_action(value: f32) -> gymnasium_core::GymnasiumResult<ContinuousAction> {
    gymnasium_core::backend::TensorLike::from_shape_vec(&[1], vec![value])
}

/// Extract the scalar from a 1-dim continuous action. Unlike the discrete
/// counterpart this validates only shape and contiguity, NOT bounds: Gymnasium
/// continuous envs clip out-of-bounds actions instead of rejecting them, and
/// the env's `step` mirrors that.
pub(crate) fn extract_continuous_action(
    action: &ContinuousAction,
    env_name: &str,
) -> gymnasium_core::GymnasiumResult<f32> {
    if action.shape() != [1] {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must have shape [1], got {:?}",
            action.shape(),
        )));
    }

    let Some(values) = action.as_slice_memory_order() else {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must be contiguous",
        )));
    };

    Ok(values[0])
}
