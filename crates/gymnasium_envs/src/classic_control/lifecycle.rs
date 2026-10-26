//! Shared lifecycle messages for host classic-control environments.

use gymnasium_core::GymnasiumError;

/// The lifecycle error `step` raises before the first reset.
pub(crate) fn step_before_reset(env_name: &str) -> GymnasiumError {
    GymnasiumError::EnvLifecycleError(format!("{env_name} step called before reset"))
}

/// The lifecycle error a scene or image render raises before the first reset.
pub(crate) fn scene_before_reset(env_name: &str) -> GymnasiumError {
    GymnasiumError::EnvLifecycleError(format!(
        "{env_name} scene render requires reset before render"
    ))
}

/// The text frame a text render produces before the first reset.
pub(crate) fn needs_reset_text(env_name: &str) -> String {
    format!("{env_name} <needs reset>")
}
