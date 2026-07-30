use crate::CliError;

#[cfg(not(feature = "envs"))]
pub(crate) fn native_envs_unavailable() -> CliError {
    CliError::unsupported(
        "native environments are not available; rebuild the CLI with the envs feature",
    )
}

#[cfg(all(feature = "envs", feature = "python"))]
pub(crate) fn python_envs_unavailable(env_id: &str) -> CliError {
    CliError::unsupported(format!(
        "Python/Gymnasium environment ID '{env_id}' is not available for this command in this CLI slice; use check or rollout, or use a native rs/... ID"
    ))
}

#[cfg(not(feature = "python"))]
pub(crate) fn python_envs_unavailable(env_id: &str) -> CliError {
    CliError::unsupported(format!(
        "Python/Gymnasium environment IDs like '{env_id}' require rebuilding the CLI with the python feature; use a native rs/... ID with the envs feature"
    ))
}
