//! Feature availability for the CLI's commands.
//!
//! Each command entry point here either forwards to the module that implements it or, in a build
//! without the owning feature, reports which feature is missing. The two halves of each pair sit
//! together so one place answers what a slim build can do and how it explains what it cannot.

use gymnasium::RenderMode;

use crate::args::{OptionArgs, ParamArgs};
#[cfg(feature = "envs")]
use crate::native_env;
#[cfg(feature = "python")]
use crate::python_env;
#[cfg(all(feature = "envs", feature = "ratatui"))]
use crate::view as view_command;
#[cfg(all(feature = "dataset", feature = "ratatui"))]
use crate::watch as watch_command;
use crate::{CliError, CliResult, ViewRequest, WatchRequest};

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

#[cfg(all(feature = "dataset", feature = "ratatui"))]
pub(crate) fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    watch_command::watch(request)
}

#[cfg(not(all(feature = "dataset", feature = "ratatui")))]
pub(crate) fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    let mut missing = Vec::new();
    #[cfg(not(feature = "dataset"))]
    missing.push("dataset");
    #[cfg(not(feature = "ratatui"))]
    missing.push("ratatui");
    Err(CliError::unsupported(format!(
        "offline watch for '{}' requires rebuilding the CLI with the missing {} feature(s)",
        request.path.display(),
        missing.join(" and ")
    )))
}

#[cfg(feature = "envs")]
pub(crate) fn list_envs(aliases: bool, schemas: bool) -> CliResult<()> {
    native_env::list_envs(aliases, schemas)
}

#[cfg(not(feature = "envs"))]
pub(crate) fn list_envs(_aliases: bool, _schemas: bool) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
pub(crate) fn print_params(env_id: &str, all: bool, options: &OptionArgs) -> CliResult<()> {
    native_env::print_params(env_id, all, options)
}

#[cfg(not(feature = "envs"))]
pub(crate) fn print_params(_env_id: &str, _all: bool, _options: &OptionArgs) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
pub(crate) fn check_native_env(
    env_id: &str,
    seed: u64,
    strict: bool,
    args: &ParamArgs,
) -> CliResult<()> {
    native_env::check_env(env_id, seed, strict, args)
}

#[cfg(not(feature = "envs"))]
pub(crate) fn check_native_env(
    _env_id: &str,
    _seed: u64,
    _strict: bool,
    _args: &ParamArgs,
) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "python")]
pub(crate) fn check_python_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    python_env::check_env(env_id, seed, strict)
}

#[cfg(not(feature = "python"))]
pub(crate) fn check_python_env(env_id: &str, _seed: u64, _strict: bool) -> CliResult<()> {
    Err(python_envs_unavailable(env_id))
}

#[cfg(feature = "envs")]
pub(crate) fn rollout_native(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    args: &ParamArgs,
) -> CliResult<()> {
    native_env::rollout(env_id, steps, seed, render_mode, args)
}

#[cfg(not(feature = "envs"))]
pub(crate) fn rollout_native(
    _env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
    _args: &ParamArgs,
) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "python")]
pub(crate) fn rollout_python(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
) -> CliResult<()> {
    python_env::rollout(env_id, steps, seed, render_mode)
}

#[cfg(not(feature = "python"))]
pub(crate) fn rollout_python(
    env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
) -> CliResult<()> {
    Err(python_envs_unavailable(env_id))
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
pub(crate) fn view(request: ViewRequest<'_>) -> CliResult<()> {
    view_command::view(request)
}

#[cfg(not(all(feature = "envs", feature = "ratatui")))]
pub(crate) fn view(request: ViewRequest<'_>) -> CliResult<()> {
    let ViewRequest {
        env_id,
        interactive,
        ..
    } = request;
    let mode = if interactive {
        "interactive terminal viewing"
    } else {
        "headless terminal rendering"
    };
    let mut missing = Vec::new();
    #[cfg(not(feature = "envs"))]
    missing.push("envs");
    #[cfg(not(feature = "ratatui"))]
    missing.push("ratatui");
    Err(CliError::unsupported(format!(
        "{mode} for '{env_id}' requires rebuilding the CLI with the missing {} feature(s)",
        missing.join(" and ")
    )))
}
