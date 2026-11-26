//! Integration tests for native classic-control environments.
#![cfg(feature = "ndarray")]

// Directory modules keep the suite in one `classic_control` test binary.
// Tests cover dynamics, configuration, registry, reset, rendering, catalog, recording,
// termination, and parameter behavior.

mod parameters;
mod params_golden;
mod randomization;
mod support;
mod visual;

mod catalog;
mod checker_and_reset;
mod config_validation;
mod driven_termination;
mod dynamics_traces;
mod registry_policy;
mod render_policy;
mod rollout_recording;
