//! Integration tests for native classic-control environments.
#![cfg(feature = "ndarray")]

// Integration suite for the native classic-control environments, split by owned
// contract (directory form keeps the single `classic_control` test binary).
//
// Seam map:
// - `support`            — shared Python-parity harness + assertion helpers (no tests)
// - `dynamics_traces`    — per-env dynamics golden traces + Python Gymnasium parity
// - `config_validation`  — construction-time config validation + step-input validation policy
// - `registry_policy`    — registry/spec/alias/time-limit/metadata policy
// - `checker_and_reset`  — strict checker, CheckedEnv forwarding, reset-options policy,
//                          erased-vs-concrete reset parity
// - `render_policy`      — render-mode + render-fps policy across scalar/vector/catalog
//                          surfaces
// - `catalog`            — catalog id/alias/descriptor/typed-factory/text-preview behavior
// - `rollout_recording`  — dataset-gated rollout recording smokes
// - `driven_termination` — scripted-policy solve smokes driving real resets to native
//                          terminal boundaries
// - `parameters`         — parameter ownership, reset-time and between-step doors, stickiness
// - `params_golden`      — byte golden of the classic-control parameter schemas and messages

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
