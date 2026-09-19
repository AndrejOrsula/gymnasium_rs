//! `check_vector_env` acceptance plus the `VectorResetReturn`/`VectorStepReturn` validator: malformed lengths, payloads, shapes, and per-autoreset-mode mask rules.

use gymnasium_core::{
    check_vector_env, CheckOptions, EnvCheckMode, GymnasiumError, VectorAutoResetMode, VectorEnv,
    VectorResetOptions,
};
use ndarray::{Array, IxDyn};

use crate::{actions, sync_env, NativeCounterVectorEnv};

#[test]
fn check_vector_env_accepts_sync_and_native_implementations() {
    let mut sync = sync_env(10, VectorAutoResetMode::NextStep);
    let sync_report = check_vector_env(&mut sync, CheckOptions::strict().with_seed(13)).unwrap();
    assert!(sync_report.is_ok());

    let mut native = NativeCounterVectorEnv::new(3, 10, VectorAutoResetMode::SameStep).unwrap();
    let native_report =
        check_vector_env(&mut native, CheckOptions::strict().with_seed(21)).unwrap();
    assert!(native_report.is_ok());
}

#[test]
fn vector_return_validator_rejects_malformed_lengths_payloads_and_shapes() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    let mut reset = env.reset(VectorResetOptions::new()).unwrap();
    reset.reset_mask = vec![false, false];
    assert!(reset.validate_for(&env).is_ok());
    reset.observations = Array::from_shape_vec(IxDyn(&[1, 2]), vec![0.0, 0.0]).unwrap();
    assert!(reset.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.rewards.pop();
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.final_observations = Some(step.observations.clone());
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.observations = Array::from_shape_vec(IxDyn(&[1, 2]), vec![0.0, 0.0]).unwrap();
    assert!(step.validate_for(&env).is_err());

    let mut same_step = sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut terminal = same_step.step(actions(&[0, 1])).unwrap();
    terminal.final_observations = None;
    assert!(terminal.validate_for(&same_step).is_err());
}

#[test]
fn vector_return_validator_enforces_each_autoreset_mode() {
    let mut disabled = sync_env(10, VectorAutoResetMode::Disabled);
    disabled.reset(VectorResetOptions::new()).unwrap();
    let mut disabled_step = disabled.step(actions(&[0, 1])).unwrap();
    disabled_step.auto_reset_mask[0] = true;
    assert!(disabled_step.validate_for(&disabled).is_err());

    let mut next_step = sync_env(1, VectorAutoResetMode::NextStep);
    next_step.reset(VectorResetOptions::new()).unwrap();
    let mut next_terminal = next_step.step(actions(&[0, 1])).unwrap();
    next_terminal.auto_reset_mask[0] = true;
    assert!(next_terminal.validate_for(&next_step).is_err());

    let mut same_step = sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut same_terminal = same_step.step(actions(&[0, 1])).unwrap();
    same_terminal.auto_reset_mask[0] = false;
    assert!(same_terminal.validate_for(&same_step).is_err());
}

#[test]
fn worker_steps_rejects_oversized_expected_width_before_reserving() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let step = env.step(actions(&[0, 1])).unwrap();

    let error = step
        .worker_steps(usize::MAX)
        .expect_err("a mismatched width must be rejected before allocation");
    assert!(matches!(
        error,
        GymnasiumError::ValueError(message)
            if message == format!("rewards must have {} worker entries, got 2", usize::MAX)
    ));
}

#[test]
fn checker_reports_lifecycle_issues_in_warning_mode() {
    let mut env = NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::NextStep).unwrap();
    let report = check_vector_env(&mut env, CheckOptions::warning().with_seed(55)).unwrap();
    assert_eq!(report.issues().len(), 0);
    assert_eq!(CheckOptions::warning().mode, EnvCheckMode::Warn);
}
