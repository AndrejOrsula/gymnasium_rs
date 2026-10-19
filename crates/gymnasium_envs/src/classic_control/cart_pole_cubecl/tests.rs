//! Host-state CartPole provider-boundary tests: malformed, panicking and erroring physics
//! providers, and the post-commit poisoning of the host orchestration.

use super::{CartPoleConfig, CartPoleCubeVectorEnv, CartPolePhysics, Observation};
use crate::classic_control::cart_pole::CartPoleState;
use crate::classic_control::cart_pole_cubecl::CartPolePhysicsOutput;
use crate::classic_control::cart_pole_params::CartPoleParams;
use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, VectorAutoResetMode, VectorEnv,
    VectorResetOptions,
    space::{BoxBounds, Space},
    split_batched_tensor,
};
use std::sync::atomic::{AtomicUsize, Ordering};

struct ShortPhysics;

impl CartPolePhysics for ShortPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        _in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        (vec![0.0], vec![0.0, 0.0], vec![0.0, 0.0], vec![0.0, 0.0])
    }
}

struct LongPhysics;

impl CartPolePhysics for LongPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        _in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        (
            vec![0.0, 0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
            vec![0.0, 0.0],
        )
    }
}

struct EchoPhysics;

impl CartPolePhysics for EchoPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        in_x_dot: &[f64],
        in_theta: &[f64],
        in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        (
            in_x.to_vec(),
            in_x_dot.to_vec(),
            in_theta.to_vec(),
            in_theta_dot.to_vec(),
        )
    }
}

struct TerminatingPhysics;

impl CartPolePhysics for TerminatingPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        (
            in_x.iter()
                .enumerate()
                .map(|(lane, _)| if lane == 0 { 3.0 } else { 0.25 })
                .collect(),
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
        )
    }
}

static PANIC_PROVIDER_CALLS: AtomicUsize = AtomicUsize::new(0);
static ERROR_PROVIDER_CALLS: AtomicUsize = AtomicUsize::new(0);

struct PanickingPhysics;

impl CartPolePhysics for PanickingPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        _in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        PANIC_PROVIDER_CALLS.fetch_add(1, Ordering::SeqCst);
        panic!("custom CartPole physics provider panic")
    }
}

struct DirectPanickingPhysics;

impl CartPolePhysics for DirectPanickingPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        _in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        panic!("direct custom CartPole physics provider panic")
    }
}

/// Terminates lane 0 at the first step and overflows any lane stepped from beyond the track.
struct TerminalOverflowPhysics;

impl CartPolePhysics for TerminalOverflowPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let beyond = |lane: usize| in_x[lane].abs() > 2.4;
        (
            (0..in_x.len())
                .map(|lane| if lane == 0 { 3.0 } else { 0.25 })
                .collect(),
            (0..in_x.len())
                .map(|lane| if beyond(lane) { 1e39 } else { 0.0 })
                .collect(),
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
        )
    }
}

struct ErrorPhysics;

impl CartPolePhysics for ErrorPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        (
            in_x.to_vec(),
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
        )
    }

    fn try_step(
        &self,
        _in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> gymnasium_core::GymnasiumResult<CartPolePhysicsOutput> {
        ERROR_PROVIDER_CALLS.fetch_add(1, Ordering::SeqCst);
        Err(GymnasiumError::DependencyError(
            "custom CartPole physics provider error".to_string(),
        ))
    }
}

struct NonFinitePhysics;

impl CartPolePhysics for NonFinitePhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let mut x = in_x.to_vec();
        x[0] = f64::NAN;
        (
            x,
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
        )
    }
}

struct OverflowingPhysics;

impl CartPolePhysics for OverflowingPhysics {
    fn new() -> Self {
        Self
    }

    fn step(
        &self,
        in_x: &[f64],
        _in_x_dot: &[f64],
        _in_theta: &[f64],
        _in_theta_dot: &[f64],
        _in_action: &[u32],
    ) -> CartPolePhysicsOutput {
        let mut x_dot = vec![0.0; in_x.len()];
        x_dot[1] = 1e39;
        (
            in_x.to_vec(),
            x_dot,
            vec![0.0; in_x.len()],
            vec![0.0; in_x.len()],
        )
    }
}

fn action() -> crate::classic_control::DiscreteAction {
    action_for(2)
}

fn action_for(num_envs: usize) -> crate::classic_control::DiscreteAction {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[num_envs, 1]), vec![0usize; num_envs])
        .expect("valid test action")
}

fn expected_observation_bounds(params: &CartPoleParams) -> BoxBounds<f32> {
    BoxBounds::Independent(vec![
        (
            -(params.x_threshold * 2.0) as f32,
            (params.x_threshold * 2.0) as f32,
        ),
        (f32::NEG_INFINITY, f32::INFINITY),
        (
            -(params.theta_threshold_radians * 2.0) as f32,
            (params.theta_threshold_radians * 2.0) as f32,
        ),
        (f32::NEG_INFINITY, f32::INFINITY),
    ])
}

#[test]
fn host_cartpole_observation_spaces_follow_construction_thresholds() {
    let default_cfg = CartPoleConfig::default();
    let default_expected = expected_observation_bounds(&default_cfg.params);
    let default_env =
        CartPoleCubeVectorEnv::<EchoPhysics>::new(default_cfg, 2, VectorAutoResetMode::Disabled)
            .expect("valid default host CartPole environment");
    assert_eq!(
        default_env.observation_space().bounds(),
        &default_expected,
        "default worker bounds must retain scalar CartPole parity"
    );
    assert_eq!(
        default_env
            .batched_observation_space()
            .single_space()
            .bounds(),
        &default_expected,
        "default batched space must reuse worker bounds"
    );

    let params = CartPoleParams {
        x_threshold: 3.0,
        theta_threshold_radians: 0.5,
        ..CartPoleParams::default()
    };
    let cfg = CartPoleConfig {
        initial_state: Some(CartPoleState::new(5.0, 0.0, 0.8, 0.0)),
        params,
        ..CartPoleConfig::default()
    };
    let expected = expected_observation_bounds(&cfg.params);
    let mut env = CartPoleCubeVectorEnv::<EchoPhysics>::new(cfg, 2, VectorAutoResetMode::Disabled)
        .expect("valid custom-threshold host CartPole environment");
    assert_eq!(env.observation_space().bounds(), &expected);
    assert_eq!(
        env.batched_observation_space().single_space().bounds(),
        &expected,
        "custom batched space must reuse custom worker bounds"
    );

    let reset = env
        .reset(VectorResetOptions::default())
        .expect("custom initial state must reset");
    let worker_observations =
        split_batched_tensor::<f32, Observation>(&reset.observations, 2, &[4])
            .expect("custom reset must produce worker observations");
    assert!(
        env.observation_space().contains(&worker_observations[0]),
        "custom reset worker observation must fit worker bounds"
    );
    assert!(
        env.batched_observation_space()
            .contains(&reset.observations),
        "custom reset observation must fit both worker and batched bounds"
    );
}

fn assert_malformed_output_is_provider_unknown<P: CartPolePhysics>() {
    let mut env = CartPoleCubeVectorEnv::<P>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid malformed-output test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid malformed-output test reset");
    let before = env.states.clone();

    let Err(error) = env.step(action()) else {
        panic!("malformed provider output unexpectedly returned a step")
    };
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            source,
        } => assert!(
            source
                .to_string()
                .contains("CartPole physics provider returned output lengths"),
            "unexpected error: {source}"
        ),
        other => panic!("malformed output must be typed as provider-unknown: {other:?}"),
    }
    assert_eq!(
        env.states, before,
        "malformed output must not commit host state"
    );
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);

    let Err(retry) = env.step(action()) else {
        panic!("provider-unknown host env unexpectedly retried")
    };
    assert!(matches!(
        retry,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    env.close().expect("close remains available for cleanup");
}

#[test]
fn malformed_short_and_long_provider_outputs_are_typed_before_indexing() {
    assert_malformed_output_is_provider_unknown::<ShortPhysics>();
    assert_malformed_output_is_provider_unknown::<LongPhysics>();
}

#[test]
fn non_finite_provider_output_is_typed_before_state_commit() {
    let mut env = CartPoleCubeVectorEnv::<NonFinitePhysics>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid non-finite-output test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid non-finite-output test reset");
    let before = env.states.clone();

    let Err(error) = env.step(action()) else {
        panic!("non-finite provider output unexpectedly returned a step")
    };
    assert!(matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    assert!(error.to_string().contains("non-finite x[0]"));
    assert_eq!(env.states, before);
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
}

/// A finite f64 output beyond the f32 range is refused before commit rather than published
/// as an infinite observation, as the scalar env refuses it.
#[test]
fn provider_output_beyond_the_f32_range_is_typed_before_state_commit() {
    let mut env = CartPoleCubeVectorEnv::<OverflowingPhysics>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid overflow-output test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid overflow-output test reset");
    let before = env.states.clone();

    let Err(error) = env.step(action()) else {
        panic!("an infinite observation was published")
    };
    assert!(
        error.to_string().contains("x_dot[1] outside the f32"),
        "{error}"
    );
    assert_eq!(env.states, before);
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
}

#[test]
fn default_try_step_contains_legacy_provider_panic_without_cpu_jit() {
    let result = std::panic::catch_unwind(|| {
        DirectPanickingPhysics.try_step(&[0.0], &[0.0], &[0.0], &[0.0], &[0])
    })
    .expect("default try_step must contain a recoverable provider panic");
    let error = result.expect_err("panicking provider must return a typed error");
    assert!(
        error.to_string().contains("CartPole physics step panicked"),
        "unexpected direct provider panic error: {error}"
    );
}

#[test]
fn host_cartpole_step_reuses_all_input_scratch_vectors() {
    let mut env = CartPoleCubeVectorEnv::<EchoPhysics>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid test reset");
    let before = [
        env.in_x.as_ptr() as usize,
        env.in_x_dot.as_ptr() as usize,
        env.in_theta.as_ptr() as usize,
        env.in_theta_dot.as_ptr() as usize,
        env.in_action.as_ptr() as usize,
    ];
    env.step(action()).expect("valid test step");
    let after_first = [
        env.in_x.as_ptr() as usize,
        env.in_x_dot.as_ptr() as usize,
        env.in_theta.as_ptr() as usize,
        env.in_theta_dot.as_ptr() as usize,
        env.in_action.as_ptr() as usize,
    ];
    env.step(action()).expect("valid second test step");
    let after_second = [
        env.in_x.as_ptr() as usize,
        env.in_x_dot.as_ptr() as usize,
        env.in_theta.as_ptr() as usize,
        env.in_theta_dot.as_ptr() as usize,
        env.in_action.as_ptr() as usize,
    ];
    assert_eq!(before, after_first);
    assert_eq!(after_first, after_second);
}

/// The lane-major batch the host env writes directly is byte-identical to stacking one scalar
/// observation per lane, including narrowing that rounds, flushes to a subnormal or overflows.
#[test]
fn flat_observation_batch_matches_stacked_scalar_observations() {
    type HostEnv = CartPoleCubeVectorEnv<EchoPhysics>;
    let states = [
        CartPoleState::new(0.1, -0.2, 0.3, -0.4),
        CartPoleState::new(1e-40, -1e39, f64::MIN_POSITIVE, 2.4),
        CartPoleState::new(-0.0, 0.0, 0.209_439_510_239_319_5, 1.0 / 3.0),
    ];
    let rows = states
        .iter()
        .flat_map(|state| HostEnv::obs_row(*state))
        .collect::<Vec<_>>();
    let flat = HostEnv::obs_batch(states.len(), rows).expect("flat observation batch");
    let singles = states
        .iter()
        .map(|state| {
            crate::classic_control::observation([
                state.x,
                state.x_dot,
                state.theta,
                state.theta_dot,
            ])
        })
        .collect::<Result<Vec<_>, _>>()
        .expect("scalar observations");
    let stacked = gymnasium_core::batch_tensors::<f32, Observation>(singles.iter())
        .expect("stacked scalar observations");
    let bits = |tensor: &Observation| {
        tensor
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(flat.shape(), stacked.shape());
    assert_eq!(bits(&flat), bits(&stacked));
}

#[test]
fn same_step_final_observation_keeps_terminal_row_without_nonterminal_clones() {
    let cfg = CartPoleConfig {
        initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
        ..CartPoleConfig::default()
    };
    let mut env =
        CartPoleCubeVectorEnv::<TerminatingPhysics>::new(cfg, 2, VectorAutoResetMode::SameStep)
            .expect("valid same-step test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid same-step test reset");
    let actions = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![0usize, 0])
        .expect("valid same-step test action");

    let step = env.step(actions).expect("terminating test step");
    assert_eq!(step.auto_reset_mask, vec![true, false]);
    assert_eq!(step.final_observation_mask, vec![true, false]);
    assert_eq!(
        step.observations
            .as_slice()
            .expect("batched observation must be contiguous"),
        &[0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        step.final_observations
            .as_ref()
            .expect("terminal row must be retained")
            .as_slice()
            .expect("batched final observation must be contiguous"),
        &[3.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0]
    );
}

#[test]
fn host_cartpole_contains_custom_physics_panic_before_state_commit() {
    PANIC_PROVIDER_CALLS.store(0, Ordering::SeqCst);
    let mut env = CartPoleCubeVectorEnv::<PanickingPhysics>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid panic-provider test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid panic-provider test reset");
    let before = env.states.clone();

    let Err(error) = env.step(action()) else {
        panic!("provider panic unexpectedly returned a step")
    };
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        } => {}
        other => panic!("unexpected panic-provider disposition: {other:?}"),
    }
    assert_eq!(
        env.states, before,
        "provider panic must not commit host state"
    );
    assert_eq!(
        env.disposition(),
        MutationDisposition::ProviderUnknown,
        "provider panic must stick to the host health owner"
    );

    let Err(second_step) = env.step(action()) else {
        panic!("provider-unknown host env unexpectedly stepped")
    };
    assert!(matches!(
        second_step,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    let Err(reset) = env.reset(VectorResetOptions::default()) else {
        panic!("provider-unknown host env unexpectedly reset")
    };
    assert!(matches!(
        reset,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    assert_eq!(
        PANIC_PROVIDER_CALLS.load(Ordering::SeqCst),
        1,
        "sticky gating must avoid retrying an opaque provider"
    );
    env.close().expect("close remains available for cleanup");
    assert_eq!(env.disposition(), MutationDisposition::Closed);
}

#[test]
fn host_cartpole_classifies_custom_physics_error_as_provider_unknown() {
    ERROR_PROVIDER_CALLS.store(0, Ordering::SeqCst);
    let mut env = CartPoleCubeVectorEnv::<ErrorPhysics>::new(
        CartPoleConfig::default(),
        2,
        VectorAutoResetMode::Disabled,
    )
    .expect("valid error-provider test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid error-provider test reset");
    let before = env.states.clone();

    let Err(error) = env.step(action()) else {
        panic!("provider error unexpectedly returned a step")
    };
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        } => {}
        other => panic!("unexpected provider-error disposition: {other:?}"),
    }
    assert_eq!(
        env.states, before,
        "provider error must not commit host state"
    );
    assert_eq!(env.disposition(), MutationDisposition::ProviderUnknown);
    let Err(second_step) = env.step(action()) else {
        panic!("provider-unknown host env unexpectedly stepped")
    };
    assert!(matches!(
        second_step,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    let Err(reset) = env.reset(VectorResetOptions::default()) else {
        panic!("provider-unknown host env unexpectedly reset")
    };
    assert!(matches!(
        reset,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::ProviderUnknown,
            ..
        }
    ));
    assert_eq!(
        ERROR_PROVIDER_CALLS.load(Ordering::SeqCst),
        1,
        "sticky gating must avoid retrying an erroring opaque provider"
    );
    env.close()
        .expect("close remains available after provider error");
    assert_eq!(env.disposition(), MutationDisposition::Closed);
}

#[test]
fn host_cartpole_post_commit_failure_is_poisoned_and_terminally_gated() {
    let cfg = CartPoleConfig {
        initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
        ..CartPoleConfig::default()
    };
    let mut env =
        CartPoleCubeVectorEnv::<TerminatingPhysics>::new(cfg, 2, VectorAutoResetMode::SameStep)
            .expect("valid post-commit failure test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid post-commit failure test reset");
    env.fail_post_commit_after_worker = Some(0);

    let Err(error) = env.step(action()) else {
        panic!("injected post-commit failure unexpectedly returned a step")
    };
    assert!(matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::Poisoned,
            ..
        }
    ));
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);

    env.fail_post_commit_after_worker = None;
    let Err(retry) = env.step(action()) else {
        panic!("a poisoned host env unexpectedly retried the provider")
    };
    assert!(matches!(
        retry,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::Poisoned,
            ..
        }
    ));
    let Err(reset) = env.reset(VectorResetOptions::default()) else {
        panic!("a poisoned host env unexpectedly reset")
    };
    assert!(matches!(
        reset,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::Poisoned,
            ..
        }
    ));
    env.close().expect("close remains available for cleanup");
    assert_eq!(env.disposition(), MutationDisposition::Closed);
}

#[test]
fn host_cartpole_post_commit_panics_are_poisoned_at_every_batch_position() {
    for worker_index in 0..3 {
        let cfg = CartPoleConfig {
            initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
            ..CartPoleConfig::default()
        };
        let mut env =
            CartPoleCubeVectorEnv::<TerminatingPhysics>::new(cfg, 3, VectorAutoResetMode::Disabled)
                .expect("valid post-commit panic test environment");
        env.reset(VectorResetOptions::default())
            .expect("valid post-commit panic test reset");
        env.panic_post_commit_after_worker = Some(worker_index);

        let Err(error) = env.step(action_for(3)) else {
            panic!("injected post-commit panic unexpectedly returned a step")
        };
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::Poisoned,
                ..
            }
        ));
        assert_eq!(env.disposition(), MutationDisposition::Poisoned);
        env.close().expect("close remains available for cleanup");
    }
}

/// Under `NextStep`, a lane that terminated last step resets instead of stepping, so the batch
/// does not step its terminal state: an overflow there would fail every lane for a discarded row.
#[test]
fn next_step_does_not_step_a_terminated_lane_from_its_terminal_state() {
    let cfg = CartPoleConfig {
        initial_state: Some(CartPoleState::new(0.0, 0.0, 0.0, 0.0)),
        ..CartPoleConfig::default()
    };
    let mut env = CartPoleCubeVectorEnv::<TerminalOverflowPhysics>::new(
        cfg,
        2,
        VectorAutoResetMode::NextStep,
    )
    .expect("valid next-step test environment");
    env.reset(VectorResetOptions::default())
        .expect("valid next-step test reset");

    let first = env.step(action()).expect("terminating test step");
    assert_eq!(first.terminations, vec![true, false]);
    let second = env
        .step(action())
        .expect("the terminated lane resets without stepping its terminal state");
    assert_eq!(second.auto_reset_mask, vec![true, false]);
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
}
