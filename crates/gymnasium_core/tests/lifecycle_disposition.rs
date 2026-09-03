#![cfg(feature = "ndarray")]

use std::{cell::RefCell, panic::AssertUnwindSafe, rc::Rc};

use gymnasium_core::{
    space::BoxSpace, ActionRepeat, Env, EnvConfig, EnvExt, EnvLifecycleState, EnvironmentOperation,
    GymnasiumError, Info, MutationDisposition, RenderOutput, ResetReturn, StepReturn,
};

type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

fn tensor(value: f32) -> Tensor {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[1]), vec![value]).expect("valid tensor")
}

fn action() -> Tensor {
    tensor(0.0)
}

#[derive(Default)]
struct Control {
    fail_reset: bool,
    fail_step: Option<usize>,
    panic_step: Option<usize>,
    elapsed: Option<u64>,
    fail_close: bool,
    steps: usize,
    resets: usize,
    close_attempts: usize,
}

#[derive(Clone)]
struct TestConfig {
    control: Rc<RefCell<Control>>,
}

impl EnvConfig for TestConfig {}

struct TestEnv {
    control: Rc<RefCell<Control>>,
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
}

impl TestEnv {
    fn new(control: Rc<RefCell<Control>>) -> Self {
        Self {
            control,
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)
                .expect("valid action space"),
            observation_space: BoxSpace::new_identical_bounds(vec![1], -100.0, 100.0)
                .expect("valid observation space"),
        }
    }
}

impl Env for TestEnv {
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = Tensor;
    type Config = TestConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(config: Self::Config) -> gymnasium_core::GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(config.control))
    }

    fn step(
        &mut self,
        _action: Self::ActionTensorLike,
    ) -> gymnasium_core::GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let mut control = self.control.borrow_mut();
        control.steps += 1;
        let step = control.steps;
        if control.panic_step == Some(step) {
            panic!("injected step panic");
        }
        if control.fail_step == Some(step) {
            return Err(GymnasiumError::ValueError(format!(
                "injected step failure at {step}"
            )));
        }
        let mut info = Info::new();
        if let Some(elapsed) = control.elapsed {
            info.insert(gymnasium_core::ELAPSED_STEPS_KEY, elapsed);
        }
        Ok(StepReturn {
            observation: tensor(step as f32),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info,
        })
    }

    fn reset(&mut self) -> gymnasium_core::GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let mut control = self.control.borrow_mut();
        control.resets += 1;
        if control.fail_reset {
            return Err(GymnasiumError::ValueError(
                "injected reset failure".to_string(),
            ));
        }
        control.steps = 0;
        Ok(ResetReturn {
            observation: tensor(0.0),
            info: Info::new(),
        })
    }

    fn render(&mut self) -> gymnasium_core::GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }

    fn close(&mut self) -> gymnasium_core::GymnasiumResult<()> {
        let mut control = self.control.borrow_mut();
        control.close_attempts += 1;
        if control.fail_close {
            return Err(GymnasiumError::ValueError(
                "injected close failure".to_string(),
            ));
        }
        Ok(())
    }
}

fn assert_environment_error(
    error: GymnasiumError,
    operation: EnvironmentOperation,
    disposition: MutationDisposition,
) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: actual_operation,
            disposition: actual_disposition,
            ..
        } => {
            assert_eq!(actual_operation, operation);
            assert_eq!(actual_disposition, disposition);
        }
        other => panic!("expected environment operation error, got {other:?}"),
    }
}

fn expect_error<T>(result: gymnasium_core::GymnasiumResult<T>) -> GymnasiumError {
    match result {
        Ok(_) => panic!("expected failure"),
        Err(error) => error,
    }
}

fn env(control: Rc<RefCell<Control>>) -> TestEnv {
    TestEnv::new(control)
}

#[test]
fn checked_env_provider_step_failure_is_unknown_and_requires_recovery_reset() {
    let control = Rc::new(RefCell::new(Control::default()));
    let mut checked = env(control.clone()).checked();
    checked.reset().expect("initial reset");
    control.borrow_mut().fail_step = Some(1);

    let error = expect_error(checked.step(action()));
    assert_environment_error(
        error,
        EnvironmentOperation::Step,
        MutationDisposition::ProviderUnknown,
    );
    assert_environment_error(
        expect_error(checked.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::ProviderUnknown,
    );

    control.borrow_mut().fail_step = None;
    checked
        .reset()
        .expect("successful reset recovers the wrapper");
    assert_eq!(checked.state(), EnvLifecycleState::Ready);
    checked.step(action()).expect("step after recovery");
}

#[test]
fn checked_env_reset_failure_and_provider_panic_are_typed_and_recoverable() {
    let control = Rc::new(RefCell::new(Control {
        fail_reset: true,
        ..Control::default()
    }));
    let mut checked = env(control.clone()).checked();
    assert_environment_error(
        expect_error(checked.reset()),
        EnvironmentOperation::Reset,
        MutationDisposition::ProviderUnknown,
    );
    control.borrow_mut().fail_reset = false;
    checked
        .reset()
        .expect("successful reset recovers reset failure");

    control.borrow_mut().panic_step = Some(1);
    assert_environment_error(
        expect_error(checked.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::ProviderUnknown,
    );
    control.borrow_mut().panic_step = None;
    checked.reset().expect("successful reset recovers panic");
    checked.step(action()).expect("step after panic recovery");
}

#[test]
fn checked_env_failed_close_is_terminal_and_not_retried() {
    let control = Rc::new(RefCell::new(Control {
        fail_close: true,
        ..Control::default()
    }));
    let mut checked = env(control.clone()).checked();

    assert_environment_error(
        expect_error(checked.close()),
        EnvironmentOperation::Close,
        MutationDisposition::ProviderUnknown,
    );
    assert_environment_error(
        expect_error(checked.close()),
        EnvironmentOperation::Close,
        MutationDisposition::Closed,
    );
    assert_eq!(control.borrow().close_attempts, 1);
    assert_eq!(checked.state(), EnvLifecycleState::Closed);
    assert_eq!(checked.disposition(), MutationDisposition::Closed);
    assert_environment_error(
        expect_error(checked.try_inner_mut()),
        EnvironmentOperation::InnerMut,
        MutationDisposition::Closed,
    );
    assert_eq!(control.borrow().close_attempts, 1);
    let panic = match std::panic::catch_unwind(AssertUnwindSafe(|| {
        let _inner = checked.inner_mut();
    })) {
        Ok(_) => panic!("legacy inner_mut must reject a closed owner"),
        Err(panic) => panic,
    };
    assert_eq!(
        panic.downcast_ref::<&str>(),
        Some(&"CheckedEnv::inner_mut called after close; use try_inner_mut")
    );
    assert_eq!(control.borrow().close_attempts, 1);
}

#[test]
fn checked_env_successful_close_rejects_mutable_escape_without_provider_retry() {
    let control = Rc::new(RefCell::new(Control::default()));
    let mut checked = env(control.clone()).checked();

    checked.close().expect("close");
    assert_eq!(checked.state(), EnvLifecycleState::Closed);
    assert_eq!(checked.disposition(), MutationDisposition::Closed);
    assert_environment_error(
        expect_error(checked.try_inner_mut()),
        EnvironmentOperation::InnerMut,
        MutationDisposition::Closed,
    );
    assert_eq!(EnvironmentOperation::InnerMut.to_string(), "inner_mut");
    assert_eq!(control.borrow().close_attempts, 1);
}

#[test]
fn checked_env_post_close_lifecycle_calls_keep_raw_preflight_errors() {
    let control = Rc::new(RefCell::new(Control::default()));
    let mut checked = env(control.clone()).checked();
    checked.close().expect("close");

    for error in [
        expect_error(checked.step(action())),
        expect_error(checked.reset()),
        expect_error(checked.reset_with(gymnasium_core::ResetOptions::new().with_seed(7))),
        expect_error(checked.render()),
    ] {
        assert!(
            matches!(error, GymnasiumError::EnvLifecycleError(_)),
            "post-close lifecycle call must remain a raw preflight error: {error:?}"
        );
    }
    assert_eq!(checked.state(), EnvLifecycleState::Closed);
    assert_eq!(checked.disposition(), MutationDisposition::Closed);
    assert_eq!(control.borrow().steps, 0);
    assert_eq!(control.borrow().resets, 0);
    assert_eq!(control.borrow().close_attempts, 1);
}

#[test]
fn checked_env_mutable_inner_escape_requires_a_recovery_reset() {
    let control = Rc::new(RefCell::new(Control::default()));
    let mut checked = env(control).checked();
    let _inner = checked
        .try_inner_mut()
        .expect("mutable escape before close");

    assert_environment_error(
        expect_error(checked.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::ProviderUnknown,
    );
    checked.reset().expect("reset recovers mutable escape");
    checked.step(action()).expect("step after recovery");
}

#[test]
fn action_repeat_first_middle_and_final_failures_report_commit_disposition() {
    for (failed_step, expected_disposition) in [
        (1, MutationDisposition::ProviderUnknown),
        (2, MutationDisposition::PartiallyCommitted),
        (3, MutationDisposition::PartiallyCommitted),
    ] {
        let control = Rc::new(RefCell::new(Control {
            fail_step: Some(failed_step),
            ..Control::default()
        }));
        let mut repeated = ActionRepeat::try_new(env(control.clone()), 3).expect("repeat");
        repeated.reset().expect("reset");

        assert_environment_error(
            expect_error(repeated.step(action())),
            EnvironmentOperation::Step,
            expected_disposition,
        );
        assert_environment_error(
            expect_error(repeated.step(action())),
            EnvironmentOperation::Step,
            expected_disposition,
        );

        control.borrow_mut().fail_step = None;
        repeated.reset().expect("successful reset recovers repeat");
        repeated.step(action()).expect("step after recovery");
    }
}

#[test]
fn action_repeat_metadata_failure_and_elapsed_overflow_poison_after_commit() {
    let control = Rc::new(RefCell::new(Control {
        elapsed: Some(0),
        ..Control::default()
    }));
    let mut repeated = ActionRepeat::try_new(env(control.clone()), 2).expect("repeat");
    repeated.reset().expect("reset");
    assert_environment_error(
        expect_error(repeated.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::Poisoned,
    );

    control.borrow_mut().elapsed = Some(u64::MAX);
    repeated.reset().expect("reset after metadata failure");
    assert_environment_error(
        expect_error(repeated.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::Poisoned,
    );

    control.borrow_mut().elapsed = None;
    repeated.reset().expect("reset after overflow");
    repeated
        .step(action())
        .expect("step after overflow recovery");
}

#[test]
fn action_repeat_provider_panic_after_a_successful_substep_is_partial() {
    let control = Rc::new(RefCell::new(Control {
        panic_step: Some(2),
        ..Control::default()
    }));
    let mut repeated = ActionRepeat::try_new(env(control.clone()), 3).expect("repeat");
    repeated.reset().expect("reset");

    assert_environment_error(
        expect_error(repeated.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::PartiallyCommitted,
    );
    control.borrow_mut().panic_step = None;
    repeated.reset().expect("successful reset recovers panic");
    repeated.step(action()).expect("step after recovery");
}

#[test]
fn action_repeat_failed_close_is_terminal_and_not_retried() {
    let control = Rc::new(RefCell::new(Control {
        fail_close: true,
        ..Control::default()
    }));
    let mut repeated = ActionRepeat::try_new(env(control.clone()), 2).expect("repeat");

    assert_environment_error(
        expect_error(repeated.close()),
        EnvironmentOperation::Close,
        MutationDisposition::ProviderUnknown,
    );
    assert_environment_error(
        expect_error(repeated.close()),
        EnvironmentOperation::Close,
        MutationDisposition::Closed,
    );
    assert_eq!(control.borrow().close_attempts, 1);
}
