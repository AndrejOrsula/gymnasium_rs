//! Regression tests for environment and vector lifecycle mutation outcomes.
#![cfg(feature = "ndarray")]

use std::borrow;
use std::cell::{Cell, RefCell};
use std::panic;
use std::panic::AssertUnwindSafe;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    ActionRepeat, Env, EnvConfig, EnvExt, EnvLifecycleState, EnvironmentOperation, GymnasiumError,
    GymnasiumResult, Info, MutationDisposition, RenderOutput, ResetOptions, ResetReturn,
    StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorOperation, VectorResetOptions,
    VectorResetReturn, VectorWrapper, WrappedEnv, WrappedVectorEnv, Wrapper,
};

type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

#[derive(Default)]
struct CloneControl {
    calls: Cell<usize>,
    fail_at: Cell<Option<usize>>,
}

struct CloneAction {
    tensor: Tensor,
    control: Rc<CloneControl>,
}

impl Clone for CloneAction {
    fn clone(&self) -> Self {
        let call = self.control.calls.get() + 1;
        self.control.calls.set(call);
        assert_ne!(
            self.control.fail_at.get(),
            Some(call),
            "injected action clone failure"
        );
        Self {
            tensor: self.tensor.clone(),
            control: self.control.clone(),
        }
    }
}

impl TensorLike<f32> for CloneAction {
    fn shape(&self) -> borrow::Cow<'_, [usize]> {
        borrow::Cow::Borrowed(self.tensor.shape())
    }

    fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
        Ok(Self {
            tensor: Tensor::from_shape_vec(ndarray::IxDyn(shape), data)?,
            control: Rc::default(),
        })
    }

    fn is_contiguous(&self) -> bool {
        self.tensor.is_contiguous()
    }
    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        self.tensor.ensure_contiguous()
    }
    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        self.tensor.to_vec()
    }
}

struct CloneEnv {
    inner: TestEnv,
    terminal_at: Option<usize>,
}

impl Env for CloneEnv {
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = CloneAction;
    type Config = TestConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        self.inner.action_space()
    }
    fn observation_space(&self) -> &Self::ObservationSpace {
        self.inner.observation_space()
    }
    fn new(config: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            inner: TestEnv::new(config.control),
            terminal_at: None,
        })
    }

    fn step(&mut self, action: CloneAction) -> GymnasiumResult<StepReturn<Self>> {
        let step = self.inner.step(action.tensor)?;
        Ok(StepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: self.terminal_at == Some(self.inner.control.borrow().steps),
            truncated: step.truncated,
            info: step.info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        let reset = self.inner.reset()?;
        Ok(ResetReturn {
            observation: reset.observation,
            info: reset.info,
        })
    }
}

fn clone_action(control: &Rc<CloneControl>) -> CloneAction {
    CloneAction {
        tensor: action(),
        control: control.clone(),
    }
}

#[test]
fn first_action_clone_unwind_preserves_healthy_repeat_without_provider_call() {
    let control = Rc::new(RefCell::new(Control::default()));
    let clones = Rc::new(CloneControl::default());
    let mut repeated = ActionRepeat::try_new(
        CloneEnv {
            inner: env(control.clone()),
            terminal_at: None,
        },
        3,
    )
    .unwrap();
    repeated
        .reset()
        .expect("environment resets before injected clone failure");
    clones.fail_at.set(Some(1));
    let result = panic::catch_unwind(AssertUnwindSafe(|| repeated.step(clone_action(&clones))));
    assert_eq!(control.borrow().steps, 0);
    let error = result
        .expect("first action clone unwind must be contained")
        .expect_err("injected clone failure");
    assert_environment_error(
        error,
        EnvironmentOperation::Step,
        MutationDisposition::Unchanged,
    );
    assert_eq!(repeated.disposition(), MutationDisposition::Unchanged);
    clones.fail_at.set(None);
    repeated
        .step(clone_action(&clones))
        .expect("retry without reset");
    assert_eq!(control.borrow().steps, 3);
}

#[test]
fn later_action_clone_unwind_requires_repeat_recovery() {
    for failed_clone in [2, 3] {
        let control = Rc::new(RefCell::new(Control::default()));
        let clones = Rc::new(CloneControl::default());
        let mut repeated = ActionRepeat::try_new(
            CloneEnv {
                inner: env(control.clone()),
                terminal_at: None,
            },
            4,
        )
        .unwrap();
        repeated
            .reset()
            .expect("the environment reset succeeds before the injected clone failure");
        clones.fail_at.set(Some(failed_clone));
        let result = panic::catch_unwind(AssertUnwindSafe(|| repeated.step(clone_action(&clones))));
        assert_eq!(control.borrow().steps, failed_clone - 1);
        let error = result
            .expect("later action clone unwind must be contained")
            .expect_err("injected clone failure");
        assert_environment_error(
            error,
            EnvironmentOperation::Step,
            MutationDisposition::PartiallyCommitted,
        );
        assert_eq!(
            repeated.disposition(),
            MutationDisposition::PartiallyCommitted
        );
        assert!(repeated.step(clone_action(&clones)).is_err());
        assert_eq!(
            clones.calls.get(),
            failed_clone,
            "blocked step must not clone"
        );
        assert_eq!(control.borrow().steps, failed_clone - 1);
        clones.fail_at.set(None);
        repeated
            .reset()
            .expect("environment recovers after clone failure");
        repeated
            .step(clone_action(&clones))
            .expect("recovered repeat step succeeds");
        assert_eq!(control.borrow().steps, 4);
    }
}

#[test]
fn action_repeat_clones_lazily_and_moves_the_last_action() {
    for (repeat, terminal_at, expected_steps, expected_clones) in
        [(1, None, 1, 0), (4, Some(1), 1, 1), (3, None, 3, 2)]
    {
        let control = Rc::new(RefCell::new(Control::default()));
        let clones = Rc::new(CloneControl::default());
        clones.fail_at.set(Some(expected_clones + 1));
        let mut repeated = ActionRepeat::try_new(
            CloneEnv {
                inner: env(control.clone()),
                terminal_at,
            },
            repeat,
        )
        .unwrap();
        repeated.reset().unwrap();
        let step = repeated.step(clone_action(&clones)).unwrap();
        assert_eq!(control.borrow().steps, expected_steps);
        assert_eq!(clones.calls.get(), expected_clones);
        assert_eq!(step.reward, expected_steps as f32);
        assert_eq!(step.terminated, terminal_at.is_some());
    }
}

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
    preflight_refuses_seed: bool,
    refuse_reset_unchanged: bool,
    terminal_step: Option<usize>,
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

    fn new(config: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self::new(config.control))
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let mut control = self.control.borrow_mut();
        control.steps += 1;
        let step = control.steps;
        assert!(control.panic_step != Some(step), "injected step panic");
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
            terminated: control.terminal_step == Some(step),
            truncated: false,
            info,
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        let mut control = self.control.borrow_mut();
        if control.refuse_reset_unchanged {
            return Err(GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Reset,
                disposition: MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::ValueError("refused reset".to_string())),
            });
        }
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

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        if self.control.borrow().preflight_refuses_seed && options.seed().is_some() {
            return Err(GymnasiumError::UnsupportedResetOptions {
                seed_requested: true,
                info_keys: Vec::new(),
            });
        }
        Ok(())
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }

    fn close(&mut self) -> GymnasiumResult<()> {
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

fn expect_error<T>(result: GymnasiumResult<T>) -> GymnasiumError {
    match result {
        Ok(_) => panic!("expected failure"),
        Err(error) => error,
    }
}

fn env(control: Rc<RefCell<Control>>) -> TestEnv {
    TestEnv::new(control)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ResetHookStage {
    Pre,
    Post,
    Return,
    Observation,
    Info,
}

struct UnsupportedResetHook {
    stage: ResetHookStage,
    enabled: Arc<AtomicBool>,
}

impl UnsupportedResetHook {
    fn reject_at(&self, stage: ResetHookStage) -> GymnasiumResult<()> {
        if self.stage == stage && self.enabled.load(Ordering::Relaxed) {
            Err(GymnasiumError::UnsupportedResetOptions {
                seed_requested: false,
                info_keys: vec!["hook_option".to_string()],
            })
        } else {
            Ok(())
        }
    }
}

impl Wrapper<TestEnv> for UnsupportedResetHook {
    fn pre_reset(&mut self, _: &TestEnv) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Pre)
    }
    fn post_reset(&mut self, _: &TestEnv) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Post)
    }
    fn wrap_reset_return(&self, _: &TestEnv, _: &mut ResetReturn<TestEnv>) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Return)
    }
    fn wrap_observation(&mut self, _: &TestEnv, _: &mut Tensor) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Observation)
    }
    fn wrap_info(&self, _: &TestEnv, _: &mut Info) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Info)
    }
}

impl VectorWrapper<SyncVectorEnv<TestEnv>> for UnsupportedResetHook {
    fn pre_reset(&mut self, _: &SyncVectorEnv<TestEnv>) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Pre)
    }
    fn post_reset(&mut self, _: &SyncVectorEnv<TestEnv>) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Post)
    }
    fn wrap_reset_return(
        &mut self,
        _: &SyncVectorEnv<TestEnv>,
        _: &mut VectorResetReturn<SyncVectorEnv<TestEnv>>,
    ) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Return)
    }
    fn wrap_batched_observation(
        &mut self,
        _: &SyncVectorEnv<TestEnv>,
        _: &mut Tensor,
    ) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Observation)
    }
    fn wrap_infos(
        &self,
        _: &SyncVectorEnv<TestEnv>,
        _: &mut gymnasium_core::VectorInfo,
    ) -> GymnasiumResult<()> {
        self.reject_at(ResetHookStage::Info)
    }
}

#[test]
fn scalar_post_reset_unsupported_hook_poisoning_survives_checked_nesting() {
    for stage in [
        ResetHookStage::Post,
        ResetHookStage::Return,
        ResetHookStage::Observation,
        ResetHookStage::Info,
    ] {
        for with_options in [false, true] {
            let control = Rc::new(RefCell::new(Control::default()));
            let enabled = Arc::new(AtomicBool::new(false));
            let mut checked = WrappedEnv::new(env(control.clone()))
                .with_wrapper(UnsupportedResetHook {
                    stage,
                    enabled: enabled.clone(),
                })
                .checked();
            checked.reset().unwrap();
            checked.step(action()).unwrap();
            enabled.store(true, Ordering::Relaxed);
            let result = if with_options {
                checked.reset_with(ResetOptions::new())
            } else {
                checked.reset()
            };
            assert_environment_error(
                expect_error(result),
                EnvironmentOperation::Reset,
                MutationDisposition::ProviderUnknown,
            );
            assert_eq!(control.borrow().resets, 2, "{stage:?}");
            assert_eq!(
                control.borrow().steps,
                0,
                "the inner reset already committed"
            );
            assert_eq!(
                checked.inner().disposition(),
                MutationDisposition::ProviderUnknown
            );
            assert_eq!(checked.state(), EnvLifecycleState::NeedsReset);
            assert!(checked.step(action()).is_err());
            assert_eq!(control.borrow().steps, 0);
            enabled.store(false, Ordering::Relaxed);
            checked.reset().unwrap();
            checked.step(action()).unwrap();
            assert_eq!(checked.disposition(), MutationDisposition::Unchanged);
            assert_eq!(
                checked.inner().disposition(),
                MutationDisposition::Unchanged
            );
        }
    }
}

#[test]
fn vector_post_reset_unsupported_hook_requires_full_recovery() {
    for stage in [
        ResetHookStage::Post,
        ResetHookStage::Return,
        ResetHookStage::Observation,
        ResetHookStage::Info,
    ] {
        let control = Rc::new(RefCell::new(Control::default()));
        let enabled = Arc::new(AtomicBool::new(false));
        let inner = SyncVectorEnv::from_envs(
            vec![env(control.clone()), env(control.clone())],
            VectorAutoResetMode::Disabled,
        )
        .unwrap();
        let mut wrapped = WrappedVectorEnv::new(
            inner,
            UnsupportedResetHook {
                stage,
                enabled: enabled.clone(),
            },
        );
        let actions = || Tensor::zeros(ndarray::IxDyn(&[2, 1]));
        wrapped.reset(VectorResetOptions::new()).unwrap();
        wrapped.step(actions()).unwrap();
        enabled.store(true, Ordering::Relaxed);
        assert_environment_error(
            expect_error(wrapped.reset(VectorResetOptions::new())),
            EnvironmentOperation::Reset,
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(control.borrow().resets, 4, "{stage:?}");
        assert_eq!(control.borrow().steps, 0);
        assert_eq!(wrapped.disposition(), MutationDisposition::ProviderUnknown);
        assert!(wrapped.step(actions()).is_err());
        enabled.store(false, Ordering::Relaxed);
        assert!(
            wrapped
                .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
                .is_err()
        );
        assert_eq!(
            control.borrow().resets,
            4,
            "partial recovery must not reach the provider"
        );
        wrapped.reset(VectorResetOptions::new()).unwrap();
        wrapped.step(actions()).unwrap();
        assert_eq!(wrapped.disposition(), MutationDisposition::Unchanged);
    }
}

#[test]
fn unsupported_scalar_provider_and_pre_reset_hooks_still_preserve_admission_state() {
    for hook_rejection in [false, true] {
        let control = Rc::new(RefCell::new(Control::default()));
        let enabled = Arc::new(AtomicBool::new(false));
        let mut checked = WrappedEnv::new(env(control.clone()))
            .with_wrapper(UnsupportedResetHook {
                stage: ResetHookStage::Pre,
                enabled: enabled.clone(),
            })
            .checked();
        checked.reset().unwrap();
        checked.step(action()).unwrap();
        enabled.store(hook_rejection, Ordering::Relaxed);
        let error = expect_error(checked.reset_with(ResetOptions::new().with_seed(7)));
        assert!(matches!(
            error,
            GymnasiumError::UnsupportedResetOptions { .. }
        ));
        assert_eq!(control.borrow().resets, 1);
        assert_eq!(control.borrow().steps, 1);
        assert_eq!(checked.state(), EnvLifecycleState::Ready);
        assert_eq!(checked.disposition(), MutationDisposition::Unchanged);
        assert_eq!(
            checked.inner().disposition(),
            MutationDisposition::Unchanged
        );
        enabled.store(false, Ordering::Relaxed);
        checked.step(action()).unwrap();
    }
}

#[test]
fn unsupported_vector_pre_reset_hook_still_preserves_admission_state() {
    let control = Rc::new(RefCell::new(Control::default()));
    let enabled = Arc::new(AtomicBool::new(false));
    let inner = SyncVectorEnv::from_envs(vec![env(control.clone())], VectorAutoResetMode::Disabled)
        .unwrap();
    let mut wrapped = WrappedVectorEnv::new(
        inner,
        UnsupportedResetHook {
            stage: ResetHookStage::Pre,
            enabled: enabled.clone(),
        },
    );
    let actions = || Tensor::zeros(ndarray::IxDyn(&[1, 1]));
    wrapped.reset(VectorResetOptions::new()).unwrap();
    wrapped.step(actions()).unwrap();
    enabled.store(true, Ordering::Relaxed);
    let error = expect_error(wrapped.reset(VectorResetOptions::new()));
    assert!(matches!(
        error,
        GymnasiumError::UnsupportedResetOptions { .. }
    ));
    assert_eq!(control.borrow().resets, 1);
    assert_eq!(control.borrow().steps, 1);
    assert_eq!(wrapped.disposition(), MutationDisposition::Unchanged);
    enabled.store(false, Ordering::Relaxed);
    wrapped.step(actions()).unwrap();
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
    let panic = match panic::catch_unwind(AssertUnwindSafe(|| {
        let _inner = checked.inner_mut();
    })) {
        Ok(()) => panic!("legacy inner_mut must reject a closed owner"),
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
        expect_error(checked.reset_with(ResetOptions::new().with_seed(7))),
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

/// An inner refusal that reports `Unchanged` passes through a wrapper unchanged: relabelling it
/// `ProviderUnknown` would force a full reset that discards every other lane's episode.
#[test]
fn wrappers_pass_an_unchanged_inner_refusal_through_and_stay_usable() {
    let control = Rc::new(RefCell::new(Control::default()));
    let inner = SyncVectorEnv::from_envs(
        vec![env(control.clone()), env(control.clone())],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapped = WrappedVectorEnv::new(
        inner,
        UnsupportedResetHook {
            stage: ResetHookStage::Pre,
            enabled: Arc::new(AtomicBool::new(false)),
        },
    );
    let actions = |first: f32| {
        Tensor::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![first, 0.0]).expect("actions")
    };
    wrapped.reset(VectorResetOptions::new()).unwrap();
    wrapped.step(actions(0.0)).unwrap();
    let steps = control.borrow().steps;
    match expect_error(wrapped.step(actions(5.0))) {
        GymnasiumError::VectorOperationError { disposition, .. } => {
            assert_eq!(disposition, MutationDisposition::Unchanged);
        }
        other => panic!("expected the vector refusal, got {other:?}"),
    }
    assert_eq!(
        control.borrow().steps,
        steps,
        "the refusal reached no worker"
    );
    assert_eq!(wrapped.disposition(), MutationDisposition::Unchanged);
    wrapped.step(actions(0.0)).unwrap();
    wrapped
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .expect("a masked reset stays available");

    // A first action clone that fails is ActionRepeat's typed `Unchanged` refusal.
    let control = Rc::new(RefCell::new(Control::default()));
    let clones = Rc::new(CloneControl::default());
    let repeated = ActionRepeat::try_new(
        CloneEnv {
            inner: env(control.clone()),
            terminal_at: None,
        },
        3,
    )
    .unwrap();
    let mut scalar = WrappedEnv::new(repeated).checked();
    scalar.reset().unwrap();
    clones.fail_at.set(Some(1));
    assert_environment_error(
        expect_error(scalar.step(clone_action(&clones))),
        EnvironmentOperation::Step,
        MutationDisposition::Unchanged,
    );
    assert_eq!(control.borrow().steps, 0);
    assert_eq!(scalar.disposition(), MutationDisposition::Unchanged);
    assert_eq!(scalar.inner().disposition(), MutationDisposition::Unchanged);
    clones.fail_at.set(None);
    scalar
        .step(clone_action(&clones))
        .expect("no recovery reset is needed");
}

/// A worker that refuses its reset options leaves the vector untouched: the refusal comes from
/// the preflight before any worker resets, or from the first worker before anything commits.
#[test]
fn a_refused_worker_reset_option_changes_no_worker_and_keeps_the_vector_usable() {
    for (preflight_refuses_seed, seeds, failed) in [
        (false, vec![Some(1), None], 0),
        (true, vec![None, Some(1)], 1),
    ] {
        let control = Rc::new(RefCell::new(Control::default()));
        let mut envs = SyncVectorEnv::from_envs(
            vec![env(control.clone()), env(control.clone())],
            VectorAutoResetMode::NextStep,
        )
        .unwrap();
        let actions = || Tensor::zeros(ndarray::IxDyn(&[2, 1]));
        envs.reset(VectorResetOptions::new()).unwrap();
        envs.step(actions()).unwrap();
        control.borrow_mut().preflight_refuses_seed = preflight_refuses_seed;
        let (resets, steps) = (control.borrow().resets, control.borrow().steps);
        match expect_error(envs.reset(VectorResetOptions::new().with_worker_seeds(seeds))) {
            GymnasiumError::VectorOperationError {
                failed_worker,
                committed_workers,
                disposition,
                ..
            } => {
                assert_eq!(failed_worker, Some(failed));
                assert_eq!(committed_workers, [] as [usize; 0]);
                assert_eq!(disposition, MutationDisposition::Unchanged);
            }
            other => panic!("expected a vector reset refusal, got {other:?}"),
        }
        assert_eq!(control.borrow().resets, resets, "no worker reset");
        assert_eq!(control.borrow().steps, steps);
        envs.step(actions()).expect("the vector is not poisoned");
    }
}

/// A `NextStep` autoreset the worker refuses without change, before anything in the step has
/// committed, leaves the vector as it was, like the explicit-reset refusal above. Once an earlier
/// worker has stepped, the same refusal still poisons with that worker in the committed prefix.
#[test]
fn an_unchanged_next_step_autoreset_refusal_poisons_only_after_a_commit() {
    for (done_worker, refused) in [(0, true), (1, false)] {
        let controls = [
            Rc::new(RefCell::new(Control::default())),
            Rc::new(RefCell::new(Control::default())),
        ];
        controls[done_worker].borrow_mut().terminal_step = Some(1);
        let mut envs = SyncVectorEnv::from_envs(
            controls
                .iter()
                .map(|control| env(control.clone()))
                .collect(),
            VectorAutoResetMode::NextStep,
        )
        .unwrap();
        let actions = || Tensor::zeros(ndarray::IxDyn(&[2, 1]));
        envs.reset(VectorResetOptions::new()).unwrap();
        let ended = envs.step(actions()).unwrap();
        assert!(ended.terminations[done_worker]);
        controls[done_worker].borrow_mut().refuse_reset_unchanged = true;
        let counts = || {
            controls
                .iter()
                .map(|control| (control.borrow().resets, control.borrow().steps))
                .collect::<Vec<_>>()
        };
        let before = counts();

        match expect_error(envs.step(actions())) {
            GymnasiumError::VectorOperationError {
                operation,
                failed_worker,
                committed_workers,
                disposition,
                source,
            } => {
                assert_eq!(operation, VectorOperation::Step);
                assert_eq!(failed_worker, Some(done_worker));
                assert_environment_error(
                    *source,
                    EnvironmentOperation::Reset,
                    MutationDisposition::Unchanged,
                );
                if refused {
                    assert_eq!(committed_workers, [] as [usize; 0]);
                    assert_eq!(disposition, MutationDisposition::Unchanged);
                } else {
                    assert_eq!(committed_workers, [0]);
                    assert_eq!(disposition, MutationDisposition::ProviderUnknown);
                }
            }
            other => panic!("expected a vector step error, got {other:?}"),
        }
        controls[done_worker].borrow_mut().refuse_reset_unchanged = false;
        if refused {
            assert_eq!(counts(), before, "no worker reset or stepped");
            assert_eq!(envs.disposition(), MutationDisposition::Unchanged);
            let step = envs.step(actions()).expect("the vector is not poisoned");
            assert_eq!(step.auto_reset_mask, [true, false]);
            assert_eq!(
                controls[done_worker].borrow().resets,
                before[done_worker].0 + 1
            );
        } else {
            assert_eq!(envs.disposition(), MutationDisposition::Poisoned);
            let error = expect_error(envs.step(actions()));
            assert!(
                matches!(
                    error,
                    GymnasiumError::VectorOperationError {
                        disposition: MutationDisposition::Poisoned,
                        ..
                    }
                ),
                "{error:?}"
            );
        }
    }
}

/// A reset the environment refuses without change keeps every lifecycle layer as it was.
#[test]
fn an_unchanged_reset_refusal_keeps_checked_and_repeated_envs_usable() {
    let control = Rc::new(RefCell::new(Control::default()));
    let mut env = ActionRepeat::try_new(env(control.clone()), 2)
        .unwrap()
        .checked();
    env.reset().unwrap();
    env.step(action()).unwrap();
    control.borrow_mut().refuse_reset_unchanged = true;
    assert_environment_error(
        expect_error(env.reset()),
        EnvironmentOperation::Reset,
        MutationDisposition::Unchanged,
    );
    assert_environment_error(
        expect_error(env.reset_with(ResetOptions::new())),
        EnvironmentOperation::Reset,
        MutationDisposition::Unchanged,
    );
    assert_eq!(env.state(), EnvLifecycleState::Ready);
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    assert_eq!(env.inner().disposition(), MutationDisposition::Unchanged);
    control.borrow_mut().refuse_reset_unchanged = false;
    env.step(action()).expect("the episode continues");
}

/// Action hook whose refusal is switched on from the test; `typed` makes it return an error that
/// already carries a provider-unknown disposition.
struct RefusingActionHook {
    refuse: Arc<AtomicBool>,
    typed: bool,
}

impl RefusingActionHook {
    fn refusal(&self) -> GymnasiumResult<()> {
        if !self.refuse.load(Ordering::Relaxed) {
            return Ok(());
        }
        let source = GymnasiumError::ValueError("action refused by hook".to_string());
        Err(if self.typed {
            GymnasiumError::provider_unknown(EnvironmentOperation::Step, source)
        } else {
            source
        })
    }
}

impl Wrapper<TestEnv> for RefusingActionHook {
    fn wrap_action(&self, _: &TestEnv, _: &mut Tensor) -> GymnasiumResult<()> {
        self.refusal()
    }
}

impl VectorWrapper<SyncVectorEnv<TestEnv>> for RefusingActionHook {
    fn wrap_actions(&self, _: &SyncVectorEnv<TestEnv>, _: &mut Tensor) -> GymnasiumResult<()> {
        self.refusal()
    }
}

/// An action hook cannot change the provider, so its plain error refuses the step as `Unchanged`
/// and the stack stays usable; an error that already carries a disposition keeps it.
#[test]
fn an_action_hook_refusal_is_unchanged_and_keeps_the_stack_usable() {
    struct CountPreStep(Arc<AtomicUsize>);
    impl Wrapper<TestEnv> for CountPreStep {
        fn pre_step(&mut self, _: &TestEnv) -> GymnasiumResult<()> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
    }

    let control = Rc::new(RefCell::new(Control::default()));
    let refuse = Arc::new(AtomicBool::new(false));
    let events = Arc::new(AtomicUsize::new(0));
    // The refusing hook is added first, so it runs after the counting wrapper's pre-step.
    let mut scalar = WrappedEnv::new(env(control.clone()))
        .with_wrapper(RefusingActionHook {
            refuse: refuse.clone(),
            typed: false,
        })
        .with_wrapper(CountPreStep(events.clone()))
        .checked();
    scalar.reset().unwrap();
    refuse.store(true, Ordering::Relaxed);
    let error = expect_error(scalar.step(action()));
    assert!(
        error.to_string().contains("action refused by hook"),
        "{error}"
    );
    assert_environment_error(
        error,
        EnvironmentOperation::Step,
        MutationDisposition::Unchanged,
    );
    assert_eq!(control.borrow().steps, 0);
    assert_eq!(events.load(Ordering::Relaxed), 1);
    assert_eq!(scalar.disposition(), MutationDisposition::Unchanged);
    assert_eq!(scalar.state(), EnvLifecycleState::Ready);
    refuse.store(false, Ordering::Relaxed);
    scalar.step(action()).expect("no recovery reset is needed");
    assert_eq!(control.borrow().steps, 1);

    let control = Rc::new(RefCell::new(Control::default()));
    let refuse = Arc::new(AtomicBool::new(false));
    let mut typed = WrappedEnv::new(env(control)).with_wrapper(RefusingActionHook {
        refuse: refuse.clone(),
        typed: true,
    });
    typed.reset().unwrap();
    refuse.store(true, Ordering::Relaxed);
    assert_environment_error(
        expect_error(typed.step(action())),
        EnvironmentOperation::Step,
        MutationDisposition::ProviderUnknown,
    );
    assert_eq!(typed.disposition(), MutationDisposition::ProviderUnknown);
    refuse.store(false, Ordering::Relaxed);
    assert!(
        typed.step(action()).is_err(),
        "a recovery reset is required"
    );
    typed.reset().unwrap();
    typed.step(action()).unwrap();

    let control = Rc::new(RefCell::new(Control::default()));
    let refuse = Arc::new(AtomicBool::new(false));
    let inner = SyncVectorEnv::from_envs(
        vec![env(control.clone()), env(control.clone())],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut vector = WrappedVectorEnv::new(
        inner,
        RefusingActionHook {
            refuse: refuse.clone(),
            typed: false,
        },
    );
    let actions = || Tensor::zeros(ndarray::IxDyn(&[2, 1]));
    vector.reset(VectorResetOptions::new()).unwrap();
    refuse.store(true, Ordering::Relaxed);
    assert_environment_error(
        expect_error(vector.step(actions())),
        EnvironmentOperation::Step,
        MutationDisposition::Unchanged,
    );
    assert_eq!(control.borrow().steps, 0);
    assert_eq!(vector.disposition(), MutationDisposition::Unchanged);
    refuse.store(false, Ordering::Relaxed);
    vector
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .expect("a masked reset stays available");
    vector.step(actions()).unwrap();
    assert_eq!(control.borrow().steps, 2);
}
