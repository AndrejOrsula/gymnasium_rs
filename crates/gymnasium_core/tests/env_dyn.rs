//! Integration tests for dynamically typed environments.

#![cfg(feature = "ndarray")]

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use ndarray::Array;

use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    BoxDynEnv, DynEnv, DynEnvExt, DynResetReturn, DynStepReturn, Env, EnvConfig, EnvExt,
    EnvironmentOperation, GymnasiumError, GymnasiumResult, Info, InfoValue, IntoInfo,
    MutationDisposition, RenderOutput, ResetOptions, ResetReturn, StepReturn,
};

type ArrayF32 = Array<f32, ndarray::IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data).expect("valid test array")
}

#[derive(Clone, Copy)]
struct ScalarInfoConfig;

impl EnvConfig for ScalarInfoConfig {}

struct ScalarInfoEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    steps: usize,
}

impl ScalarInfoEnv {
    fn new_test() -> GymnasiumResult<Self> {
        Self::new(ScalarInfoConfig)
    }

    fn reset_info(&self) -> Info {
        let mut info = Info::new();
        info.insert("source", "reset");
        info.insert("steps", self.steps);
        info
    }

    fn step_info(&self, action: &ArrayF32) -> Info {
        let mut nested = BTreeMap::new();
        nested.insert("worker_count".to_string(), InfoValue::from(4_u64));
        nested.insert("batched_simulation".to_string(), InfoValue::from(true));

        let mut info = Info::new();
        info.insert("source", "step");
        info.insert("steps", self.steps);
        info.insert(
            "action",
            f64::from(action.as_slice_memory_order().unwrap()[0]),
        );
        info.insert("parallel", InfoValue::Map(nested));
        info
    }
}

impl Env for ScalarInfoEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = ScalarInfoConfig;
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

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            steps: 0,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.steps += 1;
        Ok(StepReturn {
            observation: array(vec![self.steps as f32]),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: self.step_info(&action),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: self.reset_info(),
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        let mut info = self.reset_info();
        if let Some(seed) = options.seed() {
            info.insert("seed", seed);
        }
        for (key, value) in options.info() {
            info.insert(key, value.clone());
        }
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info,
        })
    }

    fn render_fps(&self) -> Option<u32> {
        Some(60)
    }
}

struct UnitInfoEnv(ScalarInfoEnv);

impl Env for UnitInfoEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = ScalarInfoConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

    fn action_space(&self) -> &Self::ActionSpace {
        Env::action_space(&self.0)
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        Env::observation_space(&self.0)
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self(ScalarInfoEnv::new(cfg)?))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.0.steps += 1;
        Ok(StepReturn {
            observation: action,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: (),
        })
    }
}

fn error_string<T>(result: GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => panic!("expected error"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn dyn_env_preserves_spaces_lifecycle_and_dynamic_info() {
    let mut env: BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32> = ScalarInfoEnv::new_test()
        .expect("valid scalar info environment")
        .checked()
        .boxed_dyn();

    assert_eq!(env.action_space().shape(), &[1]);
    assert_eq!(env.observation_space().shape(), &[1]);

    let error = error_string(env.step(array(vec![0.25])));
    assert!(error.contains("step called before reset"));

    assert_eq!(env.render_fps(), Some(60));
    let reset = env
        .reset_with(ResetOptions::new().with_seed(7).with_info(BTreeMap::from([(
            "difficulty".to_string(),
            InfoValue::String("hard".to_string()),
        )])))
        .expect("valid dynamic environment reset");
    assert!(env.observation_space().contains(&reset.observation));
    assert_eq!(
        reset.info.get("source"),
        Some(&InfoValue::String("reset".to_string()))
    );
    assert_eq!(reset.info.get("seed"), Some(&InfoValue::U64(7)));
    assert_eq!(
        reset.info.get("difficulty"),
        Some(&InfoValue::String("hard".to_string()))
    );

    let step = env
        .step(array(vec![0.25]))
        .expect("valid dynamic environment step");
    assert!(env.observation_space().contains(&step.observation));
    assert_eq!(step.reward, 1.0);
    assert!(!step.terminated);
    assert!(!step.truncated);
    assert_eq!(
        step.info.get("source"),
        Some(&InfoValue::String("step".to_string()))
    );
    assert_eq!(step.info.get("action"), Some(&InfoValue::F64(0.25)));
    assert_eq!(
        step.info.get("parallel"),
        Some(&InfoValue::Map(BTreeMap::from([
            ("batched_simulation".to_string(), InfoValue::Bool(true)),
            ("worker_count".to_string(), InfoValue::U64(4)),
        ])))
    );
}

#[test]
fn unit_info_erases_to_empty_dynamic_info() {
    let mut env: BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32> = UnitInfoEnv::new(ScalarInfoConfig)
        .expect("valid unit info environment")
        .boxed_dyn();

    assert_eq!(env.render_fps(), None);
    let reset = env.reset().expect("valid unit info reset");
    assert!(reset.info.is_empty());

    let error = error_string(env.reset_with(ResetOptions::new().with_seed(5)));
    assert!(error.contains("does not support reset options"));

    let step = env
        .step(array(vec![0.5]))
        .expect("valid unit-info environment step");
    assert!(step.info.is_empty());
}

#[derive(Default)]
struct BoundaryTrace {
    calls: Vec<&'static str>,
    mutations: usize,
    preflight_calls: usize,
    preflight_seed: Option<u64>,
    preflight_info: BTreeMap<String, InfoValue>,
}

struct ProbeInfo {
    trace: Rc<RefCell<BoundaryTrace>>,
    fail: bool,
}

impl IntoInfo for ProbeInfo {
    fn into_info(self) -> GymnasiumResult<Info> {
        self.trace.borrow_mut().calls.push("into_info");
        if self.fail {
            Err(GymnasiumError::ValueError("info conversion refused".into()))
        } else {
            Ok(Info::new())
        }
    }
}

struct BoundaryEnv {
    space: BoxSpace<f32>,
    trace: Rc<RefCell<BoundaryTrace>>,
    fail_provider: Option<EnvironmentOperation>,
    fail_info: bool,
    fail_preflight: bool,
}

impl BoundaryEnv {
    fn mutate(
        &mut self,
        call: &'static str,
        operation: EnvironmentOperation,
    ) -> GymnasiumResult<()> {
        let mut trace = self.trace.borrow_mut();
        trace.calls.push(call);
        trace.mutations += 1;
        if self.fail_provider == Some(operation) {
            Err(GymnasiumError::ValueError(format!(
                "{call} provider refused"
            )))
        } else {
            Ok(())
        }
    }

    fn info(&self) -> ProbeInfo {
        ProbeInfo {
            trace: Rc::clone(&self.trace),
            fail: self.fail_info,
        }
    }

    fn reset_result(&mut self, call: &'static str) -> GymnasiumResult<ResetReturn<Self>> {
        self.mutate(call, EnvironmentOperation::Reset)?;
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: self.info(),
        })
    }
}

impl Env for BoundaryEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = ScalarInfoConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ProbeInfo;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.space
    }

    fn new(_: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
            trace: Rc::new(RefCell::new(BoundaryTrace::default())),
            fail_provider: None,
            fail_info: false,
            fail_preflight: false,
        })
    }

    fn step(&mut self, action: ArrayF32) -> GymnasiumResult<StepReturn<Self>> {
        self.mutate("step", EnvironmentOperation::Step)?;
        Ok(StepReturn {
            observation: action,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: self.info(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.reset_result("reset")
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>> {
        assert_eq!(options.seed(), Some(73));
        self.reset_result("reset_with")
    }

    fn preflight_reset_with(&self, options: &ResetOptions) -> GymnasiumResult<()> {
        let mut trace = self.trace.borrow_mut();
        trace.calls.push("preflight_reset_with");
        trace.preflight_calls += 1;
        trace.preflight_seed = options.seed();
        trace.preflight_info = options.info().clone();
        if self.fail_preflight {
            Err(GymnasiumError::ValueError("preflight refused".into()))
        } else {
            Ok(())
        }
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        self.mutate("render", EnvironmentOperation::Render)?;
        Ok(RenderOutput::None)
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.mutate("close", EnvironmentOperation::Close)
    }
}

#[derive(Clone, Copy, Debug)]
enum BoundaryCall {
    Step,
    Reset,
    ResetWith,
    Render,
    Close,
}

impl BoundaryCall {
    fn name(self) -> &'static str {
        match self {
            Self::Step => "step",
            Self::Reset => "reset",
            Self::ResetWith => "reset_with",
            Self::Render => "render",
            Self::Close => "close",
        }
    }

    fn operation(self) -> EnvironmentOperation {
        match self {
            Self::Step => EnvironmentOperation::Step,
            Self::Reset | Self::ResetWith => EnvironmentOperation::Reset,
            Self::Render => EnvironmentOperation::Render,
            Self::Close => EnvironmentOperation::Close,
        }
    }

    fn invoke(self, env: &mut BoxDynEnv<f32, ArrayF32, f32, ArrayF32, f32>) -> GymnasiumResult<()> {
        match self {
            Self::Step => env.step(array(vec![0.0])).map(|_| ()),
            Self::Reset => env.reset().map(|_| ()),
            Self::ResetWith => env
                .reset_with(ResetOptions::new().with_seed(73))
                .map(|_| ()),
            Self::Render => env.render().map(|_| ()),
            Self::Close => env.close(),
        }
    }
}

fn assert_boundary_error(error: GymnasiumError, expected: EnvironmentOperation, message: &str) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation,
            disposition,
            source,
        } => {
            assert_eq!(operation, expected);
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
            assert!(matches!(*source, GymnasiumError::ValueError(ref value) if value == message));
        }
        other => panic!("unexpected boundary error: {other:?}"),
    }
}

#[test]
fn boxed_provider_failures_preserve_source_without_retries_or_automatic_cleanup() {
    for call in [
        BoundaryCall::Step,
        BoundaryCall::Reset,
        BoundaryCall::ResetWith,
        BoundaryCall::Render,
        BoundaryCall::Close,
    ] {
        let mut provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
        provider.fail_provider = Some(call.operation());
        let trace = Rc::clone(&provider.trace);
        let mut env = provider.boxed_dyn();
        let error = call.invoke(&mut env).unwrap_err();
        assert_boundary_error(
            error,
            call.operation(),
            &format!("{} provider refused", call.name()),
        );
        assert_eq!(trace.borrow().mutations, 1);
        assert_eq!(trace.borrow().calls, [call.name()]);
        if !matches!(call, BoundaryCall::Close) {
            env.close().unwrap();
            assert_eq!(trace.borrow().calls, [call.name(), "close"]);
            assert_eq!(trace.borrow().mutations, 2);
        }
    }
}

#[test]
fn boxed_preflight_forwards_options_once_without_reset_or_error_wrapping() {
    let options = ResetOptions::new()
        .with_seed(73)
        .with_info(BTreeMap::from([(
            "difficulty".to_string(),
            InfoValue::String("hard".to_string()),
        )]));

    let provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
    let trace = Rc::clone(&provider.trace);
    let env = provider.boxed_dyn();
    env.preflight_reset_with(&options).unwrap();
    {
        let trace = trace.borrow();
        assert_eq!(trace.preflight_calls, 1);
        assert_eq!(trace.preflight_seed, Some(73));
        assert_eq!(trace.preflight_info, options.info().clone());
        assert_eq!(trace.mutations, 0);
        assert_eq!(trace.calls, ["preflight_reset_with"]);
    }

    let mut provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
    provider.fail_preflight = true;
    let trace = Rc::clone(&provider.trace);
    let env = provider.boxed_dyn();
    match env.preflight_reset_with(&options).unwrap_err() {
        GymnasiumError::ValueError(message) => assert_eq!(message, "preflight refused"),
        other => panic!("preflight error was changed: {other:?}"),
    }
    let trace = trace.borrow();
    assert_eq!(trace.preflight_calls, 1);
    assert_eq!(trace.preflight_seed, Some(73));
    assert_eq!(trace.preflight_info, options.info().clone());
    assert_eq!(trace.mutations, 0);
    assert_eq!(trace.calls, ["preflight_reset_with"]);
}

struct ManualDynEnv {
    space: BoxSpace<f32>,
    resets: usize,
}

impl DynEnv<f32, ArrayF32, f32, ArrayF32, f32> for ManualDynEnv {
    fn action_space(&self) -> &dyn gymnasium_core::Space<f32, ArrayF32> {
        &self.space
    }

    fn observation_space(&self) -> &dyn gymnasium_core::Space<f32, ArrayF32> {
        &self.space
    }

    fn step(&mut self, action: ArrayF32) -> GymnasiumResult<DynStepReturn<ArrayF32, f32>> {
        Ok(DynStepReturn {
            observation: action,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<DynResetReturn<ArrayF32>> {
        self.resets += 1;
        Ok(DynResetReturn {
            observation: array(vec![0.0]),
            info: Info::new(),
        })
    }

    fn reset_with(&mut self, _options: ResetOptions) -> GymnasiumResult<DynResetReturn<ArrayF32>> {
        self.reset()
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }

    fn render_fps(&self) -> Option<u32> {
        None
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

#[test]
fn manual_dyn_env_can_use_default_noop_preflight() {
    let env = ManualDynEnv {
        space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap(),
        resets: 0,
    };
    env.preflight_reset_with(&ResetOptions::new().with_seed(73))
        .unwrap();
    assert_eq!(env.resets, 0);
}

#[test]
fn boxed_conversion_failures_preserve_committed_provider_state_and_explicit_cleanup() {
    for call in [
        BoundaryCall::Step,
        BoundaryCall::Reset,
        BoundaryCall::ResetWith,
    ] {
        let mut provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
        provider.fail_info = true;
        let trace = Rc::clone(&provider.trace);
        let mut env = provider.boxed_dyn();
        assert_boundary_error(
            call.invoke(&mut env).unwrap_err(),
            call.operation(),
            "info conversion refused",
        );
        assert_eq!(trace.borrow().mutations, 1);
        assert_eq!(trace.borrow().calls, [call.name(), "into_info"]);
        env.close().unwrap();
        assert_eq!(trace.borrow().calls, [call.name(), "into_info", "close"]);
        assert_eq!(trace.borrow().mutations, 2);
    }
}

#[test]
fn boxed_conversion_and_cleanup_errors_remain_separately_observable() {
    let mut provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
    provider.fail_info = true;
    provider.fail_provider = Some(EnvironmentOperation::Close);
    let trace = Rc::clone(&provider.trace);
    let mut env = provider.boxed_dyn();
    assert_boundary_error(
        BoundaryCall::Step.invoke(&mut env).unwrap_err(),
        EnvironmentOperation::Step,
        "info conversion refused",
    );
    assert_boundary_error(
        env.close().unwrap_err(),
        EnvironmentOperation::Close,
        "close provider refused",
    );
    assert_eq!(trace.borrow().calls, ["step", "into_info", "close"]);
    assert_eq!(trace.borrow().mutations, 2);
}

#[test]
fn erased_conversion_failure_occurs_after_checked_reset_without_hidden_recovery() {
    let mut provider = BoundaryEnv::new(ScalarInfoConfig).unwrap();
    provider.fail_info = true;
    let trace = Rc::clone(&provider.trace);
    let mut checked = provider.checked();
    let result = <_ as DynEnv<f32, ArrayF32, f32, ArrayF32, f32>>::reset(&mut checked);
    assert_boundary_error(
        result.unwrap_err(),
        EnvironmentOperation::Reset,
        "info conversion refused",
    );
    assert_eq!(checked.state(), gymnasium_core::EnvLifecycleState::Ready);
    assert_eq!(trace.borrow().mutations, 1);
    Env::close(&mut checked).unwrap();
    assert_eq!(trace.borrow().calls, ["reset", "into_info", "close"]);
}
