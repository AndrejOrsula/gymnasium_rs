#![cfg(feature = "ndarray")]

use gymnasium_core::{space::BoxSpace, space::DiscreteSpace};
use gymnasium_core::{
    DynEnv, Env, EnvConfig, EnvironmentOperation, GymnasiumError, GymnasiumResult, Info, IntoInfo,
    MutationDisposition, RenderOutput, ResetReturn, StepReturn, WrappedEnv, Wrapper,
};
use ndarray::{arr0, Array, IxDyn};

type Observation = Array<f32, IxDyn>;
type Action = Array<usize, IxDyn>;

#[derive(Clone, Copy)]
struct TestConfig {
    fail_info_conversion: bool,
}

impl EnvConfig for TestConfig {}

struct FallibleInfo {
    fail: bool,
}

impl IntoInfo for FallibleInfo {
    fn into_info(self) -> GymnasiumResult<Info> {
        if self.fail {
            Err(GymnasiumError::ValueError(
                "injected info conversion failure".to_string(),
            ))
        } else {
            Ok(Info::new())
        }
    }
}

struct MutationEnv {
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    fail_info_conversion: bool,
    steps: usize,
    resets: usize,
}

impl Env for MutationEnv {
    type DType = f32;
    type TensorLike = Observation;
    type ActionDType = usize;
    type ActionTensorLike = Action;
    type Config = TestConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = FallibleInfo;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(config: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self {
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -100.0, 100.0)?,
            fail_info_conversion: config.fail_info_conversion,
            steps: 0,
            resets: 0,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        self.steps += 1;
        Ok(StepReturn {
            observation: Array::from_shape_vec(IxDyn(&[1]), vec![self.steps as f32])?,
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: FallibleInfo {
                fail: self.fail_info_conversion,
            },
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        self.resets += 1;
        Ok(ResetReturn {
            observation: Array::from_shape_vec(IxDyn(&[1]), vec![0.0])?,
            info: FallibleInfo {
                fail: self.fail_info_conversion,
            },
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }
}

fn assert_provider_unknown(error: GymnasiumError, expected_operation: EnvironmentOperation) {
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation,
            disposition,
            ..
        } => {
            assert_eq!(operation, expected_operation);
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
        }
        other => panic!("expected provider-state error, got {other:?}"),
    }
}

#[test]
fn dyn_step_conversion_failure_reports_provider_unknown_after_mutation() {
    let mut env = MutationEnv::new(TestConfig {
        fail_info_conversion: true,
    })
    .unwrap();

    let error = <MutationEnv as DynEnv<f32, Observation, usize, Action, f32>>::step(
        &mut env,
        arr0(0_usize).into_dyn(),
    )
    .err()
    .expect("conversion must fail");

    assert_eq!(env.steps, 1);
    assert_provider_unknown(error, EnvironmentOperation::Step);
}

#[test]
fn dyn_reset_conversion_failure_reports_provider_unknown_after_mutation() {
    let mut env = MutationEnv::new(TestConfig {
        fail_info_conversion: true,
    })
    .unwrap();

    let error = <MutationEnv as DynEnv<f32, Observation, usize, Action, f32>>::reset(&mut env)
        .err()
        .expect("conversion must fail");

    assert_eq!(env.resets, 1);
    assert_provider_unknown(error, EnvironmentOperation::Reset);
}

struct FailAfterStep;

impl Wrapper<MutationEnv> for FailAfterStep {
    fn post_step(&mut self, _env: &MutationEnv) -> GymnasiumResult<()> {
        Err(GymnasiumError::ValueError(
            "injected wrapper hook failure".to_string(),
        ))
    }
}

#[test]
fn wrapper_hook_failure_reports_provider_unknown_after_inner_step() {
    let env = MutationEnv::new(TestConfig {
        fail_info_conversion: false,
    })
    .unwrap();
    let mut wrapped = WrappedEnv::new(env).with_wrapper(FailAfterStep);

    let error = wrapped
        .step(arr0(0_usize).into_dyn())
        .err()
        .expect("wrapper hook must fail");

    assert_eq!(wrapped.inner().steps, 1);
    assert_provider_unknown(error, EnvironmentOperation::Step);
}
