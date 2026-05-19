#![cfg(feature = "ndarray")]

use gymnasium_core::{
    check_env,
    space::{BoxSpace, SpaceSampleUniform},
    Env, EnvCheckOptions, EnvCheckReport, EnvConfig, EnvExt, EnvLifecycleState, GymnasiumResult,
    RenderOutput, ResetReturn, StepReturn,
};

type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data).expect("valid test array")
}

struct LooseTerminalEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    steps: usize,
}

#[derive(Clone, Copy)]
struct LooseTerminalConfig;

impl EnvConfig for LooseTerminalConfig {}

impl Env for LooseTerminalEnv {
    type DType = f32;
    type TensorLike = ArrayF32;
    type ActionDType = f32;
    type ActionTensorLike = ArrayF32;
    type Config = LooseTerminalConfig;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = ();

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

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.steps += 1;
        Ok(StepReturn {
            observation: array(vec![self.steps as f32]),
            reward: 1.0,
            terminated: true,
            truncated: false,
            info: (),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.steps = 0;
        Ok(ResetReturn {
            observation: array(vec![0.0]),
            info: (),
        })
    }

    fn render(&mut self) -> GymnasiumResult<Box<dyn RenderOutput>> {
        Ok(Box::new(String::from("frame")))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }
}

fn action(env: &LooseTerminalEnv) -> ArrayF32 {
    env.action_space().sample_seeded(7).unwrap()
}

fn has_issue(report: &EnvCheckReport, check: &str) -> bool {
    report.issues().iter().any(|issue| issue.check == check)
}

fn error_string<T>(result: GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => panic!("expected lifecycle error"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn checked_env_reports_explicit_lifecycle_errors() {
    let env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
    let mut env = env.checked();

    assert_eq!(env.state(), EnvLifecycleState::NeedsReset);
    assert!(error_string(env.step(array(vec![0.0]))).contains("step called before reset"));

    env.reset().unwrap();
    assert_eq!(env.state(), EnvLifecycleState::Ready);

    let step = env.step(array(vec![0.0])).unwrap();
    assert!(step.terminated);
    assert_eq!(
        env.state(),
        EnvLifecycleState::EpisodeDone {
            terminated: true,
            truncated: false
        }
    );
    assert!(error_string(env.step(array(vec![0.0]))).contains("call reset first"));

    env.reset().unwrap();
    let close_action = action(env.inner());
    env.close().unwrap();
    env.close().unwrap();
    assert_eq!(env.state(), EnvLifecycleState::Closed);

    assert!(error_string(env.reset()).contains("reset called after close"));
    assert!(error_string(env.render()).contains("render called after close"));
    assert!(error_string(env.step(close_action)).contains("step called after close"));
}

#[test]
fn check_env_warning_mode_reports_raw_lifecycle_issues() {
    let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();

    let report = check_env(&mut env, EnvCheckOptions::warning().with_seed(11)).unwrap();

    assert!(has_issue(&report, "step_before_reset"));
    assert!(has_issue(&report, "step_after_done"));
    assert!(has_issue(&report, "reset_after_close"));
    assert!(has_issue(&report, "render_after_close"));
    assert!(has_issue(&report, "step_after_close"));
}

#[test]
fn check_env_strict_mode_fails_on_raw_lifecycle_issues() {
    let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();

    let error = check_env(&mut env, EnvCheckOptions::strict())
        .unwrap_err()
        .to_string();

    assert!(error.contains("Environment check failed"));
    assert!(error.contains("step_before_reset"));
}

#[test]
fn check_env_strict_mode_passes_checked_env() {
    let env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
    let mut env = env.checked();

    let report = check_env(&mut env, EnvCheckOptions::strict().with_seed(13)).unwrap();

    assert!(report.is_ok());
    assert_eq!(env.state(), EnvLifecycleState::Closed);
}
