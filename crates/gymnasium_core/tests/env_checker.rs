//! Integration tests for the public environment checker.

#![cfg(feature = "ndarray")]

use gymnasium_core::space::{BoxSpace, Space, SpaceCheck, SpaceSampleUniform};
use gymnasium_core::{
    CheckOptions, CheckReport, Env, EnvCheckMode, EnvConfig, EnvExt, EnvLifecycleState,
    GymnasiumError, GymnasiumResult, RenderOutput, ResetReturn, StepReturn, env as core_env,
};
use ndarray::{Array, IxDyn};
use rand::rngs::StdRng;

type ArrayF32 = Array<f32, IxDyn>;

fn array(data: Vec<f32>) -> ArrayF32 {
    Array::from_shape_vec(IxDyn(&[data.len()]), data).expect("valid test array")
}

struct LooseTerminalEnv {
    action_space: TestActionSpace,
    observation_space: BoxSpace<f32>,
    steps: usize,
    step_calls: usize,
    close_calls: usize,
    calls: Vec<&'static str>,
    fault: ScalarFault,
    fail_close: bool,
}

#[derive(Clone, Copy, Debug)]
enum ScalarFault {
    None,
    ResetShape,
    ResetBounds,
    ResetFailure,
    StepShape,
    StepBounds,
    StepFailure,
}

#[derive(Clone)]
struct TestActionSpace {
    inner: BoxSpace<f32>,
    invalid_samples: bool,
}

impl Space<f32, ArrayF32> for TestActionSpace {
    fn shape(&self) -> &[usize] {
        <BoxSpace<f32> as Space<f32, ArrayF32>>::shape(&self.inner)
    }

    fn contains(&self, value: &ArrayF32) -> bool {
        self.inner.contains(value)
    }

    fn check(&self, value: &ArrayF32) -> SpaceCheck {
        self.inner.check(value)
    }
}

impl SpaceSampleUniform<f32, ArrayF32> for TestActionSpace {
    fn sample(&self, rng: &mut StdRng) -> GymnasiumResult<ArrayF32> {
        if self.invalid_samples {
            Ok(array(vec![2.0]))
        } else {
            self.inner.sample(rng)
        }
    }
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
    type ActionSpace = TestActionSpace;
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
            action_space: TestActionSpace {
                inner: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                invalid_samples: false,
            },
            observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
            steps: 0,
            step_calls: 0,
            close_calls: 0,
            calls: Vec::new(),
            fault: ScalarFault::None,
            fail_close: false,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.steps += 1;
        self.step_calls += 1;
        self.calls.push("step");
        let observation = match self.fault {
            ScalarFault::StepShape => array(vec![0.0, 0.0]),
            ScalarFault::StepBounds => array(vec![11.0]),
            ScalarFault::StepFailure => {
                return Err(GymnasiumError::ValueError("injected step failure".into()));
            }
            _ => array(vec![self.steps as f32]),
        };
        Ok(StepReturn {
            observation,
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
        self.calls.push("reset");
        let observation = match self.fault {
            ScalarFault::ResetShape => array(vec![0.0, 0.0]),
            ScalarFault::ResetBounds => array(vec![11.0]),
            ScalarFault::ResetFailure => {
                return Err(GymnasiumError::ValueError("injected reset failure".into()));
            }
            _ => array(vec![0.0]),
        };
        Ok(ResetReturn {
            observation,
            info: (),
        })
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        self.calls.push("render");
        Ok(RenderOutput::text("frame"))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.close_calls += 1;
        self.calls.push("close");
        if self.fail_close {
            Err(GymnasiumError::ValueError("injected close failure".into()))
        } else {
            Ok(())
        }
    }
}

fn action(env: &LooseTerminalEnv) -> ArrayF32 {
    env.action_space()
        .sample_seeded(7)
        .expect("seeded test action should sample")
}

fn has_issue(report: &CheckReport, check: &str) -> bool {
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
    let env = LooseTerminalEnv::new(LooseTerminalConfig).expect("valid test environment");
    let mut env = env.checked();

    assert_eq!(env.state(), EnvLifecycleState::NeedsReset);
    assert!(error_string(env.step(array(vec![0.0]))).contains("step called before reset"));

    env.reset()
        .expect("checked environment should reset before lifecycle assertions");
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

    let report = core_env::check_env(&mut env, CheckOptions::warning().with_seed(11)).unwrap();

    assert!(has_issue(&report, "step_before_reset"));
    assert!(has_issue(&report, "step_after_done"));
    assert!(has_issue(&report, "reset_after_close"));
    assert!(has_issue(&report, "render_after_close"));
    assert!(has_issue(&report, "step_after_close"));
    assert_eq!(
        env.calls,
        [
            "step", "reset", "step", "step", "close", "reset", "render", "step"
        ]
    );
}

#[test]
fn check_env_strict_mode_fails_on_raw_lifecycle_issues() {
    let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();

    let error = core_env::check_env(&mut env, CheckOptions::strict())
        .unwrap_err()
        .to_string();

    assert!(error.contains("Environment check failed"));
    assert!(error.contains("step_before_reset"));
}

#[test]
fn check_env_strict_mode_passes_checked_env() {
    let env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
    let mut env = env.checked();

    let report = core_env::check_env(&mut env, CheckOptions::strict().with_seed(13)).unwrap();

    assert!(report.is_ok());
    assert_eq!(env.state(), EnvLifecycleState::Closed);
}

#[test]
fn checker_never_forwards_rejected_sampled_scalar_actions() {
    for options in [CheckOptions::warning(), CheckOptions::strict()] {
        let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
        env.action_space.invalid_samples = true;
        let result = core_env::check_env(&mut env, options);
        if options.mode == EnvCheckMode::Warn {
            let report = result.unwrap();
            for label in [
                "sample_action_before_reset",
                "sample_action_after_reset",
                "sample_action_before_close",
            ] {
                assert!(has_issue(&report, label));
            }
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("sample_action_before_reset")
            );
        }
        assert_eq!(env.step_calls, 0);
        assert_eq!(env.close_calls, 1);
    }
}

fn assert_checker_issue(result: GymnasiumResult<CheckReport>, mode: EnvCheckMode, label: &str) {
    if mode == EnvCheckMode::Warn {
        let report = result.unwrap();
        assert!(has_issue(&report, label), "{report:?}");
        assert!(!has_issue(&report, "step_after_done"), "{report:?}");
    } else {
        assert!(matches!(result, Err(GymnasiumError::EnvCheckError(_))));
    }
}

#[test]
fn invalid_scalar_reset_skips_normal_step_but_closes() {
    for fault in [ScalarFault::ResetShape, ScalarFault::ResetBounds] {
        for options in [CheckOptions::warning(), CheckOptions::strict()] {
            let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
            env.fault = fault;
            let result = core_env::check_env(&mut env, options);
            assert_checker_issue(result, options.mode, "reset_observation_space");
            assert_eq!(env.step_calls, 2, "{fault:?}");
            assert_eq!(env.close_calls, 1, "{fault:?}");
            assert_eq!(
                env.calls,
                ["step", "reset", "close", "reset", "render", "step"]
            );
        }
    }
}

#[test]
fn invalid_scalar_step_skips_terminal_probe_but_closes() {
    for fault in [ScalarFault::StepShape, ScalarFault::StepBounds] {
        for options in [CheckOptions::warning(), CheckOptions::strict()] {
            let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
            env.fault = fault;
            let result = core_env::check_env(&mut env, options);
            assert_checker_issue(result, options.mode, "step_observation_space");
            assert_eq!(env.step_calls, 3, "{fault:?}");
            assert_eq!(env.close_calls, 1, "{fault:?}");
            assert_eq!(
                env.calls,
                ["step", "reset", "step", "close", "reset", "render", "step"]
            );
        }
    }
}

#[test]
fn scalar_checker_result_failures_still_reach_cleanup() {
    for (fault, label, step_calls) in [
        (ScalarFault::ResetFailure, "reset", 2),
        (ScalarFault::StepFailure, "step_after_reset", 3),
    ] {
        for options in [CheckOptions::warning(), CheckOptions::strict()] {
            let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
            env.fault = fault;
            let result = core_env::check_env(&mut env, options);
            assert_checker_issue(result, options.mode, label);
            assert_eq!(env.step_calls, step_calls, "{fault:?}");
            assert_eq!(env.close_calls, 1, "{fault:?}");
        }
    }
}

#[test]
fn scalar_checker_retains_close_failure_and_suppresses_post_close_probes() {
    for (fault, label, step_calls) in [
        (ScalarFault::ResetShape, "reset_observation_space", 1),
        (ScalarFault::ResetFailure, "reset", 1),
        (ScalarFault::StepShape, "step_observation_space", 2),
        (ScalarFault::StepFailure, "step_after_reset", 2),
    ] {
        for options in [CheckOptions::warning(), CheckOptions::strict()] {
            let mut env = LooseTerminalEnv::new(LooseTerminalConfig).unwrap();
            env.fault = fault;
            env.fail_close = true;
            let result = core_env::check_env(&mut env, options);
            if options.mode == EnvCheckMode::Warn {
                assert!(has_issue(result.as_ref().unwrap(), "close"));
            }
            assert_checker_issue(result, options.mode, label);
            assert_eq!(env.step_calls, step_calls, "{fault:?}");
            assert_eq!(env.close_calls, 1, "{fault:?}");
            assert_eq!(env.calls.last(), Some(&"close"));
        }
    }
}
