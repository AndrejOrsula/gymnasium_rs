//! `check_vector_env` acceptance plus the `VectorResetReturn`/`VectorStepReturn` validator: malformed lengths, payloads, shapes, and per-autoreset-mode mask rules.

use gymnasium_core::space::{BoxSpace, DiscreteSpace, Space, SpaceCheck, SpaceSampleUniform};
use gymnasium_core::{
    BatchSpace, CheckOptions, EnvCheckMode, GymnasiumError, GymnasiumResult, RenderOutput,
    VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorResetReturn, VectorStepReturn,
    env as core_env,
};
use ndarray::{Array, IxDyn};
use rand::rngs::StdRng;
use std::cell::Cell;

use crate::{Act, NativeCounterVectorEnv, Obs};

#[test]
fn check_vector_env_accepts_sync_and_native_implementations() {
    let mut sync = crate::sync_env(10, VectorAutoResetMode::NextStep);
    let sync_report =
        core_env::check_vector_env(&mut sync, CheckOptions::strict().with_seed(13)).unwrap();
    assert!(sync_report.is_ok());

    let mut native = NativeCounterVectorEnv::new(3, 10, VectorAutoResetMode::SameStep).unwrap();
    let native_report =
        core_env::check_vector_env(&mut native, CheckOptions::strict().with_seed(21)).unwrap();
    assert!(native_report.is_ok());
}

#[test]
fn vector_return_validator_rejects_malformed_lengths_payloads_and_shapes() {
    let mut env = crate::sync_env(10, VectorAutoResetMode::Disabled);
    let mut reset = env.reset(VectorResetOptions::new()).unwrap();
    reset.reset_mask = vec![false, false];
    reset.validate_for(&env).unwrap();
    reset.observations = Array::from_shape_vec(IxDyn(&[1, 2]), vec![0.0, 0.0]).unwrap();
    assert!(reset.validate_for(&env).is_err());

    let mut step = env.step(crate::actions(&[0, 1])).unwrap();
    step.rewards.pop();
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(crate::actions(&[0, 1])).unwrap();
    step.final_observations = Some(step.observations.clone());
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(crate::actions(&[0, 1])).unwrap();
    step.observations = Array::from_shape_vec(IxDyn(&[1, 2]), vec![0.0, 0.0]).unwrap();
    assert!(step.validate_for(&env).is_err());

    let mut same_step = crate::sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut terminal = same_step.step(crate::actions(&[0, 1])).unwrap();
    terminal.final_observations = None;
    assert!(terminal.validate_for(&same_step).is_err());
}

#[test]
fn vector_return_validator_enforces_each_autoreset_mode() {
    let mut disabled = crate::sync_env(10, VectorAutoResetMode::Disabled);
    disabled.reset(VectorResetOptions::new()).unwrap();
    let mut disabled_step = disabled.step(crate::actions(&[0, 1])).unwrap();
    disabled_step.auto_reset_mask[0] = true;
    assert!(disabled_step.validate_for(&disabled).is_err());

    let mut next_step = crate::sync_env(1, VectorAutoResetMode::NextStep);
    next_step.reset(VectorResetOptions::new()).unwrap();
    let mut next_terminal = next_step.step(crate::actions(&[0, 1])).unwrap();
    next_terminal.auto_reset_mask[0] = true;
    assert!(next_terminal.validate_for(&next_step).is_err());

    let mut same_step = crate::sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut same_terminal = same_step.step(crate::actions(&[0, 1])).unwrap();
    same_terminal.auto_reset_mask[0] = false;
    assert!(same_terminal.validate_for(&same_step).is_err());
}

#[test]
fn worker_steps_rejects_oversized_expected_width_before_reserving() {
    let mut env = crate::sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let step = env.step(crate::actions(&[0, 1])).unwrap();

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
    let report =
        core_env::check_vector_env(&mut env, CheckOptions::warning().with_seed(55)).unwrap();
    assert_eq!(report.issues(), []);
    assert_eq!(CheckOptions::warning().mode, EnvCheckMode::Warn);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    ResetFailure,
    ResetShape,
    ResetLengths,
    PartialReset,
    StepFailure,
    StepShape,
    StepLengths,
    MissingFinal,
    MissingFinalMask,
    UnexpectedFinal,
    FinalShape,
    FinalBounds,
    UnexpectedAutoReset,
    MissingAutoReset,
    FinalWithoutDone,
}

#[derive(Clone)]
struct CountingObservationSpace {
    inner: BatchSpace<BoxSpace<f32>>,
    checks: Cell<usize>,
}

impl Space<f32, Obs> for CountingObservationSpace {
    fn shape(&self) -> &[usize] {
        <BatchSpace<BoxSpace<f32>> as Space<f32, Obs>>::shape(&self.inner)
    }

    fn contains(&self, value: &Obs) -> bool {
        self.inner.contains(value)
    }

    fn check(&self, value: &Obs) -> SpaceCheck {
        self.checks.set(self.checks.get() + 1);
        self.inner.check(value)
    }
}

#[derive(Clone)]
struct TestActionSpace {
    inner: BatchSpace<DiscreteSpace>,
    invalid_samples: bool,
}

impl Space<usize, Act> for TestActionSpace {
    fn shape(&self) -> &[usize] {
        <BatchSpace<DiscreteSpace> as Space<usize, Act>>::shape(&self.inner)
    }

    fn contains(&self, value: &Act) -> bool {
        self.inner.contains(value)
    }

    fn check(&self, value: &Act) -> SpaceCheck {
        self.inner.check(value)
    }
}

impl SpaceSampleUniform<usize, Act> for TestActionSpace {
    fn sample(&self, rng: &mut StdRng) -> GymnasiumResult<Act> {
        if self.invalid_samples {
            Ok(crate::actions(&[99, 99]))
        } else {
            self.inner.sample(rng)
        }
    }
}

struct FaultVector {
    inner: NativeCounterVectorEnv,
    observation_space: CountingObservationSpace,
    action_space: TestActionSpace,
    fault: Fault,
    fail_close: bool,
    reset_calls: usize,
    step_calls: usize,
    render_calls: usize,
    active_render_calls: usize,
    close_calls: usize,
}

impl FaultVector {
    fn new(fault: Fault, mode: VectorAutoResetMode, terminal_at: usize) -> Self {
        let inner = NativeCounterVectorEnv::new(2, terminal_at, mode).unwrap();
        Self {
            observation_space: CountingObservationSpace {
                inner: inner.batched_observation_space.clone(),
                checks: Cell::new(0),
            },
            action_space: TestActionSpace {
                inner: inner.batched_action_space.clone(),
                invalid_samples: false,
            },
            inner,
            fault,
            fail_close: false,
            reset_calls: 0,
            step_calls: 0,
            render_calls: 0,
            active_render_calls: 0,
            close_calls: 0,
        }
    }
}

impl VectorEnv for FaultVector {
    type DType = f32;
    type TensorLike = Obs;
    type BatchedTensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type BatchedActionTensorLike = Act;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = TestActionSpace;
    type BatchedObservationSpace = CountingObservationSpace;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        self.inner.num_envs()
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.inner.auto_reset_mode()
    }

    fn action_space(&self) -> &Self::ActionSpace {
        self.inner.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.inner.observation_space()
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.observation_space
    }

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>> {
        self.reset_calls += 1;
        let reset = self.inner.reset(options)?;
        let mut reset: VectorResetReturn<Self> = VectorResetReturn {
            observations: reset.observations,
            infos: reset.infos,
            reset_mask: reset.reset_mask,
        };
        match self.fault {
            Fault::ResetFailure => {
                return Err(GymnasiumError::ValueError("injected reset failure".into()));
            }
            Fault::ResetShape => {
                reset.observations = Array::zeros(IxDyn(&[1, 2]));
            }
            Fault::ResetLengths => {
                reset.reset_mask.pop();
            }
            Fault::PartialReset => reset.reset_mask[0] = false,
            _ => {}
        }
        Ok(reset)
    }

    fn step(&mut self, action: Act) -> GymnasiumResult<VectorStepReturn<Self>> {
        self.step_calls += 1;
        let step = self.inner.step(action)?;
        let mut step: VectorStepReturn<Self> = VectorStepReturn {
            observations: step.observations,
            rewards: step.rewards,
            terminations: step.terminations,
            truncations: step.truncations,
            infos: step.infos,
            auto_reset_mask: step.auto_reset_mask,
            final_observation_mask: step.final_observation_mask,
            final_observations: step.final_observations,
            final_infos: step.final_infos,
        };
        match self.fault {
            Fault::StepFailure => {
                return Err(GymnasiumError::ValueError("injected step failure".into()));
            }
            Fault::StepShape => step.observations = Array::zeros(IxDyn(&[1, 2])),
            Fault::StepLengths => {
                step.rewards.pop();
            }
            Fault::MissingFinal => step.final_observations = None,
            Fault::MissingFinalMask => step.final_observation_mask[0] = false,
            Fault::UnexpectedFinal => step.final_observations = Some(step.observations.clone()),
            Fault::FinalShape => {
                step.final_observations = Some(Array::zeros(IxDyn(&[1, 2])));
            }
            Fault::FinalBounds => {
                step.final_observations = Some(Array::from_elem(IxDyn(&[2, 1]), 1001.0));
            }
            Fault::UnexpectedAutoReset => step.auto_reset_mask[0] = true,
            Fault::MissingAutoReset => step.auto_reset_mask[0] = false,
            Fault::FinalWithoutDone => {
                step.final_observation_mask[0] = true;
                step.final_observations = Some(step.observations.clone());
            }
            _ => {}
        }
        Ok(step)
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        self.render_calls += 1;
        if !self.inner.closed {
            self.active_render_calls += 1;
        }
        self.inner.render()
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.close_calls += 1;
        self.inner.close()?;
        if self.fail_close {
            Err(GymnasiumError::ValueError("injected close failure".into()))
        } else {
            Ok(())
        }
    }
}

#[test]
fn checker_uses_complete_step_validation_before_rendering() {
    use VectorAutoResetMode::{Disabled, NextStep, SameStep};
    for (fault, mode, terminal_at, label) in [
        (Fault::MissingFinal, SameStep, 1, "step_contract"),
        (Fault::MissingFinalMask, SameStep, 1, "step_contract"),
        (Fault::UnexpectedFinal, NextStep, 10, "step_contract"),
        (Fault::FinalShape, SameStep, 1, "step_contract"),
        (Fault::FinalBounds, SameStep, 1, "step_contract"),
        (Fault::UnexpectedAutoReset, Disabled, 10, "step_contract"),
        (Fault::UnexpectedAutoReset, NextStep, 1, "step_contract"),
        (Fault::UnexpectedAutoReset, SameStep, 10, "step_contract"),
        (Fault::MissingAutoReset, SameStep, 1, "step_contract"),
        (Fault::FinalWithoutDone, NextStep, 10, "step_contract"),
        (Fault::StepShape, NextStep, 10, "step_observation_space"),
        (Fault::StepLengths, NextStep, 10, "step_lengths"),
    ] {
        let mut producer = FaultVector::new(fault, mode, terminal_at);
        producer.reset(VectorResetOptions::new()).unwrap();
        let step = producer.step(crate::actions(&[0, 1])).unwrap();
        let expected_error = step.validate_for(&producer).unwrap_err().to_string();

        let mut env = FaultVector::new(fault, mode, terminal_at);
        let report = core_env::check_vector_env(&mut env, CheckOptions::warning()).unwrap();
        assert_eq!(report.issues().len(), 1, "{fault:?}: {report:?}");
        assert_eq!(report.issues()[0].check, label, "{fault:?}");
        assert!(
            report.issues()[0].message.contains(&expected_error),
            "{fault:?}"
        );
        assert_eq!(env.active_render_calls, 0, "{fault:?}");
        assert_eq!(env.close_calls, 1, "{fault:?}");
        assert_eq!(env.step_calls, 3, "{fault:?}");

        let mut strict = FaultVector::new(fault, mode, terminal_at);
        let error = core_env::check_vector_env(&mut strict, CheckOptions::strict()).unwrap_err();
        assert!(error.to_string().contains(label), "{fault:?}: {error}");
        assert_eq!(strict.close_calls, 1, "{fault:?}");
        assert_eq!(strict.active_render_calls, 0, "{fault:?}");
    }
}

#[test]
fn failed_or_invalid_checker_reset_skips_active_step_and_render() {
    for (fault, label) in [
        (Fault::ResetFailure, "reset"),
        (Fault::ResetShape, "reset_observation_space"),
        (Fault::ResetLengths, "reset_lengths"),
        (Fault::PartialReset, "reset_mask"),
    ] {
        for options in [CheckOptions::warning(), CheckOptions::strict()] {
            let mut env = FaultVector::new(fault, VectorAutoResetMode::NextStep, 10);
            let result = core_env::check_vector_env(&mut env, options);
            if options.mode == EnvCheckMode::Warn {
                let report = result.unwrap();
                assert_eq!(report.issues().len(), 1, "{fault:?}: {report:?}");
                assert_eq!(report.issues()[0].check, label, "{fault:?}");
            } else {
                assert!(result.unwrap_err().to_string().contains(label), "{fault:?}");
            }
            assert_eq!(
                env.step_calls, 2,
                "{fault:?}: only before-reset and post-close probes"
            );
            assert_eq!(env.active_render_calls, 0, "{fault:?}");
            assert_eq!(env.render_calls, 1, "{fault:?}: only the post-close probe");
            assert_eq!(env.reset_calls, 2, "{fault:?}");
            assert_eq!(env.close_calls, 1, "{fault:?}");
        }
    }
}

#[test]
fn failed_checker_step_skips_render_but_still_closes() {
    for options in [CheckOptions::warning(), CheckOptions::strict()] {
        let mut env = FaultVector::new(Fault::StepFailure, VectorAutoResetMode::NextStep, 10);
        let result = core_env::check_vector_env(&mut env, options);
        if options.mode == EnvCheckMode::Warn {
            let report = result.unwrap();
            assert_eq!(report.issues().len(), 1);
            assert_eq!(report.issues()[0].check, "step_after_reset");
        } else {
            assert!(result.unwrap_err().to_string().contains("step_after_reset"));
        }
        assert_eq!(env.active_render_calls, 0);
        assert_eq!(env.step_calls, 3);
        assert_eq!(env.close_calls, 1);
    }
}

#[test]
fn checker_preserves_primary_and_close_failures_without_post_close_probes() {
    for options in [CheckOptions::warning(), CheckOptions::strict()] {
        let mut env = FaultVector::new(Fault::ResetFailure, VectorAutoResetMode::NextStep, 10);
        env.fail_close = true;
        let result = core_env::check_vector_env(&mut env, options);
        if options.mode == EnvCheckMode::Warn {
            let report = result.unwrap();
            let labels: Vec<_> = report.issues().iter().map(|issue| issue.check).collect();
            assert_eq!(labels, ["reset", "close"]);
        } else {
            assert!(result.unwrap_err().to_string().contains("reset"));
        }
        assert_eq!(env.reset_calls, 1);
        assert_eq!(env.step_calls, 1);
        assert_eq!(env.render_calls, 0);
        assert_eq!(env.close_calls, 1);
    }
}

#[test]
fn checker_validates_each_observation_tensor_once_in_all_modes() {
    for mode in [
        VectorAutoResetMode::Disabled,
        VectorAutoResetMode::NextStep,
        VectorAutoResetMode::SameStep,
    ] {
        for (terminal_at, expected_checks) in [(1, 3), (10, 2)] {
            let mut env = FaultVector::new(Fault::None, mode, terminal_at);
            let report = core_env::check_vector_env(&mut env, CheckOptions::strict()).unwrap();
            assert!(report.is_ok());
            assert_eq!(
                env.observation_space.checks.get(),
                expected_checks,
                "{mode:?}"
            );
            assert_eq!(env.active_render_calls, 1);
            assert_eq!(env.close_calls, 1);
        }
    }
}

#[test]
fn checker_never_forwards_rejected_sampled_vector_actions() {
    for options in [CheckOptions::warning(), CheckOptions::strict()] {
        let mut env = FaultVector::new(Fault::None, VectorAutoResetMode::NextStep, 10);
        env.action_space.invalid_samples = true;
        let result = core_env::check_vector_env(&mut env, options);
        if options.mode == EnvCheckMode::Warn {
            let report = result.unwrap();
            let labels: Vec<_> = report.issues().iter().map(|issue| issue.check).collect();
            assert_eq!(
                labels,
                [
                    "sample_before_reset",
                    "sample_after_reset",
                    "sample_before_close"
                ]
            );
        } else {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("sample_before_reset")
            );
        }
        assert_eq!(env.step_calls, 0);
        assert_eq!(env.close_calls, 1);
    }
}
