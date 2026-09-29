//! Backend failures after worker mutation must leave the aggregate unusable until full reset.

use std::{borrow::Cow, cell::Cell, panic::AssertUnwindSafe};

use gymnasium_core::{
    Env, GymnasiumError, GymnasiumResult, Info, MutationDisposition, ResetReturn, StepReturn,
    SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorOperation, VectorResetOptions,
    backend::TensorLike,
    space::{BoxSpace, DiscreteSpace},
};

use crate::{Act, CounterConfig, CounterEnv, actions};

#[derive(Clone, Copy, Debug, PartialEq)]
enum Stage {
    BorrowedRead,
    OwnedRead,
    ConstructBatch,
    ValidateBatch,
}

const STAGES: [Stage; 4] = [
    Stage::BorrowedRead,
    Stage::OwnedRead,
    Stage::ConstructBatch,
    Stage::ValidateBatch,
];

thread_local! {
    // Construction has no existing tensor from which to inherit controls. Test-local state
    // also keeps faults independent across concurrent test threads.
    static FAULT: Cell<Option<(Stage, f32)>> = const { Cell::new(None) };
}

fn inject(stage: Stage, value: f32) {
    if FAULT.get() == Some((stage, value)) {
        FAULT.set(None);
        panic!("injected tensor {stage:?} failure for {value}");
    }
}

struct FaultTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
}

impl TensorLike<f32> for FaultTensor {
    fn shape(&self) -> Cow<'_, [usize]> {
        if self.shape.len() == 2 {
            inject(Stage::ValidateBatch, self.values[0]);
        }
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(shape: &[usize], values: Vec<f32>) -> GymnasiumResult<Self> {
        assert_eq!(shape.iter().product::<usize>(), values.len());
        if shape.len() == 2 {
            inject(Stage::ConstructBatch, values[0]);
        }
        Ok(Self {
            shape: shape.to_vec(),
            values,
        })
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        inject(Stage::OwnedRead, self.values[0]);
        Ok(self.values.clone())
    }

    fn with_host_read<R>(&self, read: impl FnOnce(&[f32]) -> R) -> GymnasiumResult<Option<R>> {
        if FAULT.get() == Some((Stage::OwnedRead, self.values[0])) {
            return Ok(None);
        }
        inject(Stage::BorrowedRead, self.values[0]);
        Ok(Some(read(&self.values)))
    }
}

struct FaultEnv(CounterEnv);

impl FaultEnv {
    fn observation(&self) -> FaultTensor {
        // Provider construction succeeds; faults are armed for aggregate backend calls.
        FaultTensor {
            shape: vec![1],
            values: vec![self.0.state.unwrap() as f32],
        }
    }
}

impl Env for FaultEnv {
    type DType = f32;
    type TensorLike = FaultTensor;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = CounterConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn new(config: Self::Config) -> GymnasiumResult<Self> {
        Ok(Self(CounterEnv::new(config)?))
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.0.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.0.observation_space
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        let reset = self.0.reset()?;
        Ok(ResetReturn {
            observation: self.observation(),
            info: reset.info,
        })
    }

    fn step(&mut self, action: Act) -> GymnasiumResult<StepReturn<Self>> {
        let step = self.0.step(action)?;
        Ok(StepReturn {
            observation: self.observation(),
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info,
        })
    }
}

fn vector(mode: VectorAutoResetMode, terminal_at: usize) -> SyncVectorEnv<FaultEnv> {
    SyncVectorEnv::from_envs(
        (0..3)
            .map(|worker_id| {
                FaultEnv::new(CounterConfig {
                    worker_id,
                    terminal_at,
                })
                .unwrap()
            })
            .collect(),
        mode,
    )
    .unwrap()
}

fn assert_failure<T>(
    result: std::thread::Result<GymnasiumResult<T>>,
    operation: VectorOperation,
    committed: &[usize],
) {
    let error = match result.expect("backend unwind must become a typed operation error") {
        Ok(_) => panic!("injected backend failure unexpectedly succeeded"),
        Err(error) => error,
    };
    match error {
        GymnasiumError::VectorOperationError {
            operation: actual,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(actual, operation);
            assert_eq!(failed_worker, None);
            assert_eq!(committed_workers, committed);
            assert_eq!(disposition, MutationDisposition::Poisoned);
            assert!(source.to_string().contains("injected tensor"), "{source}");
        }
        other => panic!("expected aggregate backend failure, got {other:?}"),
    }
}

fn assert_recovery(env: &mut SyncVectorEnv<FaultEnv>) {
    assert_eq!(FAULT.get(), None, "the intended backend fault was reached");
    assert_eq!(env.disposition(), MutationDisposition::Poisoned);
    let states = env
        .envs()
        .iter()
        .map(|worker| worker.0.state)
        .collect::<Vec<_>>();
    assert!(env.step(actions(&[0, 0, 0])).is_err());
    assert!(
        env.reset(VectorResetOptions::new().with_reset_mask([true, false, true]))
            .is_err()
    );
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.0.state)
            .collect::<Vec<_>>(),
        states
    );
    let reset = env
        .reset(VectorResetOptions::new())
        .expect("full reset recovers");
    assert_eq!(reset.observations.to_vec().unwrap(), [0.0; 3]);
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);
    env.step(actions(&[0, 0, 0])).expect("step after recovery");
}

#[test]
fn reset_backend_unwinds_report_all_committed_workers_and_require_full_recovery() {
    for stage in STAGES {
        for mask in [[true; 3], [true, false, true]] {
            let mut env = vector(VectorAutoResetMode::Disabled, 10);
            env.reset(VectorResetOptions::new()).unwrap();
            env.step(actions(&[0, 0, 0])).unwrap();
            FAULT.set(Some((stage, 0.0)));
            let result = std::panic::catch_unwind(AssertUnwindSafe(|| {
                env.reset(VectorResetOptions::new().with_reset_mask(mask))
            }));
            for (worker, reset) in env.envs().iter().zip(mask) {
                assert_eq!(worker.0.state, Some(usize::from(!reset)));
            }
            let committed = mask
                .iter()
                .enumerate()
                .filter_map(|(i, reset)| reset.then_some(i))
                .collect::<Vec<_>>();
            assert_failure(result, VectorOperation::Reset, &committed);
            assert_recovery(&mut env);
        }
    }
}

#[test]
fn primary_step_backend_unwinds_require_full_recovery() {
    for stage in STAGES {
        let mut env = vector(VectorAutoResetMode::Disabled, 10);
        env.reset(VectorResetOptions::new()).unwrap();
        FAULT.set(Some((stage, 1.0)));
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| env.step(actions(&[0, 0, 0]))));
        assert!(env.envs().iter().all(|worker| worker.0.state == Some(1)));
        assert_failure(result, VectorOperation::Step, &[0, 1, 2]);
        assert_recovery(&mut env);
    }
}

#[test]
fn same_step_final_backend_unwinds_keep_the_committed_reset_unpublished() {
    for stage in STAGES {
        let mut env = vector(VectorAutoResetMode::SameStep, 1);
        env.reset(VectorResetOptions::new()).unwrap();
        // Primary reset observations are zero. Only final observations carry one.
        FAULT.set(Some((stage, 1.0)));
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| env.step(actions(&[0, 0, 0]))));
        assert!(env.envs().iter().all(|worker| worker.0.state == Some(0)));
        assert_failure(result, VectorOperation::Step, &[0, 1, 2]);
        assert_eq!(env.autoreset_last_step(), [false; 3]);
        assert_recovery(&mut env);
    }
}

#[test]
fn next_step_reset_backend_unwinds_require_full_recovery() {
    for stage in STAGES {
        let mut env = vector(VectorAutoResetMode::NextStep, 1);
        env.reset(VectorResetOptions::new()).unwrap();
        env.step(actions(&[0, 0, 0])).unwrap();
        FAULT.set(Some((stage, 0.0)));
        let result = std::panic::catch_unwind(AssertUnwindSafe(|| env.step(actions(&[0, 0, 0]))));
        assert!(env.envs().iter().all(|worker| worker.0.state == Some(0)));
        assert_failure(result, VectorOperation::Step, &[0, 1, 2]);
        assert_recovery(&mut env);
    }
}
