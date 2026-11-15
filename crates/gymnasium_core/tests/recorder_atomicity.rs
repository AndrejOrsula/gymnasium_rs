//! Regression tests for atomic recorder publication and failure cleanup.
#![cfg(all(feature = "dataset", feature = "ndarray"))]

use std::borrow::Cow;

use gymnasium_core::backend::TensorLike;
use gymnasium_core::space::BoxSpace;
use gymnasium_core::{
    AutoResetMode, DatasetMetadata, Env, EnvConfig, GymnasiumError, GymnasiumResult, Info,
    RecorderOptions, RenderOutput, ResetReturn, ScalarTrajectoryRecorder, StepReturn,
    VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions, VectorResetReturn,
    VectorStepReturn, VectorTrajectoryRecorder,
};

const FAILURE: f32 = -999.0;

#[derive(Clone, Debug)]
struct FailingTensor {
    shape: Vec<usize>,
    values: Vec<f32>,
    fail: bool,
}

impl FailingTensor {
    fn single(value: f32) -> Self {
        Self {
            shape: vec![1],
            values: vec![value],
            fail: value == FAILURE,
        }
    }

    fn batch(values: [f32; 2]) -> Self {
        Self {
            shape: vec![2, 1],
            values: values.into(),
            fail: false,
        }
    }
}

impl TensorLike<f32> for FailingTensor {
    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(shape: &[usize], data: Vec<f32>) -> GymnasiumResult<Self> {
        Ok(Self {
            shape: shape.to_vec(),
            fail: shape == [1] && data.contains(&FAILURE),
            values: data,
        })
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<f32>> {
        if self.fail {
            Err(GymnasiumError::ValueError(
                "injected tensor conversion failure".to_string(),
            ))
        } else {
            Ok(self.values.clone())
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ScalarConfig;

impl EnvConfig for ScalarConfig {}

struct AtomicScalarEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
}

impl AtomicScalarEnv {
    fn spaces() -> GymnasiumResult<(BoxSpace<f32>, BoxSpace<f32>)> {
        Ok((
            BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
        ))
    }
}

impl Env for AtomicScalarEnv {
    type DType = f32;
    type TensorLike = FailingTensor;
    type ActionDType = f32;
    type ActionTensorLike = FailingTensor;
    type Config = ScalarConfig;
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

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self> {
        let (action_space, observation_space) = Self::spaces()?;
        Ok(Self {
            action_space,
            observation_space,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "test environment is not stepped".to_string(),
        ))
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "test environment is not reset".to_string(),
        ))
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        Ok(RenderOutput::None)
    }
}

struct AtomicVectorEnv {
    action_space: BoxSpace<f32>,
    observation_space: BoxSpace<f32>,
    batched_action_space: BoxSpace<f32>,
    batched_observation_space: BoxSpace<f32>,
    auto_reset_mode: VectorAutoResetMode,
}

impl AtomicVectorEnv {
    fn new(auto_reset_mode: VectorAutoResetMode) -> Self {
        Self {
            action_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0).unwrap(),
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0).unwrap(),
            batched_action_space: BoxSpace::new_identical_bounds(vec![2, 1], -1_000.0, 1_000.0)
                .unwrap(),
            batched_observation_space: BoxSpace::new_identical_bounds(
                vec![2, 1],
                -1_000.0,
                1_000.0,
            )
            .unwrap(),
            auto_reset_mode,
        }
    }
}

impl VectorEnv for AtomicVectorEnv {
    type DType = f32;
    type TensorLike = FailingTensor;
    type BatchedTensorLike = FailingTensor;
    type ActionDType = f32;
    type ActionTensorLike = FailingTensor;
    type BatchedActionTensorLike = FailingTensor;
    type ActionSpace = BoxSpace<f32>;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BoxSpace<f32>;
    type BatchedObservationSpace = BoxSpace<f32>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        2
    }

    fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn batched_action_space(&self) -> &Self::BatchedActionSpace {
        &self.batched_action_space
    }

    fn batched_observation_space(&self) -> &Self::BatchedObservationSpace {
        &self.batched_observation_space
    }

    fn reset(&mut self, _options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "test vector environment is not reset".to_string(),
        ))
    }

    fn step(
        &mut self,
        _actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>> {
        Err(GymnasiumError::ValueError(
            "test vector environment is not stepped".to_string(),
        ))
    }
}

fn infos() -> VectorInfo {
    VectorInfo::from_infos([Info::new(), Info::new()])
}

fn reset_return(observations: FailingTensor) -> VectorResetReturn<AtomicVectorEnv> {
    VectorResetReturn {
        observations,
        infos: infos(),
        reset_mask: vec![true, true],
    }
}

fn step_return(
    observations: FailingTensor,
    final_observations: Option<FailingTensor>,
    terminations: [bool; 2],
    auto_reset_mask: [bool; 2],
    final_observation_mask: [bool; 2],
) -> VectorStepReturn<AtomicVectorEnv> {
    VectorStepReturn {
        observations,
        rewards: vec![1.0, 1.0],
        terminations: terminations.into(),
        truncations: vec![false, false],
        infos: infos(),
        auto_reset_mask: auto_reset_mask.into(),
        final_observation_mask: final_observation_mask.into(),
        final_observations,
        final_infos: infos(),
    }
}

fn scalar_recorder() -> ScalarTrajectoryRecorder<AtomicScalarEnv> {
    ScalarTrajectoryRecorder::new(RecorderOptions::new())
}

fn vector_recorder() -> VectorTrajectoryRecorder<f32, f32, f32> {
    VectorTrajectoryRecorder::new(2, RecorderOptions::new())
}

fn same_step_vector_recorder() -> VectorTrajectoryRecorder<f32, f32, f32> {
    VectorTrajectoryRecorder::new(
        2,
        RecorderOptions::new().with_auto_reset_mode(AutoResetMode::SameStep),
    )
}

#[test]
fn scalar_reset_conversion_failure_keeps_active_episode() {
    let mut recorder = scalar_recorder();
    recorder
        .record_reset(&FailingTensor::single(0.0), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &FailingTensor::single(0.0),
            &FailingTensor::single(1.0),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();

    let error = recorder
        .record_reset(&FailingTensor::single(FAILURE), &Info::new())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected tensor conversion failure")
    );

    recorder
        .record_step(
            &FailingTensor::single(1.0),
            &FailingTensor::single(2.0),
            2.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("scalar", "test"));

    assert_eq!(batch.len(), 1);
    assert_eq!(batch.episodes()[0].len(), 2);
    assert_eq!(batch.episodes()[0].reset().observation().values(), &[0.0]);
}

#[test]
fn scalar_step_conversion_failure_does_not_append_transition() {
    let mut recorder = scalar_recorder();
    recorder
        .record_reset(&FailingTensor::single(0.0), &Info::new())
        .unwrap();
    recorder
        .record_step(
            &FailingTensor::single(0.0),
            &FailingTensor::single(1.0),
            1.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap();

    let error = recorder
        .record_step(
            &FailingTensor::single(FAILURE),
            &FailingTensor::single(2.0),
            2.0,
            false,
            false,
            &Info::new(),
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected tensor conversion failure")
    );

    recorder
        .record_step(
            &FailingTensor::single(3.0),
            &FailingTensor::single(3.0),
            3.0,
            true,
            false,
            &Info::new(),
        )
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("scalar", "test"));

    assert_eq!(batch.len(), 1);
    assert_eq!(batch.episodes()[0].len(), 2);
    assert_eq!(
        batch.episodes()[0].transitions()[1].observation().values(),
        &[3.0]
    );
}

#[test]
fn vector_reset_conversion_failure_keeps_all_workers_unchanged() {
    let env = AtomicVectorEnv::new(VectorAutoResetMode::Disabled);
    let mut recorder = vector_recorder();
    recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([0.0, 10.0])))
        .unwrap();

    let error = recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([20.0, FAILURE])))
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected tensor conversion failure")
    );

    let step = step_return(
        FailingTensor::batch([1.0, 11.0]),
        None,
        [true, true],
        [false, false],
        [false, false],
    );
    recorder
        .record_step(&env, &FailingTensor::batch([0.0, 0.0]), &step)
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "test"));

    assert_eq!(batch.len(), 2);
    assert_eq!(batch.episodes()[0].worker_index(), Some(0));
    assert_eq!(batch.episodes()[1].worker_index(), Some(1));
    assert_eq!(batch.episodes()[0].reset().observation().values(), &[0.0]);
    assert_eq!(batch.episodes()[1].reset().observation().values(), &[10.0]);
}

#[test]
fn vector_recorder_rejects_semantically_invalid_returns_before_commit() {
    let env = AtomicVectorEnv::new(VectorAutoResetMode::Disabled);
    let mut recorder = vector_recorder();

    let reset_error = recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([0.0, 2_000.0])))
        .expect_err("out-of-space reset observations must be rejected");
    assert!(matches!(reset_error, GymnasiumError::ValueError(_)));

    recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([0.0, 10.0])))
        .unwrap();
    let invalid_step = step_return(
        FailingTensor::batch([1.0, 2_000.0]),
        None,
        [false, false],
        [false, false],
        [false, false],
    );
    let step_error = recorder
        .record_step(&env, &FailingTensor::batch([0.0, 0.0]), &invalid_step)
        .expect_err("out-of-space step observations must be rejected");
    assert!(matches!(step_error, GymnasiumError::ValueError(_)));

    let valid_step = step_return(
        FailingTensor::batch([1.0, 11.0]),
        None,
        [true, true],
        [false, false],
        [false, false],
    );
    recorder
        .record_step(&env, &FailingTensor::batch([0.0, 0.0]), &valid_step)
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "test"));

    assert_eq!(batch.len(), 2);
    assert_eq!(batch.episodes()[0].len(), 1);
    assert_eq!(batch.episodes()[1].len(), 1);
    assert_eq!(batch.episodes()[0].reset().observation().values(), &[0.0]);
    assert_eq!(batch.episodes()[1].reset().observation().values(), &[10.0]);
}

#[test]
fn vector_same_step_conversion_failure_keeps_terminal_and_reset_atomic() {
    let env = AtomicVectorEnv::new(VectorAutoResetMode::SameStep);
    let mut recorder = same_step_vector_recorder();
    recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([0.0, 10.0])))
        .unwrap();

    let error = recorder
        .record_step(
            &env,
            &FailingTensor::batch([0.0, 0.0]),
            &step_return(
                FailingTensor::batch([20.0, 30.0]),
                Some(FailingTensor::batch([1.0, FAILURE])),
                [true, true],
                [true, true],
                [true, true],
            ),
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("injected tensor conversion failure")
    );

    let valid_step = step_return(
        FailingTensor::batch([2.0, 12.0]),
        Some(FailingTensor::batch([3.0, 13.0])),
        [true, true],
        [true, true],
        [true, true],
    );
    recorder
        .record_step(&env, &FailingTensor::batch([0.0, 0.0]), &valid_step)
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "test"));

    assert_eq!(batch.len(), 4);
    assert_eq!(batch.episodes()[0].worker_index(), Some(0));
    assert_eq!(batch.episodes()[0].len(), 1);
    assert_eq!(batch.episodes()[0].reset().observation().values(), &[0.0]);
    assert_eq!(
        batch.episodes()[0].transitions()[0]
            .final_observation()
            .unwrap()
            .values(),
        &[3.0]
    );
    assert_eq!(batch.episodes()[1].worker_index(), Some(0));
    assert!(batch.episodes()[1].is_empty());
    assert_eq!(batch.episodes()[1].reset().observation().values(), &[2.0]);
    assert_eq!(batch.episodes()[2].worker_index(), Some(1));
    assert_eq!(batch.episodes()[2].reset().observation().values(), &[10.0]);
    assert_eq!(batch.episodes()[3].reset().observation().values(), &[12.0]);
}

#[test]
fn vector_classification_failure_does_not_commit_earlier_workers() {
    let env = AtomicVectorEnv::new(VectorAutoResetMode::SameStep);
    let mut recorder = same_step_vector_recorder();
    recorder
        .record_reset(&env, &reset_return(FailingTensor::batch([0.0, 10.0])))
        .unwrap();

    let error = recorder
        .record_step(
            &env,
            &FailingTensor::batch([0.0, 0.0]),
            &step_return(
                FailingTensor::batch([20.0, 30.0]),
                Some(FailingTensor::batch([1.0, 11.0])),
                [true, false],
                [true, true],
                [true, true],
            ),
        )
        .unwrap_err();
    assert!(error.to_string().contains("final_observation_mask is true"));

    let valid_step = step_return(
        FailingTensor::batch([2.0, 12.0]),
        Some(FailingTensor::batch([3.0, 13.0])),
        [true, true],
        [true, true],
        [true, true],
    );
    recorder
        .record_step(&env, &FailingTensor::batch([0.0, 0.0]), &valid_step)
        .unwrap();
    let batch = recorder.into_trajectory_batch(DatasetMetadata::new("vector", "test"));

    assert_eq!(batch.len(), 4);
    assert_eq!(batch.episodes()[0].len(), 1);
    assert_eq!(batch.episodes()[2].len(), 1);
}
