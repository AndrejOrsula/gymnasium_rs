#![cfg(feature = "ndarray")]

use gymnasium_core::wrappers::{
    normalize_reward::NormalizeReward,
    record_episode_statistics::RecordEpisodeStatistics,
    vector::{VectorWrapper, WrappedVectorEnv},
    vector_normalize_reward::{VectorNormalizeReward, VectorNormalizeRewardState},
    vector_record_episode_statistics::VectorRecordEpisodeStatistics,
};
use gymnasium_core::{
    batch_tensors, check_vector_env,
    space::{BoxSpace, DiscreteSpace, Space, SpaceSampleUniform, TextSpace},
    split_batched_tensor, BatchSpace, CheckOptions, Env, EnvCheckMode, EnvConfig, GymnasiumError,
    GymnasiumResult, Info, InfoValue, MutationDisposition, RenderOutput, ResetOptions, ResetReturn,
    StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo, VectorOperation,
    VectorResetOptions, VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource,
    VectorStepReturn, VectorWorkerStepKind, WrappedEnv, Wrapper,
};
use ndarray::{Array, IxDyn};
use std::collections::BTreeMap;

type Obs = Array<f32, IxDyn>;
type Act = Array<usize, IxDyn>;

#[derive(Clone, Copy, Debug)]
struct CounterConfig {
    worker_id: usize,
    terminal_at: usize,
}

impl EnvConfig for CounterConfig {}

struct CounterEnv {
    worker_id: usize,
    terminal_at: usize,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    state: Option<usize>,
    closed: bool,
    fail_reset: bool,
    fail_step: bool,
    malformed_step_observation: bool,
    fail_close: bool,
    close_attempts: usize,
}

impl CounterEnv {
    fn with(worker_id: usize, terminal_at: usize) -> GymnasiumResult<Self> {
        Self::new(CounterConfig {
            worker_id,
            terminal_at,
        })
    }
}

impl Env for CounterEnv {
    type DType = f32;
    type TensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = CounterConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            worker_id: cfg.worker_id,
            terminal_at: cfg.terminal_at,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
            state: None,
            closed: false,
            fail_reset: false,
            fail_step: false,
            malformed_step_observation: false,
            fail_close: false,
            close_attempts: 0,
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        if self.closed {
            return Err(GymnasiumError::EnvLifecycleError(
                "counter step called after close".to_string(),
            ));
        }
        if let Some(issue) = self.action_space.check(&action).issue() {
            return Err(GymnasiumError::SpaceError(issue.to_string()));
        }

        let state = self.state.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("counter step called before reset".to_string())
        })?;
        if *state >= self.terminal_at {
            return Err(GymnasiumError::EnvLifecycleError(
                "counter step called after episode ended".to_string(),
            ));
        }

        if self.fail_step {
            *state += 1;
            return Err(GymnasiumError::ValueError(
                "injected step failure after provider mutation".to_string(),
            ));
        }

        *state += 1;
        let terminated = *state >= self.terminal_at;
        let observation = if self.malformed_step_observation {
            Array::from_shape_vec(IxDyn(&[2]), vec![*state as f32; 2])?
        } else {
            obs(*state)
        };
        Ok(StepReturn {
            observation,
            reward: *state as f32,
            terminated,
            truncated: false,
            info: info(self.worker_id, *state),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        if self.closed {
            return Err(GymnasiumError::EnvLifecycleError(
                "counter reset called after close".to_string(),
            ));
        }
        if self.fail_reset {
            self.state = Some(999);
            return Err(GymnasiumError::ValueError(
                "injected reset failure after provider mutation".to_string(),
            ));
        }
        self.state = Some(0);
        Ok(ResetReturn {
            observation: obs(0),
            info: info(self.worker_id, 0),
        })
    }

    fn reset_with(&mut self, options: ResetOptions) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        if options.info().contains_key("reject") {
            return Err(GymnasiumError::ValueError(
                "counter rejected requested reset options".to_string(),
            ));
        }

        let mut reset = self.reset()?;
        if let Some(seed) = options.seed() {
            reset.info.insert("reset_seed", seed);
        }
        for (key, value) in options.info() {
            reset.info.insert(key.clone(), value.clone());
        }
        Ok(reset)
    }

    fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        if self.closed {
            return Err(GymnasiumError::EnvLifecycleError(
                "counter render called after close".to_string(),
            ));
        }
        Ok(RenderOutput::text(format!(
            "counter:{}={}",
            self.worker_id,
            self.state.unwrap_or_default()
        )))
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.close_attempts += 1;
        if self.fail_close {
            return Err(GymnasiumError::ValueError(
                "injected close failure".to_string(),
            ));
        }
        self.closed = true;
        Ok(())
    }
}

struct NativeCounterVectorEnv {
    terminal_at: usize,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    batched_action_space: BatchSpace<DiscreteSpace>,
    batched_observation_space: BatchSpace<BoxSpace<f32>>,
    auto_reset_mode: VectorAutoResetMode,
    states: Vec<Option<usize>>,
    done: Vec<bool>,
    closed: bool,
}

impl NativeCounterVectorEnv {
    fn new(
        num_envs: usize,
        terminal_at: usize,
        auto_reset_mode: VectorAutoResetMode,
    ) -> GymnasiumResult<Self> {
        let action_space = DiscreteSpace::new(2)?;
        let observation_space = BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?;
        Ok(Self {
            terminal_at,
            batched_action_space: BatchSpace::new::<usize, Act>(action_space.clone(), num_envs)?,
            batched_observation_space: BatchSpace::new::<f32, Obs>(
                observation_space.clone(),
                num_envs,
            )?,
            action_space,
            observation_space,
            auto_reset_mode,
            states: vec![None; num_envs],
            done: vec![false; num_envs],
            closed: false,
        })
    }

    fn ensure_open(&self, operation: &str) -> GymnasiumResult<()> {
        if self.closed {
            Err(GymnasiumError::EnvLifecycleError(format!(
                "{operation} called after close"
            )))
        } else {
            Ok(())
        }
    }
}

impl VectorEnv for NativeCounterVectorEnv {
    type DType = f32;
    type TensorLike = Obs;
    type BatchedTensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type BatchedActionTensorLike = Act;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type BatchedActionSpace = BatchSpace<DiscreteSpace>;
    type BatchedObservationSpace = BatchSpace<BoxSpace<f32>>;
    type RewardType = f32;

    fn num_envs(&self) -> usize {
        self.states.len()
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

    fn reset(&mut self, options: VectorResetOptions) -> GymnasiumResult<VectorResetReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("reset")?;
        let reset_plan = options.resolve(self.num_envs())?;
        reset_plan.require_empty_worker_options()?;
        let (reset_mask, _) = reset_plan.into_parts();
        let mut infos = Vec::with_capacity(self.num_envs());
        let mut observations = Vec::with_capacity(self.num_envs());

        for (worker_index, should_reset) in reset_mask.iter().copied().enumerate() {
            if should_reset {
                self.states[worker_index] = Some(0);
                self.done[worker_index] = false;
                infos.push(Some(info(worker_index, 0)));
                observations.push(obs(0));
            } else {
                let state = self.states[worker_index].ok_or_else(|| {
                    GymnasiumError::EnvLifecycleError(format!(
                        "worker {worker_index} has no cached observation"
                    ))
                })?;
                infos.push(None);
                observations.push(obs(state));
            }
        }

        Ok(VectorResetReturn {
            observations: batch_tensors::<f32, Obs>(observations.iter())?,
            infos: VectorInfo::from_optional_infos(self.num_envs(), infos)?,
            reset_mask,
        })
    }

    fn step(
        &mut self,
        actions: Self::BatchedActionTensorLike,
    ) -> GymnasiumResult<VectorStepReturn<Self>>
    where
        Self: Sized,
    {
        self.ensure_open("step")?;
        let actions = split_batched_tensor::<usize, Act>(
            &actions,
            self.num_envs(),
            self.action_space.shape(),
        )?;
        let mut observations = Vec::with_capacity(self.num_envs());
        let mut infos = Vec::with_capacity(self.num_envs());
        let mut final_infos = Vec::with_capacity(self.num_envs());
        let mut rewards = Vec::with_capacity(self.num_envs());
        let mut terminations = Vec::with_capacity(self.num_envs());
        let mut truncations = Vec::with_capacity(self.num_envs());
        let mut auto_reset_mask = vec![false; self.num_envs()];
        let mut final_observation_mask = vec![false; self.num_envs()];
        let mut final_observations = Vec::with_capacity(self.num_envs());

        for (worker_index, action) in actions.iter().enumerate() {
            if let Some(issue) = self.action_space.check(action).issue() {
                return Err(GymnasiumError::SpaceError(issue.to_string()));
            }

            if self.done[worker_index] {
                match self.auto_reset_mode {
                    VectorAutoResetMode::NextStep => {
                        self.states[worker_index] = Some(0);
                        self.done[worker_index] = false;
                        observations.push(obs(0));
                        final_observations.push(obs(0));
                        infos.push(Some(info(worker_index, 0)));
                        final_infos.push(None);
                        rewards.push(0.0);
                        terminations.push(false);
                        truncations.push(false);
                        auto_reset_mask[worker_index] = true;
                        continue;
                    }
                    VectorAutoResetMode::SameStep => unreachable!("same-step reset is immediate"),
                    VectorAutoResetMode::Disabled => {
                        return Err(GymnasiumError::EnvLifecycleError(format!(
                            "worker {worker_index} needs reset"
                        )));
                    }
                }
            }

            let state = self.states[worker_index].as_mut().ok_or_else(|| {
                GymnasiumError::EnvLifecycleError(format!("worker {worker_index} needs reset"))
            })?;
            *state += 1;
            let terminated = *state >= self.terminal_at;
            let step_info = info(worker_index, *state);
            rewards.push(*state as f32);
            terminations.push(terminated);
            truncations.push(false);

            if terminated {
                final_observation_mask[worker_index] = true;
                let final_obs = obs(*state);
                final_observations.push(final_obs.clone());
                final_infos.push(Some(step_info.clone()));
                match self.auto_reset_mode {
                    VectorAutoResetMode::NextStep | VectorAutoResetMode::Disabled => {
                        observations.push(final_obs);
                        infos.push(Some(step_info));
                        self.done[worker_index] = true;
                    }
                    VectorAutoResetMode::SameStep => {
                        *state = 0;
                        self.done[worker_index] = false;
                        observations.push(obs(0));
                        infos.push(Some(info(worker_index, 0)));
                        auto_reset_mask[worker_index] = true;
                    }
                }
            } else {
                observations.push(obs(*state));
                final_observations.push(obs(*state));
                infos.push(Some(step_info));
                final_infos.push(None);
            }
        }

        Ok(VectorStepReturn {
            observations: batch_tensors::<f32, Obs>(observations.iter())?,
            rewards,
            terminations,
            truncations,
            infos: VectorInfo::from_optional_infos(self.num_envs(), infos)?,
            auto_reset_mask,
            final_observation_mask: final_observation_mask.clone(),
            final_observations: final_observation_mask
                .iter()
                .any(|value| *value)
                .then(|| batch_tensors::<f32, Obs>(final_observations.iter()))
                .transpose()?,
            final_infos: VectorInfo::from_optional_infos(self.num_envs(), final_infos)?,
        })
    }

    fn render(&mut self) -> GymnasiumResult<Vec<RenderOutput>> {
        self.ensure_open("render")?;
        Ok(vec![RenderOutput::text(format!(
            "native:{}",
            self.num_envs()
        ))])
    }

    fn close(&mut self) -> GymnasiumResult<()> {
        self.closed = true;
        Ok(())
    }
}

fn info(worker_id: usize, state: usize) -> Info {
    let mut info = Info::new();
    info.insert("worker_id", worker_id);
    info.insert("state", state);
    info
}

fn obs(state: usize) -> Obs {
    Array::from_shape_vec(IxDyn(&[1]), vec![state as f32]).unwrap()
}

fn actions(values: &[usize]) -> Act {
    Array::from_shape_vec(IxDyn(&[values.len(), 1]), values.to_vec()).unwrap()
}

fn sync_env(terminal_at: usize, auto_reset_mode: VectorAutoResetMode) -> SyncVectorEnv<CounterEnv> {
    sync_env_n(2, terminal_at, auto_reset_mode)
}

fn sync_env_n(
    num_envs: usize,
    terminal_at: usize,
    auto_reset_mode: VectorAutoResetMode,
) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(
        (0..num_envs)
            .map(|worker_id| CounterEnv::with(worker_id, terminal_at).unwrap())
            .collect(),
        auto_reset_mode,
    )
    .unwrap()
}

fn values(tensor: &Obs) -> Vec<f32> {
    // `Obs` is a concrete `ndarray::Array`; use its inherent safe slice view.
    tensor.as_slice().unwrap().to_vec()
}

fn error_string<T>(result: GymnasiumResult<T>) -> String {
    match result {
        Ok(_) => panic!("expected error"),
        Err(err) => err.to_string(),
    }
}

#[test]
fn check_vector_env_accepts_sync_and_native_implementations() {
    let mut sync = sync_env(10, VectorAutoResetMode::NextStep);
    let sync_report = check_vector_env(&mut sync, CheckOptions::strict().with_seed(13)).unwrap();
    assert!(sync_report.is_ok());

    let mut native = NativeCounterVectorEnv::new(3, 10, VectorAutoResetMode::SameStep).unwrap();
    let native_report =
        check_vector_env(&mut native, CheckOptions::strict().with_seed(21)).unwrap();
    assert!(native_report.is_ok());
}

#[test]
fn vector_reset_options_resolve_masks_seeds_and_invalid_combinations() {
    let plan = VectorResetOptions::new()
        .with_worker_seeds([Some(3), None])
        .resolve(2)
        .unwrap();
    assert_eq!(plan.reset_mask(), &[true, true]);
    assert_eq!(plan.worker_options()[0].seed(), Some(3));
    assert!(plan.worker_options()[1].is_empty());

    let error = VectorResetOptions::new()
        .with_reset_mask([true])
        .resolve(2)
        .unwrap_err();
    assert!(error.to_string().contains("Reset mask must have length 2"));

    let error = VectorResetOptions::new()
        .with_worker_options([ResetOptions::new()])
        .resolve(2)
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("Vector worker reset options must have length 2"));

    let error = VectorResetOptions::new()
        .with_reset_mask([false, false])
        .resolve(2)
        .unwrap_err();
    assert!(error
        .to_string()
        .contains("Reset mask must reset at least one worker"));

    let error = VectorResetOptions::new()
        .with_reset_mask([false, true])
        .with_worker_seeds([Some(5), None])
        .resolve(2)
        .unwrap_err();
    assert!(matches!(
        error,
        GymnasiumError::VectorWorkerError {
            operation: "reset option validation",
            worker_index: 0,
            ..
        }
    ));
}

#[test]
fn sync_vector_reset_forwards_per_worker_seed_and_info_options() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    let mut worker_zero_info = BTreeMap::new();
    worker_zero_info.insert(
        "difficulty".to_string(),
        InfoValue::String("hard".to_string()),
    );

    let reset = env
        .reset(VectorResetOptions::new().with_worker_options([
            ResetOptions::new().with_seed(7).with_info(worker_zero_info),
            ResetOptions::new().with_seed(9),
        ]))
        .unwrap();
    assert_eq!(
        reset.infos.get("reset_seed").unwrap(),
        &[Some(InfoValue::U64(7)), Some(InfoValue::U64(9))]
    );
    assert_eq!(
        reset.infos.get("difficulty").unwrap(),
        &[Some(InfoValue::String("hard".to_string())), None]
    );

    let partial = env
        .reset(
            VectorResetOptions::new()
                .with_reset_mask([true, false])
                .with_worker_seeds([Some(11), None]),
        )
        .unwrap();
    assert_eq!(partial.reset_mask, vec![true, false]);
    assert_eq!(
        partial.infos.get("reset_seed").unwrap(),
        &[Some(InfoValue::U64(11)), None]
    );
}

#[test]
fn sync_vector_reset_preserves_worker_context_for_inner_errors() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let states_before = env
        .envs()
        .iter()
        .map(|worker| worker.state)
        .collect::<Vec<_>>();
    let mut rejected_info = BTreeMap::new();
    rejected_info.insert("reject".to_string(), InfoValue::Bool(true));

    let error = match env.reset(
        VectorResetOptions::new()
            .with_reset_mask([false, true])
            .with_worker_options([
                ResetOptions::new(),
                ResetOptions::new().with_info(rejected_info),
            ]),
    ) {
        Ok(_) => panic!("worker reset rejection should fail"),
        Err(error) => error,
    };
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            source,
        } => {
            assert_eq!(operation, VectorOperation::Reset);
            assert_eq!(failed_worker, Some(1));
            assert!(committed_workers.is_empty());
            assert_eq!(disposition, MutationDisposition::ProviderUnknown);
            assert!(source
                .to_string()
                .contains("counter rejected requested reset options"));
        }
        error => panic!("expected structured vector worker error, got {error}"),
    }
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        states_before
    );

    assert!(matches!(
        env.step(actions(&[0, 1])),
        Err(GymnasiumError::VectorOperationError {
            operation: VectorOperation::Step,
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));
    assert!(matches!(
        env.reset(VectorResetOptions::new().with_reset_mask([true, false])),
        Err(GymnasiumError::VectorOperationError {
            operation: VectorOperation::Reset,
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();
}

#[test]
fn sync_vector_reset_rejects_invalid_plan_before_mutating_workers() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();
    let states_before = env
        .envs()
        .iter()
        .map(|worker| worker.state)
        .collect::<Vec<_>>();

    let result = env.reset(
        VectorResetOptions::new()
            .with_reset_mask([false, true])
            .with_worker_seeds([Some(5), None]),
    );
    assert!(result.is_err());
    assert_eq!(
        env.envs()
            .iter()
            .map(|worker| worker.state)
            .collect::<Vec<_>>(),
        states_before
    );
}

fn assert_operation_error(
    error: GymnasiumError,
    expected_operation: VectorOperation,
    expected_worker: Option<usize>,
    expected_committed: &[usize],
    expected_disposition: MutationDisposition,
) {
    match error {
        GymnasiumError::VectorOperationError {
            operation,
            failed_worker,
            committed_workers,
            disposition,
            ..
        } => {
            assert_eq!(operation, expected_operation);
            assert_eq!(failed_worker, expected_worker);
            assert_eq!(committed_workers, expected_committed);
            assert_eq!(disposition, expected_disposition);
        }
        error => panic!("expected vector operation error, got {error:?}"),
    }
}

#[test]
fn sync_vector_reports_first_middle_and_final_reset_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[failed_worker].fail_reset = true;
        let error = match env.reset(VectorResetOptions::new()) {
            Ok(_) => panic!("injected reset failure unexpectedly succeeded"),
            Err(error) => error,
        };
        let committed = (0..failed_worker).collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Reset,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert!(matches!(
            env.step(actions(&[0, 0, 0])),
            Err(GymnasiumError::VectorOperationError {
                disposition: MutationDisposition::Poisoned,
                ..
            })
        ));
    }
}

#[test]
fn sync_vector_reports_first_middle_and_final_step_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.reset(VectorResetOptions::new()).unwrap();
        env.envs_mut()[failed_worker].fail_step = true;
        let error = match env.step(actions(&[0, 0, 0])) {
            Ok(_) => panic!("injected step failure unexpectedly succeeded"),
            Err(error) => error,
        };
        let committed = (0..failed_worker).collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Step,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert_eq!(env.envs()[failed_worker].state, Some(1));
    }
}

#[test]
fn sync_vector_poisoned_after_post_mutation_batching_failure() {
    let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    env.envs_mut()[1].malformed_step_observation = true;

    let error = match env.step(actions(&[0, 0, 0])) {
        Ok(_) => panic!("malformed worker observation unexpectedly batched"),
        Err(error) => error,
    };
    assert_operation_error(
        error,
        VectorOperation::Step,
        None,
        &[0, 1, 2],
        MutationDisposition::Poisoned,
    );
    assert!(env.envs().iter().all(|worker| worker.state == Some(1)));
    assert!(matches!(
        env.step(actions(&[0, 0, 0])),
        Err(GymnasiumError::VectorOperationError {
            disposition: MutationDisposition::Poisoned,
            ..
        })
    ));

    env.envs_mut()[1].malformed_step_observation = false;
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 0, 0])).unwrap();
}

#[test]
fn sync_vector_close_attempts_each_worker_at_most_once_and_reports_failures() {
    for failed_worker in 0..3 {
        let mut env = sync_env_n(3, 10, VectorAutoResetMode::Disabled);
        env.envs_mut()[failed_worker].fail_close = true;
        let error = env.close().unwrap_err();
        let committed = (0..3)
            .filter(|worker| *worker != failed_worker)
            .collect::<Vec<_>>();
        assert_operation_error(
            error,
            VectorOperation::Close,
            Some(failed_worker),
            &committed,
            MutationDisposition::ProviderUnknown,
        );
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));

        let second = env.close().unwrap_err();
        assert_operation_error(
            second,
            VectorOperation::Close,
            None,
            &[],
            MutationDisposition::Closed,
        );
        assert!(env.envs().iter().all(|worker| worker.close_attempts == 1));
    }
}

#[test]
fn next_step_autoreset_returns_final_observation_then_reset_observation() {
    let mut env = sync_env(1, VectorAutoResetMode::NextStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let done_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&done_step.observations), vec![1.0, 1.0]);
    assert_eq!(done_step.terminations, vec![true, true]);
    assert_eq!(done_step.final_observation_mask, vec![true, true]);
    assert_eq!(
        values(done_step.final_observations.as_ref().unwrap()),
        vec![1.0, 1.0]
    );
    assert_eq!(
        done_step.infos.get("state").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(1))]
    );

    let reset_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&reset_step.observations), vec![0.0, 0.0]);
    assert_eq!(reset_step.rewards, vec![0.0, 0.0]);
    assert_eq!(reset_step.terminations, vec![false, false]);
    assert_eq!(reset_step.auto_reset_mask, vec![true, true]);
}

#[test]
fn same_step_autoreset_preserves_final_observation_and_returns_reset_observation() {
    let mut env = sync_env(1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(values(&step.observations), vec![0.0, 0.0]);
    assert_eq!(step.terminations, vec![true, true]);
    assert_eq!(step.auto_reset_mask, vec![true, true]);
    assert_eq!(step.final_observation_mask, vec![true, true]);
    assert_eq!(
        values(step.final_observations.as_ref().unwrap()),
        vec![1.0, 1.0]
    );
    assert_eq!(
        step.final_infos.get("state").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(1))]
    );
    assert_eq!(
        step.infos.get("state").unwrap(),
        &[Some(InfoValue::U64(0)), Some(InfoValue::U64(0))]
    );
}

#[test]
fn worker_step_semantics_classify_same_step_autoreset() {
    let mut env = sync_env(1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();

    let step = env.step(actions(&[0, 1])).unwrap();
    let worker = step.worker_step(0).unwrap();

    assert_eq!(worker.worker_index(), 0);
    assert_eq!(worker.kind(), VectorWorkerStepKind::SameStepAutoReset);
    assert!(worker.done());
    assert!(worker.records_transition());
    assert!(worker.records_reset());
    assert_eq!(
        worker.transition_observation_source(),
        Some(VectorStepObservationSource::FinalObservations),
    );
    assert_eq!(
        worker.transition_info_source(),
        Some(VectorStepInfoSource::FinalInfos),
    );
    assert_eq!(
        worker.reset_observation_source(),
        Some(VectorStepObservationSource::Observations),
    );
    assert_eq!(
        worker.reset_info_source(),
        Some(VectorStepInfoSource::Infos),
    );
}

#[test]
fn worker_step_semantics_classify_next_step_reset_placeholder() {
    let mut env = sync_env(1, VectorAutoResetMode::NextStep);
    env.reset(VectorResetOptions::new()).unwrap();
    env.step(actions(&[0, 1])).unwrap();

    let reset_step = env.step(actions(&[0, 1])).unwrap();
    let worker = reset_step.worker_step(1).unwrap();

    assert_eq!(worker.worker_index(), 1);
    assert_eq!(worker.kind(), VectorWorkerStepKind::NextStepAutoReset);
    assert!(!worker.done());
    assert!(!worker.records_transition());
    assert!(worker.records_reset());
    assert_eq!(worker.transition_observation_source(), None);
    assert_eq!(worker.transition_info_source(), None);
    assert_eq!(
        worker.reset_observation_source(),
        Some(VectorStepObservationSource::Observations),
    );
    assert_eq!(
        worker.reset_info_source(),
        Some(VectorStepInfoSource::Infos),
    );
}

#[test]
fn vector_return_validator_rejects_malformed_lengths_payloads_and_shapes() {
    let mut env = sync_env(10, VectorAutoResetMode::Disabled);
    let mut reset = env.reset(VectorResetOptions::new()).unwrap();
    reset.reset_mask = vec![false, false];
    assert!(reset.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.rewards.pop();
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.final_observations = Some(step.observations.clone());
    assert!(step.validate_for(&env).is_err());

    let mut step = env.step(actions(&[0, 1])).unwrap();
    step.observations = Array::from_shape_vec(IxDyn(&[1, 2]), vec![0.0, 0.0]).unwrap();
    assert!(step.validate_for(&env).is_err());

    let mut same_step = sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut terminal = same_step.step(actions(&[0, 1])).unwrap();
    terminal.final_observations = None;
    assert!(terminal.validate_for(&same_step).is_err());
}

#[test]
fn vector_return_validator_enforces_each_autoreset_mode() {
    let mut disabled = sync_env(10, VectorAutoResetMode::Disabled);
    disabled.reset(VectorResetOptions::new()).unwrap();
    let mut disabled_step = disabled.step(actions(&[0, 1])).unwrap();
    disabled_step.auto_reset_mask[0] = true;
    assert!(disabled_step.validate_for(&disabled).is_err());

    let mut next_step = sync_env(1, VectorAutoResetMode::NextStep);
    next_step.reset(VectorResetOptions::new()).unwrap();
    let mut next_terminal = next_step.step(actions(&[0, 1])).unwrap();
    next_terminal.auto_reset_mask[0] = true;
    assert!(next_terminal.validate_for(&next_step).is_err());

    let mut same_step = sync_env(1, VectorAutoResetMode::SameStep);
    same_step.reset(VectorResetOptions::new()).unwrap();
    let mut same_terminal = same_step.step(actions(&[0, 1])).unwrap();
    same_terminal.auto_reset_mask[0] = false;
    assert!(same_terminal.validate_for(&same_step).is_err());
}

#[test]
fn disabled_autoreset_requires_reset_masks_after_worker_done() {
    let mut env = sync_env(1, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let done_step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(done_step.terminations, vec![true, true]);

    let err = error_string(env.step(actions(&[0, 1])));
    assert!(err.contains("reset with a reset mask"));

    let partial_reset = env
        .reset(VectorResetOptions::new().with_reset_mask([true, false]))
        .unwrap();
    assert_eq!(values(&partial_reset.observations), vec![0.0, 1.0]);
    assert_eq!(partial_reset.reset_mask, vec![true, false]);

    let err = error_string(env.step(actions(&[0, 1])));
    assert!(err.contains("reset with a reset mask"));

    env.reset(VectorResetOptions::new().with_reset_mask([false, true]))
        .unwrap();
    let step = env.step(actions(&[0, 1])).unwrap();
    assert_eq!(step.terminations, vec![true, true]);
}

#[test]
fn vector_info_round_trips_between_dict_of_arrays_and_list_of_dicts() {
    let mut worker_zero = Info::new();
    worker_zero.insert("score", 1_u64);
    worker_zero.insert("shared", true);
    let mut worker_one = Info::new();
    worker_one.insert("score", 2_u64);

    let vector_info = VectorInfo::from_infos([worker_zero, worker_one]);
    assert_eq!(
        vector_info.get("score").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(2))]
    );
    assert_eq!(
        vector_info.get("shared").unwrap(),
        &[Some(InfoValue::Bool(true)), None]
    );

    let infos = vector_info.to_infos();
    assert_eq!(infos[0].get("score"), Some(&InfoValue::U64(1)));
    assert_eq!(infos[0].get("shared"), Some(&InfoValue::Bool(true)));
    assert_eq!(infos[1].get("score"), Some(&InfoValue::U64(2)));
    assert!(infos[1].get("shared").is_none());
}

#[test]
fn batched_space_samples_and_rejects_wrong_worker_values() {
    let action_space = DiscreteSpace::new(2).unwrap();
    let batched = BatchSpace::new::<usize, Act>(action_space, 2).unwrap();
    let sample: Act = batched.sample_seeded(4).unwrap();
    assert_eq!(sample.shape(), &[2, 1]);

    let invalid = actions(&[0, 7]);
    assert!(batched.check(&invalid).is_invalid());
}

#[test]
fn zero_element_tensors_split_and_validate_in_batch_space() {
    let batched: Obs = Array::from_shape_vec(IxDyn(&[3, 0, 2]), Vec::new()).unwrap();
    let workers = split_batched_tensor::<f32, Obs>(&batched, 3, &[0, 2]).unwrap();

    assert_eq!(workers.len(), 3);
    for worker in &workers {
        assert_eq!(worker.shape(), &[0, 2]);
        assert!(worker.as_slice().unwrap().is_empty());
    }

    let space = BoxSpace::new_identical_bounds(vec![0, 2], -1.0, 1.0).unwrap();
    let batched_space = BatchSpace::new::<f32, Obs>(space, 3).unwrap();
    assert!(batched_space.check(&batched).is_valid());

    let text = TextSpace::<u8>::new(3).unwrap();
    let error = match BatchSpace::new::<u8, Array<u8, IxDyn>>(text, 2) {
        Ok(_) => panic!("variable-length text must not be batchable"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        GymnasiumError::SpaceError(message)
            if message.contains("BatchSpace") && message.contains("variable length")
    ));
}

#[test]
fn sync_vector_rejects_equal_shaped_incompatible_box_and_discrete_spaces() {
    let mut discrete_mismatch = CounterEnv::with(1, 10).unwrap();
    discrete_mismatch.action_space = DiscreteSpace::new_at(1, 2).unwrap();
    let action_error = match SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 10).unwrap(), discrete_mismatch],
        VectorAutoResetMode::Disabled,
    ) {
        Ok(_) => panic!("equal-shaped incompatible discrete spaces must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        action_error,
        GymnasiumError::InvalidConfigError(message)
            if message.contains("Worker 1 action space")
                && message.contains("semantically incompatible")
    ));

    let mut box_mismatch = CounterEnv::with(1, 10).unwrap();
    box_mismatch.observation_space = BoxSpace::new_identical_bounds(vec![1], -2.0, 1.0).unwrap();
    let observation_error = match SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 10).unwrap(), box_mismatch],
        VectorAutoResetMode::Disabled,
    ) {
        Ok(_) => panic!("equal-shaped incompatible box spaces must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        observation_error,
        GymnasiumError::InvalidConfigError(message)
            if message.contains("Worker 1 observation space")
                && message.contains("semantically incompatible")
    ));
}

#[test]
fn checker_reports_lifecycle_issues_in_warning_mode() {
    let mut env = NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::NextStep).unwrap();
    let report = check_vector_env(&mut env, CheckOptions::warning().with_seed(55)).unwrap();
    assert_eq!(report.issues().len(), 0);
    assert_eq!(CheckOptions::warning().mode, EnvCheckMode::Warn);
}

// ---------------------------------------------------------------------------
// `VectorNormalizeObservation` — one running mean/variance estimator
// shared across every worker lane.
//
// The scalar `NormalizeObservation` is aliased only to keep the two arms of the
// equivalence test visually distinct; the `VectorWrapper`/`Wrapper` traits and the
// `WrappedVectorEnv`/`WrappedEnv` adapters are imported once, at the top of this
// file, under their real names.
// ---------------------------------------------------------------------------

use gymnasium_core::wrappers::normalize::NormalizeObservation as ScalarNormalizeObservation;
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;

#[test]
fn vector_normalize_observation_reset_rejects_invalid_config_before_worker_mutation() {
    let env = split_env(10, 10, VectorAutoResetMode::Disabled);
    let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
    let wrapper = VectorNormalizeObservation::new().with_epsilon(0.0);
    let mut vector = WrappedVectorEnv::new(env, wrapper);

    let error = vector
        .reset(VectorResetOptions::new())
        .err()
        .expect("invalid configuration must reject reset");

    assert!(error.to_string().contains("epsilon"), "{error}");
    assert_eq!(
        vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>(),
        provider_before,
        "invalid wrapper configuration must fail before resetting workers"
    );
}

#[test]
fn vector_normalize_observation_step_rejects_invalid_config_before_worker_mutation() {
    let mut env = split_env(10, 10, VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
    let wrapper = VectorNormalizeObservation::new().with_epsilon(0.0);
    let mut vector = WrappedVectorEnv::new(env, wrapper);

    let error = vector
        .step(actions(&[0, 0]))
        .err()
        .expect("invalid configuration must reject step");

    assert!(error.to_string().contains("epsilon"), "{error}");
    assert_eq!(
        vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>(),
        provider_before,
        "invalid wrapper configuration must fail before stepping workers"
    );
}

/// Single-worker action for the scalar arm of the equivalence test (the batched
/// [`actions`] helper produces the `[num_envs, 1]` shape instead).
fn vector_normalize_observation_scalar_action(value: usize) -> Act {
    Array::from_shape_vec(IxDyn(&[1]), vec![value]).unwrap()
}

/// Welford oracle over an explicit stream of rows, mirroring the estimator the
/// wrapper maintains (`m2 / count` population variance, NaN-free inputs).
fn vector_normalize_observation_oracle(rows: &[Vec<f64>]) -> (Vec<f64>, Vec<f64>, u64) {
    let dims = rows.first().map_or(0, Vec::len);
    let mut mean = vec![0.0_f64; dims];
    let mut m2 = vec![0.0_f64; dims];
    let mut count = 0_u64;
    for row in rows {
        count += 1;
        let n = count as f64;
        for ((mean, m2), &x) in mean.iter_mut().zip(m2.iter_mut()).zip(row.iter()) {
            let delta = x - *mean;
            *mean += delta / n;
            let delta2 = x - *mean;
            *m2 += delta * delta2;
        }
    }
    (mean, m2, count)
}

#[derive(Clone, Copy, Debug)]
struct OffsetConfig {
    offset: f32,
}

impl EnvConfig for OffsetConfig {}

/// Two-dimensional, never-terminating counter whose observations are shifted by
/// a per-worker `offset`, so that the N lanes of a vectorized run contribute
/// *distinct* rows to the shared estimator.
struct OffsetEnv {
    offset: f32,
    action_space: DiscreteSpace,
    observation_space: BoxSpace<f32>,
    state: Option<usize>,
}

impl Env for OffsetEnv {
    type DType = f32;
    type TensorLike = Obs;
    type ActionDType = usize;
    type ActionTensorLike = Act;
    type Config = OffsetConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = BoxSpace<f32>;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Ok(Self {
            offset: cfg.offset,
            action_space: DiscreteSpace::new(2)?,
            observation_space: BoxSpace::new_identical_bounds(vec![2], -1_000.0, 1_000.0)?,
            state: None,
        })
    }

    fn step(&mut self, _action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        let state = self.state.as_mut().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("offset step called before reset".to_string())
        })?;
        *state += 1;
        Ok(StepReturn {
            observation: offset_obs(self.offset, *state),
            reward: 1.0,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        self.state = Some(0);
        Ok(ResetReturn {
            observation: offset_obs(self.offset, 0),
            info: Info::new(),
        })
    }
}

fn offset_obs(offset: f32, state: usize) -> Obs {
    Array::from_shape_vec(
        IxDyn(&[2]),
        vec![offset + state as f32, offset * 2.0 - state as f32],
    )
    .unwrap()
}

/// THE core property: with a single worker, the vector normalizer must
/// be bit-for-bit indistinguishable from the scalar `NormalizeObservation`.
#[test]
fn vector_normalize_observation_matches_scalar_wrapper_bitwise_for_one_worker() {
    let action_sequence = [0_usize, 1, 0, 1, 1, 0, 1, 0];

    // Arm A: the real scalar wrapper pipeline (`WrappedEnv` + `NormalizeObservation`).
    let mut wrapped_scalar = WrappedEnv::new(CounterEnv::with(0, 100).unwrap())
        .with_wrapper(ScalarNormalizeObservation::<CounterEnv>::new());
    let mut wrapped_scalar_observations =
        vec![values(&wrapped_scalar.reset().unwrap().observation)];
    for action in action_sequence {
        let step = wrapped_scalar
            .step(vector_normalize_observation_scalar_action(action))
            .unwrap();
        wrapped_scalar_observations.push(values(&step.observation));
    }

    // Arm B: the same scalar wrapper driven directly, so its `state()` stays observable
    // (`WrappedEnv` owns its wrappers behind `dyn Wrapper`).
    let mut scalar_env = CounterEnv::with(0, 100).unwrap();
    let mut scalar_wrapper = ScalarNormalizeObservation::<CounterEnv>::new();
    let mut scalar_observations = Vec::new();
    let mut reset = scalar_env.reset().unwrap();
    Wrapper::wrap_observation(&mut scalar_wrapper, &scalar_env, &mut reset.observation).unwrap();
    scalar_observations.push(values(&reset.observation));
    for action in action_sequence {
        let mut step = scalar_env
            .step(vector_normalize_observation_scalar_action(action))
            .unwrap();
        Wrapper::wrap_observation(&mut scalar_wrapper, &scalar_env, &mut step.observation).unwrap();
        scalar_observations.push(values(&step.observation));
    }

    // Arm C: the vector normalizer over a single-worker `SyncVectorEnv`.
    let vector_env = SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 100).unwrap()],
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapped_vector = WrappedVectorEnv::new(vector_env, VectorNormalizeObservation::new());
    let mut vector_observations = vec![values(
        &wrapped_vector
            .reset(VectorResetOptions::new())
            .unwrap()
            .observations,
    )];
    for action in action_sequence {
        let step = wrapped_vector.step(actions(&[action])).unwrap();
        vector_observations.push(values(&step.observations));
    }

    assert_eq!(
        wrapped_scalar_observations, scalar_observations,
        "driving the scalar wrapper directly must reproduce the `WrappedEnv` pipeline"
    );
    assert_eq!(scalar_observations.len(), vector_observations.len());
    for (index, (scalar, vector)) in scalar_observations
        .iter()
        .zip(vector_observations.iter())
        .enumerate()
    {
        assert_eq!(
            scalar.len(),
            vector.len(),
            "observation {index} differs in element count"
        );
        for (dim, (scalar, vector)) in scalar.iter().zip(vector.iter()).enumerate() {
            assert_eq!(
                scalar.to_bits(),
                vector.to_bits(),
                "observation {index} dim {dim} is not bitwise equal: \
                 scalar {scalar} vs vector {vector}"
            );
        }
    }

    assert_eq!(
        wrapped_vector.wrapper.state(),
        scalar_wrapper.state(),
        "single-worker vector statistics must equal the scalar wrapper's statistics"
    );

    // Bite check: the comparison above is only meaningful if normalization actually moved the
    // observations away from a constant, and if every observation was folded into the statistics.
    let state = wrapped_vector.wrapper.state();
    assert_eq!(
        state.count,
        action_sequence.len() as u64 + 1,
        "one update per observation (reset + steps) with a single worker"
    );
    assert!(
        state.m2[0] > 0.0,
        "the observation stream must carry variance, else the comparison is vacuous"
    );
    assert!(
        vector_observations
            .iter()
            .flatten()
            .any(|value| value.abs() > 1e-3),
        "normalized observations must not be uniformly ~zero"
    );
}

/// With N > 1 the estimator is shared: every worker row of every batch folds
/// into ONE running mean/variance, in worker order.
#[test]
fn vector_normalize_observation_shares_statistics_across_all_workers() {
    let offsets = [0.0_f32, 10.0, -5.0, 100.0];
    let vector_env = SyncVectorEnv::from_envs(
        offsets
            .iter()
            .map(|offset| OffsetEnv::new(OffsetConfig { offset: *offset }).unwrap())
            .collect(),
        VectorAutoResetMode::Disabled,
    )
    .unwrap();
    let mut wrapped = WrappedVectorEnv::new(vector_env, VectorNormalizeObservation::new());

    let steps = 5_usize;
    wrapped.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..steps {
        wrapped.step(actions(&[0, 1, 0, 1])).unwrap();
    }

    // Oracle: the interleaved row stream in worker order, reset batch first.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for state in 0..=steps {
        for offset in offsets {
            let row = offset_obs(offset, state);
            rows.push(values(&row).iter().map(|v| f64::from(*v)).collect());
        }
    }
    let (expected_mean, expected_m2, expected_count) = vector_normalize_observation_oracle(&rows);

    let state = wrapped.wrapper.state();
    assert_eq!(
        state.count, expected_count,
        "every worker row of every batch (including the reset batch) must be counted"
    );
    assert_eq!(
        state.count,
        offsets.len() as u64 * (steps as u64 + 1),
        "count must be num_envs * (reset + steps)"
    );
    assert_eq!(state.mean.len(), 2, "row dimensionality");
    for dim in 0..2 {
        assert!(
            (state.mean[dim] - expected_mean[dim]).abs() < 1e-9,
            "dim {dim} mean mismatch: got {} expected {}",
            state.mean[dim],
            expected_mean[dim]
        );
        assert!(
            (state.m2[dim] - expected_m2[dim]).abs() < 1e-6,
            "dim {dim} m2 mismatch: got {} expected {}",
            state.m2[dim],
            expected_m2[dim]
        );
    }
}

/// Final observations are transform-only: they are normalized with the statistics
/// as of AFTER the primary batch update, and must not advance those statistics.
#[test]
fn vector_normalize_observation_normalizes_final_observations_without_updating_stats() {
    let num_envs = 2_usize;
    let terminal_at = 3_usize;
    let env =
        NativeCounterVectorEnv::new(num_envs, terminal_at, VectorAutoResetMode::SameStep).unwrap();
    let mut wrapped = WrappedVectorEnv::new(env, VectorNormalizeObservation::new());

    wrapped.reset(VectorResetOptions::new()).unwrap();
    let mut step = None;
    for _ in 0..terminal_at {
        step = Some(wrapped.step(actions(&[0, 1])).unwrap());
    }
    let step = step.expect("at least one step");

    assert_eq!(
        step.final_observation_mask,
        vec![true; num_envs],
        "both workers terminate on the last step under SameStep autoreset"
    );

    // Oracle over the PRIMARY rows only: reset (0,0), steps 1 and 2, then the
    // same-step reset observations (0,0) of the terminal step.
    let mut rows: Vec<Vec<f64>> = Vec::new();
    for state in [0_usize, 1, 2, 0] {
        for _ in 0..num_envs {
            rows.push(vec![state as f64]);
        }
    }
    let (expected_mean, expected_m2, expected_count) = vector_normalize_observation_oracle(&rows);

    let state = wrapped.wrapper.state();
    assert_eq!(
        state.count, expected_count,
        "final observations must NOT be folded into the running statistics"
    );
    assert_eq!(
        state.count,
        num_envs as u64 * (terminal_at as u64 + 1),
        "only the reset batch and one primary batch per step are counted"
    );

    let variance = expected_m2[0] / expected_count as f64;
    let expected_final =
        ((terminal_at as f64 - expected_mean[0]) / (variance + 1e-8).sqrt()) as f32;
    let final_observations = values(
        step.final_observations
            .as_ref()
            .expect("SameStep autoreset carries final observations"),
    );
    for (worker, value) in final_observations.iter().enumerate() {
        assert!(
            (value - expected_final).abs() <= expected_final.abs() * 1e-5,
            "worker {worker} final observation {value} was not normalized with the \
             post-primary-update statistics (expected {expected_final})"
        );
    }
}

/// Statistics restored from a (serde round-tripped) snapshot must reproduce
/// bit-identical normalization.
#[cfg(feature = "serde")]
#[test]
fn vector_normalize_observation_state_serde_round_trip_reproduces_normalization() {
    let build = || {
        SyncVectorEnv::from_envs(
            vec![
                OffsetEnv::new(OffsetConfig { offset: 0.0 }).unwrap(),
                OffsetEnv::new(OffsetConfig { offset: 7.5 }).unwrap(),
            ],
            VectorAutoResetMode::Disabled,
        )
        .unwrap()
    };

    let mut original = WrappedVectorEnv::new(build(), VectorNormalizeObservation::new());
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        original.step(actions(&[0, 1])).unwrap();
    }

    let snapshot = original.wrapper.state();
    let json = serde_json::to_string(&snapshot).expect("state must serialize");
    let restored_state: gymnasium_core::wrappers::normalize::NormalizeObservationState =
        serde_json::from_str(&json).expect("state must deserialize");
    assert_eq!(
        restored_state, snapshot,
        "serde round-trip must be lossless"
    );

    let mut restored: VectorNormalizeObservation<SyncVectorEnv<OffsetEnv>> =
        VectorNormalizeObservation::new();
    restored
        .set_state(restored_state)
        .expect("installing a snapshot onto a fresh wrapper must succeed");
    assert_eq!(restored.state(), snapshot);

    // Feed both wrappers the identical next batch and compare bit for bit.
    let probe =
        || batch_tensors::<f32, Obs>([offset_obs(0.0, 4), offset_obs(7.5, 4)].iter()).unwrap();
    let mut original_next = probe();
    let mut restored_next = probe();
    let restored_env = build();
    VectorWrapper::wrap_batched_observation(
        &mut original.wrapper,
        &original.env,
        &mut original_next,
    )
    .unwrap();
    VectorWrapper::wrap_batched_observation(&mut restored, &restored_env, &mut restored_next)
        .unwrap();

    let original_values = values(&original_next);
    let restored_values = values(&restored_next);
    assert_eq!(original_values.len(), restored_values.len());
    for (index, (original, restored)) in original_values
        .iter()
        .zip(restored_values.iter())
        .enumerate()
    {
        assert_eq!(
            original.to_bits(),
            restored.to_bits(),
            "element {index} is not bitwise equal after the state round-trip"
        );
    }
    assert_eq!(
        original.wrapper.state(),
        restored.state(),
        "running statistics must stay in lockstep after the restore"
    );
}

/// Scalar (non-batched) action for a single [`CounterEnv`], as opposed to [`actions`]'s
/// `[num_envs, 1]` batched form.
fn scalar_action(value: usize) -> Act {
    Array::from_shape_vec(IxDyn(&[1]), vec![value]).unwrap()
}

/// One-worker [`SyncVectorEnv`] used to compare the vector reward normalizer against the scalar
/// one lane for lane.
fn single_worker_env(terminal_at: usize, mode: VectorAutoResetMode) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(vec![CounterEnv::with(0, terminal_at).unwrap()], mode).unwrap()
}

/// Two-worker [`SyncVectorEnv`] whose lanes end at *different* steps, so one lane's episode
/// boundary can be observed while the other stays mid-episode.
fn split_env(
    terminal_at_0: usize,
    terminal_at_1: usize,
    mode: VectorAutoResetMode,
) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(
        vec![
            CounterEnv::with(0, terminal_at_0).unwrap(),
            CounterEnv::with(1, terminal_at_1).unwrap(),
        ],
        mode,
    )
    .unwrap()
}

#[test]
fn vector_normalize_reward_matches_the_scalar_wrapper_for_a_single_worker() {
    // A one-lane vector env is exactly the scalar case, so `VectorNormalizeReward` must reproduce
    // `NormalizeReward` bit for bit — including the running statistics it accumulates.
    let mut vector = WrappedVectorEnv::new(
        single_worker_env(20, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    let mut scalar = WrappedEnv::new(CounterEnv::with(0, 20).unwrap())
        .with_wrapper(NormalizeReward::new().with_gamma(0.5));

    vector.reset(VectorResetOptions::new()).unwrap();
    scalar.reset().unwrap();

    for step_index in 0..6 {
        let vector_step = vector.step(actions(&[0])).unwrap();
        let scalar_step = scalar.step(scalar_action(0)).unwrap();

        assert_eq!(
            vector_step.rewards[0].to_bits(),
            scalar_step.reward.to_bits(),
            "step {step_index}: vector lane 0 must normalize bit-identically to the scalar wrapper"
        );
    }

    let vector_state = vector.wrapper.state();
    // The scalar wrapper is behind `WrappedEnv`'s boxed wrapper list, so its statistics are
    // compared through the values the vector wrapper must have matched: same sample sequence,
    // same Welford update order, one lane.
    assert_eq!(
        vector_state.count, 6,
        "one lane over six steps folds exactly six discounted returns"
    );
    assert_eq!(
        vector_state.discounted_returns.len(),
        1,
        "the accumulator vector is sized to num_envs"
    );
    // gamma = 0.5 with rewards 1, 2, 3, 4, 5, 6 (CounterEnv rewards its step index).
    let mut expected_return = 0.0_f64;
    for reward in 1..=6 {
        expected_return = expected_return * 0.5 + f64::from(reward);
    }
    assert_eq!(
        vector_state.discounted_returns[0], expected_return,
        "the lane accumulator is the discounted return of the whole episode so far"
    );
}

#[test]
fn vector_normalize_reward_shares_statistics_and_restarts_only_the_ended_lane() {
    // Lane 0 terminates on step 2, lane 1 keeps going. Under `NextStep` autoreset lane 0 then
    // contributes a synthetic reset entry on step 3, which must be skipped entirely.
    let mut vector = WrappedVectorEnv::new(
        split_env(2, 10, VectorAutoResetMode::NextStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(step.terminations, vec![false, false]);
    assert_eq!(
        vector.wrapper.count(),
        2,
        "both lanes fold into the one shared estimator on every step"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[1.0, 1.0],
        "both lanes accumulated reward 1"
    );

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.terminations,
        vec![true, false],
        "only lane 0 terminates at terminal_at = 2"
    );
    assert_eq!(
        vector.wrapper.count(),
        4,
        "the terminating lane still contributes its final discounted return"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "the ended lane restarts; the running lane keeps accumulating (1 * 0.5 + 2)"
    );

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.auto_reset_mask,
        vec![true, false],
        "lane 0 is the NextStep synthetic reset entry"
    );
    assert_eq!(
        vector.wrapper.count(),
        5,
        "the synthetic autoreset entry must not advance the shared estimator"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 4.25],
        "the skipped lane stays at zero; the running lane is 2.5 * 0.5 + 3"
    );
    assert_eq!(
        step.rewards[0], 0.0,
        "the synthetic reset entry's placeholder reward is passed through untouched"
    );
    assert_ne!(
        step.rewards[1], 3.0,
        "the real transition's reward was rescaled by the shared running deviation"
    );
}

#[test]
fn vector_normalize_reward_zeroes_only_the_lanes_a_partial_reset_touched() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(vector.wrapper.discounted_returns(), &[2.5, 2.5]);

    let count_before = vector.wrapper.count();
    vector
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "a partial reset zeroes only the masked lane's accumulator"
    );
    assert_eq!(
        vector.wrapper.count(),
        count_before,
        "resets never discard the shared running statistics"
    );

    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 0.0],
        "a full reset zeroes every lane's accumulator"
    );
    assert_eq!(
        vector.wrapper.count(),
        count_before,
        "a full reset still keeps the shared running statistics"
    );
}

#[test]
fn vector_normalize_reward_reset_rejects_invalid_configuration_before_wrapper_mutation() {
    for mut wrapper in [
        VectorNormalizeReward::new().with_gamma(f64::NAN),
        VectorNormalizeReward::new().with_epsilon(0.0),
    ] {
        wrapper
            .set_state(VectorNormalizeRewardState {
                discounted_returns: vec![2.5, 3.5],
                mean: 1.0,
                m2: 0.5,
                count: 2,
            })
            .unwrap();
        let mut vector =
            WrappedVectorEnv::new(split_env(10, 10, VectorAutoResetMode::Disabled), wrapper);
        let before = vector.wrapper.state();
        let provider_before = vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>();

        let error = match vector.reset(VectorResetOptions::new()) {
            Ok(_) => panic!("invalid configuration must reject reset"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("must be"), "{error}");
        assert_eq!(vector.wrapper.state(), before);
        assert_eq!(
            vector
                .env
                .envs()
                .iter()
                .map(|env| env.state)
                .collect::<Vec<_>>(),
            provider_before,
            "invalid wrapper configuration must fail before resetting workers"
        );
    }
}

#[test]
fn vector_normalize_reward_step_rejects_invalid_configuration_before_worker_mutation() {
    for wrapper in [
        VectorNormalizeReward::new().with_gamma(1.0),
        VectorNormalizeReward::new().with_epsilon(0.0),
    ] {
        let mut env = split_env(10, 10, VectorAutoResetMode::Disabled);
        env.reset(VectorResetOptions::new()).unwrap();
        let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
        let mut vector = WrappedVectorEnv::new(env, wrapper);
        let wrapper_before = vector.wrapper.state();

        let error = vector
            .step(actions(&[0, 0]))
            .err()
            .expect("invalid configuration must reject step");

        assert!(error.to_string().contains("must be"), "{error}");
        assert_eq!(vector.wrapper.state(), wrapper_before);
        assert_eq!(
            vector
                .env
                .envs()
                .iter()
                .map(|env| env.state)
                .collect::<Vec<_>>(),
            provider_before,
            "invalid wrapper configuration must fail before stepping workers"
        );
    }
}

#[test]
fn vector_normalize_reward_rejects_gamma_outside_the_unit_interval() {
    type Wrapper = VectorNormalizeReward<SyncVectorEnv<CounterEnv>>;
    for gamma in [1.0, 1.5, -0.1] {
        assert!(
            Wrapper::new().try_with_gamma(gamma).is_err(),
            "gamma {gamma} must be rejected by try_with_gamma"
        );
    }
    assert!(Wrapper::new().try_with_gamma(0.0).is_ok());
    assert!(Wrapper::new().try_with_gamma(0.99).is_ok());

    // A lenient builder value outside [0, 1) is rejected by the next wrapper
    // operation before any wrapper state changes.
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(1.0),
    );
    let before = vector.wrapper.state();
    let error = match vector.reset(VectorResetOptions::new()) {
        Ok(_) => panic!("gamma = 1.0 must reject the wrapped reset"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("gamma"), "{error}");
    assert_eq!(vector.wrapper.state(), before);
}

#[test]
fn vector_normalize_reward_state_round_trip_reproduces_bit_identical_normalization() {
    let mut original = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.9),
    );
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        original.step(actions(&[0, 0])).unwrap();
    }

    let snapshot = original.wrapper.state();
    let mut restored = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.9),
    );
    restored.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        restored.env.step(actions(&[0, 0])).unwrap();
    }
    restored
        .wrapper
        .set_state(snapshot.clone())
        .expect("restoring a freshly snapshotted state must succeed");
    assert_eq!(
        restored.wrapper.state(),
        snapshot,
        "state() immediately after set_state() must equal the snapshot"
    );

    let original_step = original.step(actions(&[0, 0])).unwrap();
    let restored_step = restored.step(actions(&[0, 0])).unwrap();
    for lane in 0..2 {
        assert_eq!(
            original_step.rewards[lane].to_bits(),
            restored_step.rewards[lane].to_bits(),
            "lane {lane}: the restored wrapper must reproduce bit-identical output"
        );
    }
    assert_eq!(original.wrapper.state(), restored.wrapper.state());
}

#[test]
fn vector_normalize_reward_set_state_rejects_a_vector_width_mismatch() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let mut snapshot = vector.wrapper.state();
    assert_eq!(snapshot.discounted_returns.len(), 2);
    snapshot.discounted_returns.push(0.0);

    let message = error_string(vector.wrapper.set_state(snapshot));
    assert!(
        message.contains("3 discounted return(s)") && message.contains("2 vector worker(s)"),
        "unexpected error message: {message}"
    );
}

#[test]
fn vector_normalize_reward_rejects_established_width_drift_before_provider_step() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.step(actions(&[0])));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established wrapper width must be rejected before the provider step mutates a lane"
    );
}

#[test]
fn vector_normalize_reward_rejects_established_width_drift_before_provider_reset() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.reset(VectorResetOptions::new()));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established wrapper width must be rejected before the provider reset mutates a lane"
    );
}

/// Three-worker [`SyncVectorEnv`] whose lanes end at three *different* steps, so per-lane episode
/// boundaries can be observed independently of one another.
fn staggered_env(terminal_at: [usize; 3], mode: VectorAutoResetMode) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(
        vec![
            CounterEnv::with(0, terminal_at[0]).unwrap(),
            CounterEnv::with(1, terminal_at[1]).unwrap(),
            CounterEnv::with(2, terminal_at[2]).unwrap(),
        ],
        mode,
    )
    .unwrap()
}

/// The `"episode"` entry a single worker contributed to a [`VectorInfo`], if any.
fn vector_record_episode_entry(infos: &VectorInfo, worker: usize) -> Option<InfoValue> {
    infos
        .get("episode")
        .and_then(|column| column[worker].clone())
}

/// The nested-[`Info`] `"episode"` payload shape both the scalar and the vector wrapper must emit.
fn vector_record_episode_expected(episode_return: f64, episode_length: u64) -> InfoValue {
    let mut episode = Info::new();
    episode.insert("r", episode_return);
    episode.insert("l", episode_length);
    InfoValue::from(episode)
}

#[test]
fn vector_record_episode_statistics_matches_the_scalar_wrapper_for_a_single_worker() {
    // A one-lane vector env is exactly the scalar case, so `VectorRecordEpisodeStatistics` must
    // emit the same `"episode"` payload as `RecordEpisodeStatistics` on the same steps.
    let mut vector = WrappedVectorEnv::new(
        single_worker_env(3, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    let mut scalar = WrappedEnv::new(CounterEnv::with(0, 3).unwrap())
        .with_wrapper(RecordEpisodeStatistics::new());

    vector.reset(VectorResetOptions::new()).unwrap();
    scalar.reset().unwrap();

    for step_index in 1..=3 {
        let vector_step = vector.step(actions(&[0])).unwrap();
        let scalar_step = scalar.step(scalar_action(0)).unwrap();

        assert_eq!(
            vector_record_episode_entry(&vector_step.infos, 0).as_ref(),
            scalar_step.info.get("episode"),
            "step {step_index}: the single lane must emit the scalar wrapper's exact payload"
        );
    }

    // CounterEnv rewards its 1-based step index, so the three-step episode returns 1 + 2 + 3.
    let final_step = {
        let mut vector = WrappedVectorEnv::new(
            single_worker_env(3, VectorAutoResetMode::Disabled),
            VectorRecordEpisodeStatistics::new(),
        );
        vector.reset(VectorResetOptions::new()).unwrap();
        vector.step(actions(&[0])).unwrap();
        vector.step(actions(&[0])).unwrap();
        vector.step(actions(&[0])).unwrap()
    };
    assert_eq!(
        vector_record_episode_entry(&final_step.infos, 0),
        Some(vector_record_episode_expected(6.0, 3)),
        "the terminal step carries the whole episode's return and length"
    );
}

#[test]
fn vector_record_episode_statistics_emits_per_lane_at_each_lanes_own_end_step() {
    // Lanes end at steps 2, 3 and 4 respectively; under `NextStep` autoreset each ended lane then
    // contributes a synthetic reset entry on the following step, which must not be counted.
    let mut vector = WrappedVectorEnv::new(
        staggered_env([2, 3, 4], VectorAutoResetMode::NextStep),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    // Step 1: every lane takes a plain transition worth reward 1.
    let step = vector.step(actions(&[0, 0, 0])).unwrap();
    assert!(step.infos.get("episode").is_none(), "no lane has ended yet");
    assert_eq!(vector.wrapper.episode_returns(), &[1.0, 1.0, 1.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[1, 1, 1]);

    // Step 2: lane 0 ends (reward 2, so return 3 over 2 steps); the others keep going.
    let step = vector.step(actions(&[0, 0, 0])).unwrap();
    assert_eq!(step.terminations, vec![true, false, false]);
    assert_eq!(
        vector_record_episode_entry(&step.infos, 0),
        Some(vector_record_episode_expected(3.0, 2)),
        "only the ending lane reports, with its own return/length"
    );
    assert_eq!(vector_record_episode_entry(&step.infos, 1), None);
    assert_eq!(vector_record_episode_entry(&step.infos, 2), None);

    // Step 3: lane 0 is a synthetic `NextStep` reset entry (skipped, counters zeroed); lane 1 ends.
    let step = vector.step(actions(&[0, 0, 0])).unwrap();
    assert_eq!(step.auto_reset_mask, vec![true, false, false]);
    assert_eq!(
        vector_record_episode_entry(&step.infos, 0),
        None,
        "the synthetic reset entry is not an episode end"
    );
    assert_eq!(
        vector_record_episode_entry(&step.infos, 1),
        Some(vector_record_episode_expected(6.0, 3)),
        "lane 1 ended on its own step with return 1 + 2 + 3 over three steps"
    );
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 6.0, 6.0],
        "the skipped lane's counters restarted at zero without counting the reset entry"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 3, 3]);

    // Step 4: lane 0 is mid-way through its *second* episode; lane 2 ends.
    let step = vector.step(actions(&[0, 0, 0])).unwrap();
    assert_eq!(
        vector.wrapper.episode_returns()[0],
        1.0,
        "lane 0's new episode counts from its first real transition only"
    );
    assert_eq!(vector.wrapper.episode_lengths()[0], 1);
    assert_eq!(
        vector_record_episode_entry(&step.infos, 2),
        Some(vector_record_episode_expected(10.0, 4)),
        "lane 2 ended with 1 + 2 + 3 + 4 over four steps"
    );

    // Step 5: lane 0's second episode ends and reports the same statistics as its first.
    let step = vector.step(actions(&[0, 0, 0])).unwrap();
    assert_eq!(
        vector_record_episode_entry(&step.infos, 0),
        Some(vector_record_episode_expected(3.0, 2)),
        "counters restart correctly across an autoreset, so the second episode matches the first"
    );
}

#[test]
fn vector_record_episode_statistics_zeroes_a_same_step_lane_within_the_same_call() {
    let mut vector = WrappedVectorEnv::new(
        split_env(2, 10, VectorAutoResetMode::SameStep),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.step(actions(&[0, 0])).unwrap();
    let step = vector.step(actions(&[0, 0])).unwrap();

    assert_eq!(step.auto_reset_mask, vec![true, false]);
    assert_eq!(
        vector_record_episode_entry(&step.infos, 0),
        Some(vector_record_episode_expected(3.0, 2)),
        "a same-step autoreset lane carries a real terminal step and must still report it"
    );
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 3.0],
        "the same-step lane's counters restart within the same call"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 2]);
}

#[test]
fn vector_record_episode_statistics_zeroes_only_the_lanes_a_partial_reset_touched() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(vector.wrapper.episode_returns(), &[3.0, 3.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[2, 2]);

    vector
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 3.0],
        "a partial reset zeroes only the masked lane's counters"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 2]);

    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.episode_returns(), &[0.0, 0.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 0]);
}

#[test]
fn vector_record_episode_statistics_rejects_a_vector_width_change() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.episode_returns().len(), 2);

    // Establish a second wrapper at one lane, then feed it a two-lane step return.
    let mut single = WrappedVectorEnv::new(
        single_worker_env(10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    single.reset(VectorResetOptions::new()).unwrap();
    let mut step = vector.env.step(actions(&[0, 0])).unwrap();
    let message = error_string(single.wrapper.wrap_step_return(&vector.env, &mut step));
    assert!(
        message.contains("established for 1 vector worker(s)") && message.contains("got 2"),
        "unexpected error message: {message}"
    );
}

#[test]
fn vector_record_episode_statistics_rejects_width_drift_before_provider_step() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.step(actions(&[0])));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established counter width must be rejected before the provider step mutates a lane"
    );
}

#[test]
fn vector_record_episode_statistics_rejects_width_drift_before_provider_reset() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.reset(VectorResetOptions::new()));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established counter width must be rejected before the provider reset mutates a lane"
    );
}

// --- Additional coverage ------------------------------------------------------------------

#[test]
fn vector_normalize_reward_counts_the_real_terminal_reward_of_a_same_step_autoreset_lane() {
    // Under `SameStep` autoreset a terminating worker is reset *within* the same call, so
    // `auto_reset_mask[i]` is set while `rewards[i]` is the worker's REAL terminal reward. Such a
    // lane must therefore be processed normally — this test pins the
    // `NextStepAutoReset`-only skip against the literal `auto_reset_mask` reading, which would
    // silently discard this reward and never restart the lane.
    let mut vector = WrappedVectorEnv::new(
        split_env(2, 10, VectorAutoResetMode::SameStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(step.terminations, vec![false, false]);
    assert_eq!(vector.wrapper.count(), 2);
    assert_eq!(vector.wrapper.discounted_returns(), &[1.0, 1.0]);

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.terminations,
        vec![true, false],
        "lane 0 terminates at terminal_at = 2"
    );
    assert_eq!(
        step.auto_reset_mask,
        vec![true, false],
        "SameStep autoreset marks the terminating lane, unlike the NextStep synthetic entry"
    );
    assert_eq!(
        step.final_observation_mask,
        vec![true, false],
        "the SameStep terminal observation is carried separately"
    );

    assert_eq!(
        vector.wrapper.count(),
        4,
        "BOTH lanes fold this step: the SameStep lane's terminal reward is real, not synthetic"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "the SameStep lane's accumulator restarts within the same call; the other lane continues"
    );

    // Shared statistics over the folded discounted returns [1, 1, 2.5, 2.5] (all exact in f64):
    // mean 1.75, m2 2.25. If the terminating lane had been skipped these would be 1 / 1.5 / 3.
    let state = vector.wrapper.state();
    assert_eq!(state.count, 4);
    assert_eq!(
        state.mean, 1.75,
        "shared running mean over all four samples"
    );
    assert_eq!(state.m2, 2.25, "shared Welford m2 over all four samples");

    // The terminal reward is rescaled by statistics that ALREADY include its own discounted
    // return (samples [1, 1, 2.5] => variance 0.5), which pins the ordering: the accumulator is
    // zeroed only AFTER `stats.update` and the division.
    let expected = (2.0_f64 / (0.5_f64 + 1e-8).sqrt()) as f32;
    assert_eq!(
        step.rewards[0].to_bits(),
        expected.to_bits(),
        "the SameStep terminal reward is normalized, and by post-update statistics"
    );
}

#[test]
fn vector_normalize_reward_state_fields_track_the_scalar_wrapper_across_a_termination() {
    // Arm B of the N = 1 equivalence check: drive a bare scalar `NormalizeReward` directly (rather
    // than through `WrappedEnv`) so its `state()` is reachable, and compare EVERY state field --
    // `mean` in particular is invisible in a reward-only comparison, because the rescaling never
    // subtracts it.
    //
    // The run deliberately crosses an episode boundary (terminal_at = 3, six steps). The scalar
    // arm zeroes its accumulator via `post_reset` exactly where the vector arm zeroes on
    // `terminated`, so the scalar wrapper is a bitwise oracle for the zeroing placement too.
    let mut vector = WrappedVectorEnv::new(
        single_worker_env(3, VectorAutoResetMode::NextStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    let mut scalar = NormalizeReward::<CounterEnv>::new().with_gamma(0.5);
    // `wrap_reward`/`post_reset` ignore the `&E` argument; this instance is never stepped.
    let scalar_env = CounterEnv::with(0, 3).unwrap();
    // A twin env producing the identical raw reward stream to feed the scalar arm.
    let mut raw_env = CounterEnv::with(0, 3).unwrap();
    raw_env.reset().unwrap();
    vector.reset(VectorResetOptions::new()).unwrap();

    let mut processed = 0_usize;
    let mut skipped = 0_usize;
    for step_index in 0..6 {
        let vector_step = vector.step(actions(&[0])).unwrap();

        if vector_step.auto_reset_mask[0] {
            // NextStep synthetic entry: a scalar wrapper never observes this transition at all.
            skipped += 1;
            continue;
        }
        processed += 1;

        let raw = raw_env.step(scalar_action(0)).unwrap();
        assert_eq!(
            vector_step.terminations[0], raw.terminated,
            "step {step_index}: the twin env must stay in lockstep with the vector lane"
        );

        let mut expected = raw.reward;
        Wrapper::wrap_reward(&mut scalar, &scalar_env, &mut expected).unwrap();
        assert_eq!(
            vector_step.rewards[0].to_bits(),
            expected.to_bits(),
            "step {step_index}: vector lane 0 must normalize bit-identically to the scalar wrapper"
        );

        if raw.terminated || raw.truncated {
            Wrapper::post_reset(&mut scalar, &scalar_env).unwrap();
            raw_env.reset().unwrap();
        }

        let vector_state = vector.wrapper.state();
        let scalar_state = scalar.state();
        assert_eq!(
            vector_state.mean.to_bits(),
            scalar_state.mean.to_bits(),
            "step {step_index}: shared running mean must match the scalar wrapper bit for bit"
        );
        assert_eq!(
            vector_state.m2.to_bits(),
            scalar_state.m2.to_bits(),
            "step {step_index}: Welford m2 must match the scalar wrapper bit for bit"
        );
        assert_eq!(
            vector_state.count, scalar_state.count,
            "step {step_index}: sample count must match the scalar wrapper"
        );
        assert_eq!(
            vector_state.discounted_returns[0].to_bits(),
            scalar_state.discounted_return.to_bits(),
            "step {step_index}: the lane accumulator must match the scalar wrapper, including the \
             restart at the episode boundary"
        );
    }

    assert_eq!(
        (processed, skipped),
        (5, 1),
        "terminal_at = 3 over six steps yields five real transitions and one synthetic entry"
    );
    assert_eq!(
        vector.wrapper.state().count,
        5,
        "only the five real transitions were folded into the statistics"
    );
}

#[test]
fn vector_normalize_reward_rejects_a_step_return_whose_lane_count_changed() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    // Establishes num_envs = 2.
    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.discounted_returns().len(), 2);

    // A real `VectorEnv` cannot change width mid-run, so drive the hook directly with a
    // hand-built three-lane step return: the accumulators are per-lane, so silently accepting a
    // different width would re-attribute every lane's discounted return.
    let mut mismatched: VectorStepReturn<SyncVectorEnv<CounterEnv>> = VectorStepReturn {
        observations: Array::from_shape_vec(IxDyn(&[3, 1]), vec![0.0_f32; 3]).unwrap(),
        rewards: vec![1.0, 1.0, 1.0],
        terminations: vec![false; 3],
        truncations: vec![false; 3],
        infos: VectorInfo::new(3),
        auto_reset_mask: vec![false; 3],
        final_observation_mask: vec![false; 3],
        final_observations: None,
        final_infos: VectorInfo::new(3),
    };

    let message = error_string(VectorWrapper::wrap_step_return(
        &mut vector.wrapper,
        &vector.env,
        &mut mismatched,
    ));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 3"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 0.0],
        "a rejected step return must leave the accumulators untouched"
    );
    assert_eq!(
        vector.wrapper.count(),
        0,
        "a rejected step return must not advance the shared statistics"
    );
}

#[test]
fn vector_normalize_reward_rejects_non_finite_rewards_before_mutation() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    let state_before = vector.wrapper.state();

    let mut step = vector.env.step(actions(&[0, 0])).unwrap();
    step.rewards[1] = f32::NAN;
    let error = VectorWrapper::wrap_step_return(&mut vector.wrapper, &vector.env, &mut step)
        .expect_err("a non-finite reward must be rejected");

    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(step.rewards[0].is_finite());
    assert!(step.rewards[1].is_nan());
    assert_eq!(vector.wrapper.state(), state_before);
}

#[test]
fn vector_normalize_reward_rejects_non_finite_restored_state_before_mutation() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    let before = vector.wrapper.state();
    let mut invalid = before.clone();
    invalid.mean = f64::NAN;

    let error = vector
        .wrapper
        .set_state(invalid)
        .expect_err("non-finite restored statistics must be rejected");

    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert_eq!(vector.wrapper.state(), before);
}

// ---------------------------------------------------------------------------
// The whole vector-wrapper layer composed, checkpointed, and pinned.
// ---------------------------------------------------------------------------

/// The `SyncVectorEnv` every stack in this section is built over.
type CounterVectorEnv = SyncVectorEnv<CounterEnv>;
/// Innermost layer of the recommended stack: statistics closest to the environment.
type RecordLayer =
    WrappedVectorEnv<CounterVectorEnv, VectorRecordEpisodeStatistics<CounterVectorEnv>>;
/// Middle layer: reward normalization, which therefore rescales rewards the statistics
/// wrapper has *already* recorded in raw environment units.
type RewardLayer = WrappedVectorEnv<RecordLayer, VectorNormalizeReward<RecordLayer>>;
/// Outermost layer: observation normalization.
type RecommendedStack = WrappedVectorEnv<RewardLayer, VectorNormalizeObservation<RewardLayer>>;

/// The stack order this layer documents as recommended:
///
/// ```text
/// env -> VectorRecordEpisodeStatistics -> VectorNormalizeReward -> VectorNormalizeObservation
/// ```
///
/// Nesting through [`WrappedVectorEnv::wrap`] puts the *first* wrapper closest to the
/// environment, and `WrappedVectorEnv::step` runs the inner env's hooks before its own, so the
/// statistics wrapper sees the raw environment rewards and the agent still receives normalized
/// ones.
fn recommended_stack(env: CounterVectorEnv) -> RecommendedStack {
    WrappedVectorEnv::new(env, VectorRecordEpisodeStatistics::new())
        .wrap(VectorNormalizeReward::new().with_gamma(0.5))
        .wrap(VectorNormalizeObservation::new())
}

/// Innermost layer of the contrast stack: reward normalization directly on the environment.
type MirroredRewardLayer =
    WrappedVectorEnv<CounterVectorEnv, VectorNormalizeReward<CounterVectorEnv>>;
/// The contrast stack: statistics recorded *outside* the reward normalizer.
type MirroredStack =
    WrappedVectorEnv<MirroredRewardLayer, VectorRecordEpisodeStatistics<MirroredRewardLayer>>;

/// The same two behaviors in the *opposite* order (statistics outside the reward normalizer), used
/// as the contrast arm: it must report normalized returns instead of raw ones.
fn mirrored_reward_stack(env: CounterVectorEnv) -> MirroredStack {
    WrappedVectorEnv::new(env, VectorNormalizeReward::new().with_gamma(0.5))
        .wrap(VectorRecordEpisodeStatistics::new())
}

/// The closing property of the vector wrappers: all three wrappers composed over one
/// `SyncVectorEnv`, stepped through a termination. With `VectorRecordEpisodeStatistics` closest to
/// the environment (the recommended order) the reported `"episode"` return is the RAW environment
/// return, while the rewards the caller receives are normalized. The mirrored stack, with the
/// statistics wrapper outside the reward normalizer, reports the normalized return instead — same
/// rewards, different bookkeeping — which is exactly what the stack order chooses.
#[test]
fn vector_wrapper_stack_records_raw_returns_while_emitting_normalized_rewards() {
    let mut recommended = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    let mut mirrored = mirrored_reward_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    recommended.reset(VectorResetOptions::new()).unwrap();
    mirrored.reset(VectorResetOptions::new()).unwrap();

    // Lane 0 terminates on its third step; CounterEnv rewards its 1-based step index, so the raw
    // episode return is 1 + 2 + 3 = 6 over 3 steps.
    let mut normalized_lane_0_return = 0.0_f64;
    let mut recommended_final = None;
    let mut mirrored_final = None;
    for step_index in 1..=3 {
        let recommended_step = recommended.step(actions(&[0, 0])).unwrap();
        let mirrored_step = mirrored.step(actions(&[0, 0])).unwrap();

        // The reward normalizer sits at the same depth relative to the environment in both stacks,
        // so the rewards the caller receives must be bit-identical; only the bookkeeping differs.
        for lane in 0..2 {
            assert_eq!(
                recommended_step.rewards[lane].to_bits(),
                mirrored_step.rewards[lane].to_bits(),
                "step {step_index} lane {lane}: stack order must not change the emitted reward"
            );
        }
        // The statistics wrapper folds in `reward.to_f64()`, so this mirrors its accumulator
        // exactly rather than approximating it.
        normalized_lane_0_return += f64::from(recommended_step.rewards[0]);

        recommended_final = Some(recommended_step);
        mirrored_final = Some(mirrored_step);
    }
    let recommended_step = recommended_final.expect("three steps were taken");
    let mirrored_step = mirrored_final.expect("three steps were taken");

    assert_eq!(
        recommended_step.terminations,
        vec![true, false],
        "lane 0 terminates at terminal_at = 3, lane 1 keeps going"
    );
    assert_eq!(
        vector_record_episode_entry(&recommended_step.infos, 0),
        Some(vector_record_episode_expected(6.0, 3)),
        "innermost statistics wrapper reports the RAW environment return 1 + 2 + 3"
    );
    assert_ne!(
        recommended_step.rewards[0], 3.0,
        "the reward the caller receives was rescaled by the shared running deviation"
    );
    assert_eq!(
        vector_record_episode_entry(&mirrored_step.infos, 0),
        Some(vector_record_episode_expected(normalized_lane_0_return, 3)),
        "with the statistics wrapper OUTSIDE the normalizer it reports the normalized return"
    );
    assert_ne!(
        normalized_lane_0_return, 6.0,
        "the two orders must actually disagree, or this test proves nothing"
    );

    // The outermost observation normalizer also ran: the batched observations are no longer the
    // environment's own counter values (lane 1 is at state 3 with a raw observation of 3.0).
    assert_ne!(
        values(&recommended_step.observations)[1],
        3.0,
        "the outermost VectorNormalizeObservation rescaled the batched observations"
    );
}

/// Checkpointing the whole stack: snapshot both normalizers, restore them into a freshly built
/// stack, and continue both runs across a termination — the two streams must stay bit-identical in
/// rewards, observations and emitted `"episode"` payloads.
///
/// The snapshot is deliberately taken right after a full `reset`, because
/// `VectorRecordEpisodeStatistics` exposes no `state()`/`set_state()` pair (its counters are
/// per-lane episode bookkeeping, not running statistics). A full reset zeroes those counters in
/// both stacks, which is what makes the *whole* stack — not just the two normalizers — restorable
/// to a common point. Checkpointing mid-episode would restore the statistics faithfully but would
/// leave the freshly built statistics wrapper's counters at zero.
#[test]
fn vector_wrapper_stack_state_round_trip_reproduces_a_bit_identical_continuation() {
    let mut original = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..2 {
        original.step(actions(&[0, 0])).unwrap();
    }
    original.reset(VectorResetOptions::new()).unwrap();

    let observation_snapshot = original.wrapper.state();
    let reward_snapshot = original.env.wrapper.state();
    assert!(
        observation_snapshot.count > 0,
        "the snapshot must carry real accumulated statistics, or the restore proves nothing"
    );

    let mut restored = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    restored.reset(VectorResetOptions::new()).unwrap();
    restored
        .wrapper
        .set_state(observation_snapshot.clone())
        .expect("restoring the observation statistics must succeed");
    restored
        .env
        .wrapper
        .set_state(reward_snapshot.clone())
        .expect("restoring the reward statistics must succeed");
    assert_eq!(restored.wrapper.state(), observation_snapshot);
    assert_eq!(restored.env.wrapper.state(), reward_snapshot);

    // Bite check: an identically built stack that resets but never restores must NOT reproduce the
    // stream, so a no-op `set_state` could not pass this test.
    let mut unrestored = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    unrestored.reset(VectorResetOptions::new()).unwrap();
    let mut unrestored_diverged = false;

    for step_index in 1..=5 {
        let original_step = original.step(actions(&[0, 0])).unwrap();
        let restored_step = restored.step(actions(&[0, 0])).unwrap();
        let unrestored_step = unrestored.step(actions(&[0, 0])).unwrap();

        let original_observations = values(&original_step.observations);
        let restored_observations = values(&restored_step.observations);
        let unrestored_observations = values(&unrestored_step.observations);
        assert_eq!(original_observations.len(), restored_observations.len());
        for (index, (original, restored)) in original_observations
            .iter()
            .zip(restored_observations.iter())
            .enumerate()
        {
            assert_eq!(
                original.to_bits(),
                restored.to_bits(),
                "step {step_index}: observation element {index} diverged after the restore"
            );
        }

        for lane in 0..2 {
            assert_eq!(
                original_step.rewards[lane].to_bits(),
                restored_step.rewards[lane].to_bits(),
                "step {step_index} lane {lane}: reward diverged after the restore"
            );
            assert_eq!(
                vector_record_episode_entry(&original_step.infos, lane),
                vector_record_episode_entry(&restored_step.infos, lane),
                "step {step_index} lane {lane}: episode statistics diverged after the restore"
            );
        }

        unrestored_diverged |= original_observations
            .iter()
            .zip(unrestored_observations.iter())
            .any(|(original, unrestored)| original.to_bits() != unrestored.to_bits())
            || original_step.rewards[0].to_bits() != unrestored_step.rewards[0].to_bits();
    }
    assert!(
        unrestored_diverged,
        "a stack that never restored the snapshot must produce a different stream"
    );

    // The run crossed lane 0's termination (step 3) and its NextStep synthetic reset entry
    // (step 4), so the episode payloads compared above were not all `None`.
    assert_eq!(
        original.env.env.wrapper.episode_lengths(),
        &[1, 5],
        "lane 0 restarted after its termination; lane 1 is still in its first episode"
    );

    assert_eq!(
        original.wrapper.state(),
        restored.wrapper.state(),
        "the observation statistics must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.wrapper.state(),
        restored.env.wrapper.state(),
        "the reward statistics must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.env.wrapper.episode_returns(),
        restored.env.env.wrapper.episode_returns(),
        "the per-lane episode counters must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.env.wrapper.episode_lengths(),
        restored.env.env.wrapper.episode_lengths()
    );
}

/// Batch-shared statistics, stated as its own property: within one batch every lane is normalized
/// with the statistics computed after the *whole* batch has been folded in, not with the running
/// statistics as of that lane's own row.
#[test]
fn vector_normalize_observation_normalizes_every_lane_with_the_same_post_batch_statistics() {
    let env = split_env(10, 10, VectorAutoResetMode::Disabled);
    let mut wrapper: VectorNormalizeObservation<CounterVectorEnv> =
        VectorNormalizeObservation::new();
    let mut observations = Array::from_shape_vec(IxDyn(&[2, 1]), vec![1.0_f32, 3.0]).unwrap();

    wrapper
        .wrap_batched_observation(&env, &mut observations)
        .expect("batch must normalize");

    // Welford over [1, 3] is exact in f64: mean 2, m2 2, hence population variance 1.
    let state = wrapper.state();
    assert_eq!(state.count, 2, "both rows folded into the shared estimator");
    assert_eq!(state.mean, vec![2.0]);
    assert_eq!(state.m2, vec![2.0]);

    let expected = |x: f64| ((x - 2.0) / (1.0_f64 + 1e-8).sqrt()) as f32;
    let normalized = values(&observations);
    assert_eq!(
        normalized[0].to_bits(),
        expected(1.0).to_bits(),
        "lane 0 must be normalized with the POST-batch statistics"
    );
    assert_eq!(
        normalized[1].to_bits(),
        expected(3.0).to_bits(),
        "lane 1 must be normalized with the same post-batch statistics"
    );
    // Had lane 0 been normalized with the statistics as of its own row alone (mean 1, variance 0)
    // it would have come out as exactly 0.0 instead.
    assert_ne!(
        normalized[0], 0.0,
        "lane 0 must not be normalized with statistics that saw only its own row"
    );
}

/// A truncation-only step end (`truncations[i]` set, `terminations[i]` clear) must emit the
/// `"episode"` entry just like a termination does. Driven through a hand-built step return because
/// `CounterEnv` only ever terminates.
#[test]
fn vector_record_episode_statistics_emits_on_a_truncation_only_step() {
    let env = single_worker_env(10, VectorAutoResetMode::Disabled);
    let mut wrapper: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();

    let step_return = |reward: f32, truncated: bool| VectorStepReturn::<CounterVectorEnv> {
        observations: Array::from_shape_vec(IxDyn(&[1, 1]), vec![0.0_f32]).unwrap(),
        rewards: vec![reward],
        terminations: vec![false],
        truncations: vec![truncated],
        infos: VectorInfo::new(1),
        auto_reset_mask: vec![false],
        final_observation_mask: vec![false],
        final_observations: None,
        final_infos: VectorInfo::new(1),
    };

    let mut ongoing = step_return(2.0, false);
    wrapper.wrap_step_return(&env, &mut ongoing).unwrap();
    assert_eq!(
        vector_record_episode_entry(&ongoing.infos, 0),
        None,
        "an ongoing step must not report an episode"
    );

    let mut truncating = step_return(5.0, true);
    wrapper.wrap_step_return(&env, &mut truncating).unwrap();
    assert_eq!(
        vector_record_episode_entry(&truncating.infos, 0),
        Some(vector_record_episode_expected(7.0, 2)),
        "a truncation-only end must report the episode return and length"
    );
    assert_eq!(
        wrapper.episode_returns(),
        &[7.0],
        "a Transition lane keeps its counters until the explicit reset that must follow"
    );
    assert_eq!(wrapper.episode_lengths(), &[2]);
}
