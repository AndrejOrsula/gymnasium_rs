#![cfg(feature = "ndarray")]

use gymnasium_core::{
    batch_tensors, check_vector_env,
    space::{BoxSpace, DiscreteSpace, Space, SpaceSampleUniform},
    split_batched_tensor, BatchSpace, CheckOptions, Env, EnvCheckMode, EnvConfig, GymnasiumError,
    GymnasiumResult, Info, InfoValue, RenderOutput, ResetOptions, ResetReturn, StepReturn,
    SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo, VectorResetOptions,
    VectorResetReturn, VectorStepInfoSource, VectorStepObservationSource, VectorStepReturn,
    VectorWorkerStepKind,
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

        *state += 1;
        let terminated = *state >= self.terminal_at;
        Ok(StepReturn {
            observation: obs(*state),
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
    SyncVectorEnv::from_envs(
        vec![
            CounterEnv::with(0, terminal_at).unwrap(),
            CounterEnv::with(1, terminal_at).unwrap(),
        ],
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
        GymnasiumError::VectorWorkerError {
            operation,
            worker_index,
            source,
        } => {
            assert_eq!(operation, "reset");
            assert_eq!(worker_index, 1);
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
fn checker_reports_lifecycle_issues_in_warning_mode() {
    let mut env = NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::NextStep).unwrap();
    let report = check_vector_env(&mut env, CheckOptions::warning().with_seed(55)).unwrap();
    assert_eq!(report.issues().len(), 0);
    assert_eq!(CheckOptions::warning().mode, EnvCheckMode::Warn);
}
