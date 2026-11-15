//! Integration tests for vector environment behavior and wrappers.
#![cfg(feature = "ndarray")]

// Seam map: one integration-test binary (`--test vector_env`), split per owned contract:
// - access: SyncVectorEnv mutable-access doors, cached-space refresh, refusal after close.
// - action_repeat: ActionRepeat elapsed-steps emission travelling the final_infos/infos split.
// - conformance: check_vector_env acceptance + VectorResetReturn/VectorStepReturn validator.
// - reset_plan: VectorResetOptions resolution + reset atomicity and worker-context errors.
// - failure_dispositions: reset/step/close failure attribution and mutation dispositions.
// - backend_failures: post-provider tensor unwinds and full-reset recovery.
// - autoreset: NextStep/SameStep/Disabled state machine + VectorWorkerStepKind classification.
// - info_and_batch_space: VectorInfo round-trip + BatchSpace batching/validation rules.
// - normalize_observation: shared-estimator VectorNormalizeObservation.
// - normalize_reward: VectorNormalizeReward shared stats + per-lane accumulators.
// - record_episode_statistics: per-lane episode return/length bookkeeping.
// - metrics: bounded selected-value summaries and transactional scalar/vector observers.
// - threaded: SyncVectorEnv::step_threaded parity with the serial step and its failure reports.
// - transform: closure Transform{Action,Observation,Reward} and vector transform wrappers.
// - wrapper_seam: scalar/vector wrapper-pair transcript (error text and order, arithmetic bits).
// - wrapper_stack: composed stack order + checkpoint/restore.
// Shared fixtures (CounterEnv, NativeCounterVectorEnv, env builders, helpers) live below and are
// reached from modules via `use crate::...`.

mod access;
mod action_repeat;
#[cfg(not(target_arch = "wasm32"))]
mod async_env;
mod autoreset;
mod backend_failures;
mod conformance;
mod failure_dispositions;
mod info_and_batch_space;
mod metrics;
mod normalize_observation;
mod normalize_reward;
mod record_episode_statistics;
mod reset_plan;
mod threaded;
mod transform;
mod wrapper_seam;
mod wrapper_stack;

use gymnasium_core::space::{BoxSpace, DiscreteSpace, Space};
use gymnasium_core::{
    BatchSpace, Env, EnvConfig, GymnasiumError, GymnasiumResult, Info, InfoValue, RenderOutput,
    ResetOptions, ResetReturn, StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorInfo, VectorResetOptions, VectorResetReturn, VectorStepReturn,
};
use ndarray::{Array, IxDyn};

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
    malformed_reset_observation: bool,
    fail_step: bool,
    panic_step: bool,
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
            malformed_reset_observation: false,
            fail_step: false,
            panic_step: false,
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
        assert!(
            !self.panic_step,
            "injected step panic after provider mutation"
        );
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
        let observation = if self.malformed_reset_observation {
            Array::from_shape_vec(IxDyn(&[2]), vec![0.0; 2])?
        } else {
            obs(0)
        };
        Ok(ResetReturn {
            observation,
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
            observations: gymnasium_core::batch_tensors::<f32, Obs>(observations.iter())?,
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
        let actions = gymnasium_core::split_batched_tensor::<usize, Act>(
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
            observations: gymnasium_core::batch_tensors::<f32, Obs>(observations.iter())?,
            rewards,
            terminations,
            truncations,
            infos: VectorInfo::from_optional_infos(self.num_envs(), infos)?,
            auto_reset_mask,
            final_observation_mask: final_observation_mask.clone(),
            final_observations: final_observation_mask
                .iter()
                .any(|value| *value)
                .then(|| gymnasium_core::batch_tensors::<f32, Obs>(final_observations.iter()))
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

/// The `SyncVectorEnv` every stack in this section is built over.
type CounterVectorEnv = SyncVectorEnv<CounterEnv>;
