//! The materialized rollout values and the per-step summaries observers receive.

use gymnasium_core::{
    DType, EnvSpec, Info, TensorRecord, TrajectoryBatch, VectorAutoResetMode, VectorWorkerStep,
};

#[cfg(doc)]
use super::NativeRolloutRecorder;
#[cfg(doc)]
use gymnasium_core::{RecorderOptions, TrajectoryWriter};

/// A recorded scalar rollout over a Rust-native environment.
///
/// This is the materialized interface: it holds every per-step summary plus
/// the complete trajectory batch in memory, so total retained materialized data
/// grows with the recorded step and episode counts. Its active episode uses the
/// finite [`RecorderOptions`] bounds, but the completed episodes and summaries
/// are not bounded. Use [`NativeRolloutRecorder::record_rollout_to`] to stream
/// completed episodes through a [`TrajectoryWriter`] with bounded buffering.
#[derive(Clone, Debug)]
pub struct NativeRecordedRollout<A = usize> {
    pub(super) spec: EnvSpec,
    pub(super) reset_observation: TensorRecord<f32>,
    pub(super) reset_render_text: String,
    pub(super) steps: Vec<NativeRecordedStep<A>>,
    pub(super) batch: TrajectoryBatch<f32, A, f32>,
}

impl<A: DType> NativeRecordedRollout<A> {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub const fn reset_observation(&self) -> &TensorRecord<f32> {
        &self.reset_observation
    }

    /// Text frame captured after the initial reset. Frames are captured only
    /// when the configured render mode produces text (`text`/`ansi` or
    /// `human`); other modes record an empty string.
    #[must_use]
    pub fn reset_render_text(&self) -> &str {
        &self.reset_render_text
    }

    #[must_use]
    pub fn steps(&self) -> &[NativeRecordedStep<A>] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, A, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, A, f32> {
        self.batch
    }
}

/// Per-step summary captured while recording a native rollout.
///
/// The summary retains the same transition facts as the trajectory batch:
/// action, observation, reward, terminal flags, and the environment's
/// unfiltered step info.
#[derive(Clone, Debug)]
pub struct NativeRecordedStep<A = usize> {
    pub(super) step_index: u64,
    pub(super) action: TensorRecord<A>,
    pub(super) observation: TensorRecord<f32>,
    pub(super) reward: f32,
    pub(super) terminated: bool,
    pub(super) truncated: bool,
    pub(super) info: Info,
    pub(super) render_text: String,
}

impl<A: DType> NativeRecordedStep<A> {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn action(&self) -> &TensorRecord<A> {
        &self.action
    }

    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<f32> {
        &self.observation
    }

    #[must_use]
    pub const fn reward(&self) -> f32 {
        self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    /// Unfiltered step info returned by the environment for this transition.
    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }

    /// Text frame captured after this step. Frames are captured only when the
    /// configured render mode produces text (`text`/`ansi` or `human`); other
    /// modes record an empty string.
    #[must_use]
    pub fn render_text(&self) -> &str {
        &self.render_text
    }
}

/// A recorded vector rollout over Rust-native environments.
///
/// This is the materialized interface: it holds every per-step summary plus
/// the complete trajectory batch in memory, so total retained materialized data
/// grows with the recorded step and episode counts. Each active worker episode
/// uses the finite [`RecorderOptions`] bounds, but completed episodes and
/// summaries are not bounded. Use
/// [`NativeRolloutRecorder::record_vector_rollout_to`] to stream completed
/// episodes through a [`TrajectoryWriter`] with bounded buffering.
#[derive(Clone, Debug)]
pub struct NativeRecordedVectorRollout<A = usize> {
    pub(super) spec: EnvSpec,
    pub(super) num_envs: usize,
    pub(super) auto_reset_mode: VectorAutoResetMode,
    pub(super) reset_observations: TensorRecord<f32>,
    pub(super) reset_render_texts: Vec<String>,
    pub(super) steps: Vec<NativeRecordedVectorStep<A>>,
    pub(super) batch: TrajectoryBatch<f32, A, f32>,
}

impl<A: DType> NativeRecordedVectorRollout<A> {
    #[must_use]
    pub fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn reset_observations(&self) -> &TensorRecord<f32> {
        &self.reset_observations
    }

    /// One text frame per worker captured after the initial reset. Frames are
    /// captured only when the configured render mode produces text
    /// (`text`/`ansi` or `human`); other modes record one empty string per
    /// worker.
    #[must_use]
    pub fn reset_render_texts(&self) -> &[String] {
        &self.reset_render_texts
    }

    #[must_use]
    pub fn steps(&self) -> &[NativeRecordedVectorStep<A>] {
        &self.steps
    }

    #[must_use]
    pub const fn trajectory_batch(&self) -> &TrajectoryBatch<f32, A, f32> {
        &self.batch
    }

    #[must_use]
    pub fn into_trajectory_batch(self) -> TrajectoryBatch<f32, A, f32> {
        self.batch
    }
}

/// Per-step summary captured while recording a native vector rollout.
///
/// The summary is complete with respect to the trajectory batch: alongside the
/// batched actions/observations and per-worker flags it carries the per-worker
/// primary infos, the terminal payloads (`final_observations` plus
/// `final_infos`), and the worker-step classification, so no transition fact
/// retained by [`TrajectoryBatch`] is dropped here.
#[derive(Clone, Debug)]
pub struct NativeRecordedVectorStep<A = usize> {
    pub(super) step_index: u64,
    pub(super) actions: TensorRecord<A>,
    pub(super) observations: TensorRecord<f32>,
    pub(super) rewards: Vec<f32>,
    pub(super) terminations: Vec<bool>,
    pub(super) truncations: Vec<bool>,
    pub(super) auto_reset_mask: Vec<bool>,
    pub(super) final_observation_mask: Vec<bool>,
    pub(super) infos: Vec<Info>,
    pub(super) final_observations: Option<TensorRecord<f32>>,
    pub(super) final_infos: Vec<Info>,
    pub(super) worker_steps: Vec<VectorWorkerStep>,
    pub(super) render_texts: Vec<String>,
}

impl<A: DType> NativeRecordedVectorStep<A> {
    #[must_use]
    pub const fn step_index(&self) -> u64 {
        self.step_index
    }

    #[must_use]
    pub const fn actions(&self) -> &TensorRecord<A> {
        &self.actions
    }

    #[must_use]
    pub const fn observations(&self) -> &TensorRecord<f32> {
        &self.observations
    }

    #[must_use]
    pub fn rewards(&self) -> &[f32] {
        &self.rewards
    }

    #[must_use]
    pub fn terminations(&self) -> &[bool] {
        &self.terminations
    }

    #[must_use]
    pub fn truncations(&self) -> &[bool] {
        &self.truncations
    }

    #[must_use]
    pub fn auto_reset_mask(&self) -> &[bool] {
        &self.auto_reset_mask
    }

    #[must_use]
    pub fn final_observation_mask(&self) -> &[bool] {
        &self.final_observation_mask
    }

    /// Unfiltered per-worker primary infos for this step.
    #[must_use]
    pub fn infos(&self) -> &[Info] {
        &self.infos
    }

    /// Batched terminal observations, recorded whenever
    /// [`final_observation_mask`](Self::final_observation_mask) marks any
    /// worker. Only masked worker lanes carry meaningful values.
    #[must_use]
    pub const fn final_observations(&self) -> Option<&TensorRecord<f32>> {
        self.final_observations.as_ref()
    }

    /// Unfiltered per-worker terminal infos for this step. Entries are empty
    /// for workers without terminal payloads.
    #[must_use]
    pub fn final_infos(&self) -> &[Info] {
        &self.final_infos
    }

    #[must_use]
    pub fn worker_steps(&self) -> &[VectorWorkerStep] {
        &self.worker_steps
    }

    /// One text frame per worker captured after this step. Frames are captured
    /// only when the configured render mode produces text (`text`/`ansi` or
    /// `human`); other modes record one empty string per worker.
    #[must_use]
    pub fn render_texts(&self) -> &[String] {
        &self.render_texts
    }
}
