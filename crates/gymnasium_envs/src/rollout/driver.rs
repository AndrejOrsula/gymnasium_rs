//! The one step loop per execution shape that every rollout door drives.
//!
//! A door owns its span, prelude checks, recorder options, and cleanup; the driver owns the
//! seeded action draws, the reset/step/record order, and the summary construction, and hands
//! each transition to a [`RolloutSink`]. The materialized doors collect summaries; the streamed
//! doors forward them to caller observers and publish completed-episode chunks.

use super::progress::StreamObserverMode;
use super::{
    NativeRecordedStep, NativeRecordedVectorStep, NativeRolloutConfig, NativeVectorRolloutConfig,
    RecordableScalarEnv, RecordableVectorEnv,
};
use crate::classic_control;
use gymnasium_core::space::SpaceSampleUniform;
use gymnasium_core::{
    Env, GymnasiumResult, RenderMode, ScalarTrajectoryRecorder, TensorRecord, VectorAutoResetMode,
    VectorEnv, VectorResetOptions, VectorTrajectoryRecorder, VectorWorkerStep,
};

/// Receives what the driver produces for one rollout. `Frames` is one text frame (scalar) or one
/// per lane (vector); `Step` is the matching per-step summary.
///
/// The driver only stages summaries and frames when [`Self::mode`] is
/// [`StreamObserverMode::Full`], and only classifies worker steps for
/// [`StreamObserverMode::Step`], so a sink never pays for data it would discard.
pub(super) trait RolloutSink<Recorder, Frames, Step> {
    fn mode(&self) -> StreamObserverMode;

    /// The staged reset observation and frames (`Full` mode only).
    fn on_reset(&mut self, observation: TensorRecord<f32>, frames: Frames) -> GymnasiumResult<()>;

    /// One recorded step summary (`Full` mode only).
    fn on_step(&mut self, step: Step) -> GymnasiumResult<()>;

    /// One recorded step's worker classification (`Step` mode only).
    fn on_worker_steps(
        &mut self,
        _step_index: u64,
        _worker_steps: &[VectorWorkerStep],
    ) -> GymnasiumResult<()> {
        Ok(())
    }

    /// After the reset is recorded and observed.
    fn after_reset(&mut self, _recorder: &Recorder) {}

    /// After each step is recorded and observed, before the loop decides whether to stop.
    fn after_step(&mut self, _recorder: &mut Recorder) -> GymnasiumResult<()> {
        Ok(())
    }
}

// Summaries capture text frames only when the requested render mode produces them; other modes
// record empty frames (one per worker for vectors) instead of coercing typed output (or no
// output) into text.
fn render_frame<E: RecordableScalarEnv>(
    env: &mut E,
    render_mode: &RenderMode,
) -> GymnasiumResult<String> {
    if classic_control::render_mode_produces_text(render_mode) {
        env.render_text_frame()
    } else {
        Ok(String::new())
    }
}

fn render_frames<E: RecordableVectorEnv>(
    env: &mut E,
    render_mode: &RenderMode,
    num_envs: usize,
) -> GymnasiumResult<Vec<String>> {
    if classic_control::render_mode_produces_text(render_mode) {
        env.render_text_frames()
    } else {
        Ok(vec![String::new(); num_envs])
    }
}

/// Drives one scalar rollout: reset, then up to `cfg.steps()` uniformly sampled steps drawn from
/// `StdRng::seed_from_u64(cfg.seed())`, stopping after the first terminated or truncated step.
/// Returns the number of recorded steps.
pub(super) fn drive_scalar<E, S>(
    env: &mut E,
    cfg: &NativeRolloutConfig,
    recorder: &mut ScalarTrajectoryRecorder<E>,
    sink: &mut S,
) -> GymnasiumResult<u64>
where
    E: RecordableScalarEnv,
    E::ActionSpace: SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
    E::ActionTensorLike: Clone,
    S: RolloutSink<ScalarTrajectoryRecorder<E>, String, NativeRecordedStep<E::ActionDType>>,
{
    use rand::SeedableRng;

    let full = sink.mode() == StreamObserverMode::Full;
    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());

    let reset = env.reset()?;
    let reset_observation = if full {
        Some(TensorRecord::from_tensor(&reset.observation)?)
    } else {
        None
    };
    recorder.record_reset(&reset.observation, &reset.info)?;
    if let Some(observation) = reset_observation {
        let frame = render_frame(env, cfg.render_mode())?;
        sink.on_reset(observation, frame)?;
    }
    sink.after_reset(recorder);

    let mut recorded_steps = 0_u64;
    for step_index in 1..=cfg.steps() {
        let action = Env::action_space(env).sample(&mut rng)?;
        let step = env.step(action.clone())?;
        let records = if full {
            Some((
                TensorRecord::from_tensor(&action)?,
                TensorRecord::from_tensor(&step.observation)?,
            ))
        } else {
            None
        };
        recorder.record_step(
            &action,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            &step.info,
        )?;
        recorded_steps += 1;
        let done = step.terminated || step.truncated;
        if let Some((action, observation)) = records {
            let render_text = render_frame(env, cfg.render_mode())?;
            sink.on_step(NativeRecordedStep {
                step_index,
                action,
                observation,
                reward: step.reward,
                terminated: step.terminated,
                truncated: step.truncated,
                info: step.info,
                render_text,
            })?;
        }
        sink.after_step(recorder)?;

        if done {
            break;
        }
    }
    Ok(recorded_steps)
}

/// Drives one vector rollout: reset every lane, then up to `cfg.steps()` uniformly sampled batched
/// steps drawn from `StdRng::seed_from_u64(cfg.seed())`. With auto-reset disabled it stops after
/// the first step in which any lane terminated or truncated. Returns the number of recorded steps.
pub(super) fn drive_vector<E, S>(
    env: &mut E,
    cfg: &NativeVectorRolloutConfig,
    recorder: &mut VectorTrajectoryRecorder<f32, E::ActionDType, f32>,
    sink: &mut S,
) -> GymnasiumResult<u64>
where
    E: RecordableVectorEnv,
    E::BatchedActionSpace: SpaceSampleUniform<E::ActionDType, E::BatchedActionTensorLike>,
    E::BatchedActionTensorLike: Clone,
    S: RolloutSink<
            VectorTrajectoryRecorder<f32, E::ActionDType, f32>,
            Vec<String>,
            NativeRecordedVectorStep<E::ActionDType>,
        >,
{
    use rand::SeedableRng;

    let mode = sink.mode();
    let num_envs = cfg.num_envs();
    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed());

    let reset = env.reset(VectorResetOptions::new())?;
    let reset_observations = if mode == StreamObserverMode::Full {
        Some(TensorRecord::from_tensor(&reset.observations)?)
    } else {
        None
    };
    recorder.record_reset(env, &reset)?;
    if let Some(observations) = reset_observations {
        let frames = render_frames(env, cfg.render_mode(), num_envs)?;
        sink.on_reset(observations, frames)?;
    }
    sink.after_reset(recorder);

    let mut recorded_steps = 0_u64;
    for step_index in 1..=cfg.steps() {
        let actions = VectorEnv::batched_action_space(env).sample(&mut rng)?;
        let step = env.step(actions.clone())?;
        let records = if mode == StreamObserverMode::Full {
            Some((
                TensorRecord::from_tensor(&actions)?,
                TensorRecord::from_tensor(&step.observations)?,
            ))
        } else {
            None
        };
        recorder.record_step(env, &actions, &step)?;
        recorded_steps += 1;
        let stop_after_step = cfg.auto_reset_mode() == VectorAutoResetMode::Disabled
            && step
                .terminations
                .iter()
                .zip(step.truncations.iter())
                .any(|(terminated, truncated)| *terminated || *truncated);
        if let Some((actions, observations)) = records {
            let worker_steps = step.worker_steps(num_envs)?;
            let render_texts = render_frames(env, cfg.render_mode(), num_envs)?;
            let infos = step.infos.to_infos();
            let final_infos = step.final_infos.to_infos();
            let final_observations = step
                .final_observations
                .as_ref()
                .map(TensorRecord::from_tensor)
                .transpose()?;
            sink.on_step(NativeRecordedVectorStep {
                step_index,
                actions,
                observations,
                rewards: step.rewards,
                terminations: step.terminations,
                truncations: step.truncations,
                auto_reset_mask: step.auto_reset_mask,
                final_observation_mask: step.final_observation_mask,
                infos,
                final_observations,
                final_infos,
                worker_steps,
                render_texts,
            })?;
        } else if mode == StreamObserverMode::Step {
            let worker_steps = step.worker_steps(num_envs)?;
            sink.on_worker_steps(step_index, &worker_steps)?;
        }
        sink.after_step(recorder)?;

        if stop_after_step {
            break;
        }
    }
    Ok(recorded_steps)
}
