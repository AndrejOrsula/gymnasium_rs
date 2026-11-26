//! Record native scalar/vector episodes with raw and transformed reward metrics as JSONL.
//!
//! Run: `cargo run --locked -p gymnasium --features envs,dataset --example episode_metrics`.
//! Stdout contains only dataset records. The example halves the reward passed to the recorder and
//! stores the original reward in Info, showing how observer placement selects the measured value.

use std::io;

use gymnasium::envs::{PointMassConfig, PointMassEnv, PointMassState};
use gymnasium::metrics::{
    EpisodeMetric, EpisodeMetrics, MetricReduction, MetricSource, MissingMetric,
    VectorEpisodeMetrics,
};
use gymnasium::wrappers::time_limit::TimeLimit;
use gymnasium::{
    AutoResetMode, DatasetMetadata, Env, GymnasiumResult, Info, InfoFilter, JsonlTrajectoryWriter,
    RecorderOptions, ScalarTrajectoryRecorder, SyncVectorEnv, TrajectoryBatch, VectorAutoResetMode,
    VectorEnv, VectorResetOptions, VectorStepInfoSource, VectorTrajectoryRecorder, WrappedEnv,
};

const HORIZON: u64 = 3;

fn definitions() -> GymnasiumResult<Vec<EpisodeMetric>> {
    Ok(vec![
        EpisodeMetric::new(
            "selected_return",
            MetricSource::Reward,
            MetricReduction::Sum,
        )?,
        EpisodeMetric::new(
            "raw_return",
            MetricSource::Info {
                path: vec!["raw_reward".to_owned()],
                missing: MissingMetric::Error,
            },
            MetricReduction::Sum,
        )?,
    ])
}

fn environment(x: f64) -> GymnasiumResult<WrappedEnv<PointMassEnv>> {
    let native = PointMassEnv::new(PointMassConfig {
        seed: Some(7),
        initial_state: Some(PointMassState::new(x, 0.0, 0.0, 0.0)),
        ..PointMassConfig::default()
    })?;
    Ok(WrappedEnv::new(native).with_wrapper(TimeLimit::try_new(HORIZON)?))
}

fn options() -> RecorderOptions {
    // Retain the complete nested summary; key_paths selects individual leaves, not subtrees.
    RecorderOptions::new().with_info_filter(InfoFilter::all())
}

fn metadata(mode: &str) -> DatasetMetadata {
    DatasetMetadata::new(mode, "rs/classic_control/point_mass")
        .with_tag("reward_transform", "multiply_by_0.5")
}

fn scalar_batch() -> GymnasiumResult<TrajectoryBatch<f32, f32, f32>> {
    let mut env = environment(1.0)?;
    let mut metrics = EpisodeMetrics::new(definitions()?)?;
    let mut recorder = ScalarTrajectoryRecorder::<WrappedEnv<PointMassEnv>>::new(options());
    let reset = env.reset()?;
    metrics.reset();
    recorder.record_reset(&reset.observation, &reset.info)?;
    for _ in 0..HORIZON {
        let action = PointMassEnv::action(-0.5, 0.0)?;
        let mut step = env.step(action.clone())?;
        step.info.insert("raw_reward", step.reward);
        step.reward *= 0.5;
        metrics.record_step(&mut step)?;
        recorder.record_step(
            &action,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            &step.info,
        )?;
        if step.terminated || step.truncated {
            break;
        }
    }
    env.close()?;
    Ok(recorder.into_trajectory_batch(metadata("scalar")))
}

fn vector_batch() -> GymnasiumResult<TrajectoryBatch<f32, f32, f32>> {
    let mut env = SyncVectorEnv::from_envs(
        vec![environment(1.0)?, environment(2.0)?],
        VectorAutoResetMode::SameStep,
    )?;
    let mut metrics = VectorEpisodeMetrics::new(2, definitions()?)?;
    let mut recorder = VectorTrajectoryRecorder::<f32, f32, f32>::new(
        2,
        options().with_auto_reset_mode(AutoResetMode::SameStep),
    );
    let reset = env.reset(VectorResetOptions::new())?;
    metrics.record_reset(&env, &reset)?;
    recorder.record_reset(&env, &reset)?;
    for _ in 0..HORIZON {
        let action = gymnasium::batch_tensors(&[
            PointMassEnv::action(-0.5, 0.0)?,
            PointMassEnv::action(-0.5, 0.0)?,
        ])?;
        let mut step = env.step(action.clone())?;
        for worker in step.worker_steps(env.num_envs())? {
            let Some(source) = worker.transition_info_source() else {
                continue;
            };
            let index = worker.worker_index();
            let mut raw = Info::new();
            raw.insert("raw_reward", step.rewards[index]);
            match source {
                VectorStepInfoSource::Infos => step.infos.insert_worker_info(index, raw)?,
                VectorStepInfoSource::FinalInfos => {
                    step.final_infos.insert_worker_info(index, raw)?;
                }
            }
            step.rewards[index] *= 0.5;
        }
        metrics.record_step(&env, &mut step)?;
        recorder.record_step(&env, &action, &step)?;
    }
    env.close()?;
    Ok(recorder.into_trajectory_batch(metadata("vector")))
}

fn main() -> GymnasiumResult<()> {
    let scalar = scalar_batch()?;
    let vector = vector_batch()?;
    let mut writer = JsonlTrajectoryWriter::new(io::stdout().lock());
    writer.write_batch(&scalar)?;
    writer.write_batch(&vector)?;
    writer.finish()
}
