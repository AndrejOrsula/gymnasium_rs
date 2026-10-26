//! Caller-owned curriculum inputs with independent, reproducible training and evaluation.
//!
//! Run: `cargo run --locked -p gymnasium --features envs --example curriculum_inputs`.
//! The application chooses two easy then two hard reset distributions. It samples drag at each
//! reset, seeds the training stream once, and evaluates a fixed named level on separate instances.
//! No policy learns here: actions are fixed, and the output is a deterministic tab-separated trace.
//! Vector autoreset is disabled so the application can attach each new episode's inputs and tag.

use std::collections::BTreeMap;

use gymnasium::envs::classic_control::point_mass_params::PointMassParams;
use gymnasium::envs::{PointMassConfig, PointMassEnv};
use gymnasium::{
    DomainRandomization, Env, GymnasiumError, GymnasiumResult, Info, InfoValue, ParamDistribution,
    ParamSampler, ParameterizedEnv, ResetOptions, SyncVectorEnv, TAG_KEY, TimeLimit,
    VectorAutoResetMode, VectorDomainRandomization, VectorEnv, VectorResetOptions, WrappedEnv,
};

const EPISODES: usize = 4;
const HORIZON: u64 = 3;
const SEED: u64 = 37;
type Scalar = DomainRandomization<WrappedEnv<PointMassEnv>>;
type Vector = VectorDomainRandomization<WrappedEnv<PointMassEnv>>;

#[derive(Debug, PartialEq)]
struct Trace {
    mode: &'static str,
    phase: &'static str,
    episode: usize,
    worker: usize,
    seed: Option<u64>,
    tag: String,
    params: PointMassParams,
    initial: Vec<f32>,
    rewards: Vec<f32>,
    final_observation: Vec<f32>,
}

fn environment() -> GymnasiumResult<WrappedEnv<PointMassEnv>> {
    Ok(
        WrappedEnv::new(PointMassEnv::new(PointMassConfig::default())?)
            .with_wrapper(TimeLimit::try_new(HORIZON)?),
    )
}

fn sampler() -> GymnasiumResult<ParamSampler<PointMassParams>> {
    ParamSampler::new().with(
        "drag",
        ParamDistribution::Uniform {
            low: 0.05,
            high: 0.25,
        },
    )
}

fn phase(episode: usize) -> &'static str {
    if episode < 2 { "easy" } else { "hard" }
}

fn training_reset(episode: usize, worker: usize) -> ResetOptions {
    let (low, high) = if episode < 2 { (0.5, 1.0) } else { (2.0, 2.5) };
    let options = ResetOptions::new()
        .with_params(BTreeMap::from([
            ("reset_radius_low".to_owned(), InfoValue::F64(low)),
            ("reset_radius_high".to_owned(), InfoValue::F64(high)),
        ]))
        .with_tag(format!("train/{}/{worker}/{episode}", phase(episode)));
    // Reseeding every episode would replay the first draw instead of producing a sequence.
    // Vector sampling uses one stream in ascending lane order; the lowest selected seed wins.
    if episode == 0 {
        options.with_seed(SEED + worker as u64)
    } else {
        options
    }
}

fn evaluation_reset() -> GymnasiumResult<ResetOptions> {
    Ok(PointMassEnv::level_schema()
        .split_level_map(&BTreeMap::from([
            ("drag".to_owned(), InfoValue::F64(0.35)),
            ("init_x".to_owned(), InfoValue::F64(1.25)),
            ("init_y".to_owned(), InfoValue::F64(-0.75)),
            ("init_vx".to_owned(), InfoValue::F64(0.25)),
            ("init_vy".to_owned(), InfoValue::F64(-0.5)),
        ]))?
        .into_reset_options()
        .with_seed(71)
        .with_tag("eval/fixed-v1"))
}

fn tag(info: &Info) -> GymnasiumResult<String> {
    match info.get(TAG_KEY) {
        Some(InfoValue::String(tag)) => Ok(tag.clone()),
        _ => Err(GymnasiumError::ValueError(
            "native reset did not echo the episode tag".to_owned(),
        )),
    }
}

fn scalar_episode(
    env: &mut Scalar,
    options: ResetOptions,
    phase: &'static str,
    episode: usize,
) -> GymnasiumResult<Trace> {
    let seed = options.seed();
    let reset = env.reset_with(options)?;
    let mut trace = Trace {
        mode: "scalar",
        phase,
        episode,
        worker: 0,
        seed,
        tag: tag(&reset.info)?,
        params: *env.env().params(),
        initial: reset.observation.iter().copied().collect(),
        rewards: Vec::new(),
        final_observation: Vec::new(),
    };
    for _ in 0..HORIZON {
        let step = env.step(PointMassEnv::action(-0.5, 0.25)?)?;
        trace.rewards.push(step.reward);
        trace.final_observation = step.observation.iter().copied().collect();
        if step.terminated || step.truncated {
            break;
        }
    }
    Ok(trace)
}

fn vector_episode(
    env: &mut Vector,
    options: [ResetOptions; 2],
    phase: &'static str,
    episode: usize,
) -> GymnasiumResult<Vec<Trace>> {
    let seeds = options.each_ref().map(ResetOptions::seed);
    let reset = env.reset(
        VectorResetOptions::new()
            .with_reset_mask(vec![true, true])
            .with_worker_options(Vec::from(options)),
    )?;
    let mut traces = (0..2)
        .map(|worker| {
            Ok(Trace {
                mode: "vector",
                phase,
                episode,
                worker,
                seed: seeds[worker],
                tag: tag(&reset.infos.worker_info(worker)?)?,
                params: *env.worker_params(worker)?,
                initial: reset
                    .observations
                    .iter()
                    .skip(worker * 4)
                    .take(4)
                    .copied()
                    .collect(),
                rewards: Vec::new(),
                final_observation: Vec::new(),
            })
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    for _ in 0..HORIZON {
        let action = PointMassEnv::action(-0.5, 0.25)?;
        let step = env.step(gymnasium::batch_tensors(&[action.clone(), action])?)?;
        for (worker, trace) in traces.iter_mut().enumerate() {
            trace.rewards.push(step.rewards[worker]);
            trace.final_observation = step
                .observations
                .iter()
                .skip(worker * 4)
                .take(4)
                .copied()
                .collect();
        }
        if step
            .terminations
            .iter()
            .zip(&step.truncations)
            .all(|(terminated, truncated)| *terminated || *truncated)
        {
            break;
        }
    }
    Ok(traces)
}

fn scalar_evaluation() -> GymnasiumResult<Trace> {
    let mut env = DomainRandomization::new(environment()?, ParamSampler::new());
    let trace = scalar_episode(&mut env, evaluation_reset()?, "evaluation", 0)?;
    env.close()?;
    Ok(trace)
}

fn vector_environment(sampler: ParamSampler<PointMassParams>) -> GymnasiumResult<Vector> {
    VectorDomainRandomization::new(
        SyncVectorEnv::from_envs(
            vec![environment()?, environment()?],
            VectorAutoResetMode::Disabled,
        )?,
        sampler,
    )
}

fn vector_evaluation() -> GymnasiumResult<Vec<Trace>> {
    let mut env = vector_environment(ParamSampler::new())?;
    let traces = vector_episode(
        &mut env,
        [evaluation_reset()?, evaluation_reset()?],
        "evaluation",
        0,
    )?;
    env.close()?;
    Ok(traces)
}

fn scalar_training(interleave_evaluation: bool) -> GymnasiumResult<Vec<Trace>> {
    let mut env = DomainRandomization::new(environment()?, sampler()?);
    let mut traces = Vec::new();
    for episode in 0..EPISODES {
        traces.push(scalar_episode(
            &mut env,
            training_reset(episode, 0),
            phase(episode),
            episode,
        )?);
        if interleave_evaluation {
            scalar_evaluation()?;
        }
    }
    env.close()?;
    Ok(traces)
}

fn vector_training(interleave_evaluation: bool) -> GymnasiumResult<Vec<Trace>> {
    let mut env = vector_environment(sampler()?)?;
    let mut traces = Vec::new();
    for episode in 0..EPISODES {
        traces.extend(vector_episode(
            &mut env,
            [training_reset(episode, 0), training_reset(episode, 1)],
            phase(episode),
            episode,
        )?);
        if interleave_evaluation {
            vector_evaluation()?;
        }
    }
    env.close()?;
    Ok(traces)
}

fn main() -> GymnasiumResult<()> {
    let mut traces = scalar_training(/* interleave_evaluation = */ true)?;
    traces.push(scalar_evaluation()?);
    traces.extend(vector_training(/* interleave_evaluation = */ true)?);
    traces.extend(vector_evaluation()?);
    println!(
        "mode\tphase\tepisode\tworker\treset_seed\ttag\tdrag\tradius_low\tradius_high\tinitial\trewards\tfinal_observation"
    );
    for trace in traces {
        println!(
            "{}\t{}\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{:?}\t{:?}\t{:?}",
            trace.mode,
            trace.phase,
            trace.episode,
            trace.worker,
            trace.seed,
            trace.tag,
            trace.params.drag,
            trace.params.reset_radius_low,
            trace.params.reset_radius_high,
            trace.initial,
            trace.rewards,
            trace.final_observation
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curriculum_training_replays_and_evaluation_does_not_consume_training_streams() {
        for run in [scalar_training, vector_training] {
            let baseline =
                run(/* interleave_evaluation = */ false).expect("training run should complete");
            assert_eq!(
                baseline,
                run(/* interleave_evaluation = */ false)
                    .expect("repeated training run should complete")
            );
            assert_eq!(
                baseline,
                run(/* interleave_evaluation = */ true)
                    .expect("interleaved training run should complete")
            );
            for trace in baseline {
                let radius = f64::from(trace.initial[0]).hypot(f64::from(trace.initial[1]));
                let (low, high) = if trace.episode < 2 {
                    (0.5, 1.0)
                } else {
                    (2.0, 2.5)
                };
                assert_eq!(trace.params.reset_radius_low, low);
                assert_eq!(trace.params.reset_radius_high, high);
                assert!(
                    radius >= low - 1e-6 && radius <= high + 1e-6,
                    "sampled radius {radius} outside expected interval [{low}, {high}]"
                );
                assert!(
                    (0.05..0.25).contains(&trace.params.drag),
                    "sampled drag {} outside expected interval [0.05, 0.25)",
                    trace.params.drag
                );
                assert_eq!(trace.seed.is_some(), trace.episode == 0);
                assert_eq!(trace.rewards.len(), HORIZON as usize);
            }
        }
    }

    #[test]
    fn curriculum_fixed_evaluation_has_identical_scalar_and_vector_trajectories() {
        let scalar = scalar_evaluation().expect("fixed scalar evaluation should complete");
        assert_eq!(
            scalar,
            scalar_evaluation().expect("repeated fixed scalar evaluation should complete")
        );
        assert_eq!(scalar.initial, vec![1.25, -0.75, 0.25, -0.5]);
        assert_eq!(scalar.params.drag, 0.35);
        assert_eq!(scalar.tag, "eval/fixed-v1");
        for vector in vector_evaluation().expect("fixed vector evaluation should complete") {
            assert_eq!(vector.params, scalar.params);
            assert_eq!(vector.tag, scalar.tag);
            assert_eq!(vector.initial, scalar.initial);
            assert_eq!(vector.rewards, scalar.rewards);
            assert_eq!(vector.final_observation, scalar.final_observation);
        }
    }
}
