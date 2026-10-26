//! Compose rewards from real PointMass transitions, retaining native rewards for comparison.
//!
//! Run: `cargo run --locked -p gymnasium --features envs --example reward_composition`.
//! All geometry and the finite episode horizon remain explicit task choices. The environment
//! retains its default reward; this application chooses the composed reward for its consumer.

use gymnasium::envs::{PointMassConfig, PointMassEnv, PointMassState};
use gymnasium::reward::{
    RewardComponent, RewardComposer, RewardNormalization, RewardShape, RewardTerm, RewardTiming,
};
use gymnasium::wrappers::time_limit::TimeLimit;
use gymnasium::{Env, GymnasiumError, GymnasiumResult, WrappedEnv};

fn main() -> GymnasiumResult<()> {
    const HORIZON: u32 = 4;
    let reward = RewardComposer::new(
        vec![
            RewardComponent::new(
                "tracking",
                RewardTerm::new(2.0, RewardShape::Gaussian { scale: 1.0 })?,
                RewardTiming::EveryStep,
            )?,
            RewardComponent::new(
                "speed_cost",
                RewardTerm::new(-0.1, RewardShape::Quadratic { limit: 1.0 })?,
                RewardTiming::EveryStep,
            )?,
            RewardComponent::new(
                "termination_bonus",
                RewardTerm::new(1.0, RewardShape::Constant)?,
                RewardTiming::OnTermination,
            )?,
            RewardComponent::new(
                "end_cost",
                RewardTerm::new(-0.25, RewardShape::Constant)?,
                RewardTiming::OnEpisodeEnd,
            )?,
        ],
        RewardNormalization::DenseHorizon { max_steps: HORIZON },
    )?;
    let native = PointMassEnv::new(PointMassConfig {
        seed: Some(7),
        initial_state: Some(PointMassState::new(1.0, 0.0, 0.0, 0.0)),
        ..PointMassConfig::default()
    })?;
    let mut env = WrappedEnv::new(native).with_wrapper(TimeLimit::try_new(u64::from(HORIZON))?);
    env.reset()?;
    for index in 0..HORIZON {
        let mut step = env.step(PointMassEnv::action(-0.5, 0.0)?)?;
        let state = env.inner().state().ok_or_else(|| {
            GymnasiumError::EnvLifecycleError("PointMass state missing after step".to_owned())
        })?;
        let outcome = reward.evaluate_detailed(
            &[state.x.hypot(state.y), state.vx.hypot(state.vy), 0.0, 0.0],
            step.terminated,
            step.truncated,
        )?;
        // RewardType is f32 here: check narrowing before publishing the selected reward.
        let selected_reward = outcome.total() as f32;
        if !selected_reward.is_finite() {
            return Err(GymnasiumError::ValueError(
                "composed reward exceeds f32 range".to_owned(),
            ));
        }
        let native_reward = step.reward;
        step.info.insert("native_reward", native_reward);
        outcome.write_info(&mut step.info)?;
        step.reward = selected_reward;
        println!(
            "step={} native={native_reward:.6} composed={:.6} terminated={} truncated={}",
            index + 1,
            step.reward,
            step.terminated,
            step.truncated
        );
        if step.terminated || step.truncated {
            for term in outcome.contributions() {
                println!(
                    "  {} active={} raw={:.6} reward={:.6}",
                    term.name(),
                    term.active(),
                    term.raw(),
                    term.reward()
                );
            }
            break;
        }
    }
    env.close()
}
