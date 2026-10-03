//! One environment of a [`Swarm`](crate::Swarm), with its seed, action stream and statistics.

use std::collections::BTreeMap;

use gymnasium::envs::{AnyNativeContinuousEnv, AnyNativeEnv};
use gymnasium::{Env, GymnasiumError, GymnasiumResult, InfoValue, RenderOutput, ResetOptions};

use crate::{Transition, controller, rng::SplitMix64};

pub(crate) enum LaneEnv {
    Discrete(AnyNativeEnv),
    Continuous(AnyNativeContinuousEnv),
}

pub(crate) struct Lane {
    pub(crate) env: LaneEnv,
    /// Seed of the environment and of the lane's random actions, restored by
    /// [`Swarm::reset`](crate::Swarm::reset).
    pub(crate) seed: u64,
    pub(crate) rng: SplitMix64,
    pub(crate) obs: Vec<f32>,
    pub(crate) episode_return: f32,
    pub(crate) episode_steps: u64,
    /// Completed episodes and the sum of their returns since the last swarm reset or parameter
    /// write.
    pub(crate) completed: u32,
    pub(crate) return_sum: f64,
    /// The episode in flight had already stepped when a parameter write landed, so its return
    /// describes neither parameter set and is not recorded.
    pub(crate) straddles_write: bool,
    /// [`controller::act`]'s state for this lane, kept through other policies' steps by
    /// [`controller::follow`] and cleared when the episode ends.
    pub(crate) memory: controller::Memory,
    /// The lane's most recent step since construction or the last
    /// [`Swarm::reset`](crate::Swarm::reset).
    pub(crate) last: Option<Transition>,
}

impl Lane {
    /// Start a new episode, reseeding the environment first when `seed` is given.
    pub(crate) fn reset(&mut self, seed: Option<u64>) -> GymnasiumResult<()> {
        let observation = match (&mut self.env, seed) {
            (LaneEnv::Discrete(env), None) => env.reset()?.observation,
            (LaneEnv::Discrete(env), Some(seed)) => {
                env.reset_with(ResetOptions::new().with_seed(seed))?
                    .observation
            }
            (LaneEnv::Continuous(env), None) => env.reset()?.observation,
            (LaneEnv::Continuous(env), Some(seed)) => {
                env.reset_with(ResetOptions::new().with_seed(seed))?
                    .observation
            }
        };
        self.obs.clear();
        self.obs.extend(observation.iter().copied());
        self.episode_return = 0.0;
        self.episode_steps = 0;
        self.straddles_write = false;
        self.memory.clear();
        Ok(())
    }

    pub(crate) fn step(&mut self, action: &[f32]) -> GymnasiumResult<(f32, bool)> {
        let (observation, reward, terminated) = match &mut self.env {
            LaneEnv::Discrete(env) => {
                let value = action.first().copied().unwrap_or(0.0);
                if !(value.is_finite() && value >= 0.0) {
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be a non-negative integer, got {value}"
                    )));
                }
                let step = env.step(env.discrete_action(value.round() as usize)?)?;
                (step.observation, step.reward, step.terminated)
            }
            LaneEnv::Continuous(env) => {
                let step = env.step(env.continuous_action_values(action.to_vec())?)?;
                (step.observation, step.reward, step.terminated)
            }
        };
        self.obs.clear();
        self.obs.extend(observation.iter().copied());
        Ok((reward, terminated))
    }

    pub(crate) fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        match &mut self.env {
            LaneEnv::Discrete(env) => env.render(),
            LaneEnv::Continuous(env) => env.render(),
        }
    }

    pub(crate) fn render_fps(&self) -> Option<u32> {
        match &self.env {
            LaneEnv::Discrete(env) => Env::render_fps(env),
            LaneEnv::Continuous(env) => Env::render_fps(env),
        }
    }

    pub(crate) fn params_map(&self) -> BTreeMap<String, InfoValue> {
        match &self.env {
            LaneEnv::Discrete(env) => env.params_map(),
            LaneEnv::Continuous(env) => env.params_map(),
        }
    }

    pub(crate) fn set_params(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        match &mut self.env {
            LaneEnv::Discrete(env) => env.set_params_map(map),
            LaneEnv::Continuous(env) => env.set_params_map(map),
        }
    }
}
