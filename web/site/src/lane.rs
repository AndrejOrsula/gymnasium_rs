//! One environment of a [`Swarm`](crate::Swarm), with its seed, action stream and statistics.

use std::collections::BTreeMap;

use gymnasium::envs::{AnyNativeFamilyEnv, catalog::NativeFamilyAction};
use gymnasium::{GymnasiumError, GymnasiumResult, InfoValue, RenderOutput, ResetOptions};

use crate::{Transition, controller, rng::SplitMix64};

pub(crate) struct Lane {
    pub(crate) env: AnyNativeFamilyEnv,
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
        let observation = match seed {
            None => self.env.reset()?.observation,
            Some(seed) => {
                self.env
                    .reset_with(ResetOptions::new().with_seed(seed))?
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
        // The page hands every action over as `f32`s; only a discrete row needs them read back as
        // an index.
        let action = match &self.env {
            AnyNativeFamilyEnv::Discrete(_) => {
                let value = action.first().copied().unwrap_or(0.0);
                if !(value.is_finite() && value >= 0.0) {
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be a non-negative integer, got {value}"
                    )));
                }
                NativeFamilyAction::Discrete(value.round() as usize)
            }
            AnyNativeFamilyEnv::Continuous(_) => NativeFamilyAction::Continuous(action.to_vec()),
        };
        let step = self.env.step_action(action)?;
        self.obs.clear();
        self.obs.extend(step.observation.iter().copied());
        Ok((step.reward, step.terminated))
    }

    pub(crate) fn render(&mut self) -> GymnasiumResult<RenderOutput> {
        self.env.render()
    }

    pub(crate) fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    pub(crate) fn params_map(&self) -> BTreeMap<String, InfoValue> {
        self.env.params_map()
    }

    pub(crate) fn set_params(&mut self, map: &BTreeMap<String, InfoValue>) -> GymnasiumResult<()> {
        self.env.set_params_map(map)
    }
}
