//! Catalog CartPole behind the producer's environment seam, acting under a
//! seeded uniform random policy.

use gymnasium::{
    Env, RenderMode, RenderOutput, Scene,
    envs::{AnyNativeEnv, CART_POLE_ID, NativeEnvCatalog, NativeEnvConfig},
    space::SpaceSampleUniform,
};
use rand::{SeedableRng, rngs::StdRng};

use super::producer::{ProducedStep, ProducerEnvironment};

const ENV_SEED: u64 = 0xDA_5A_B0_4D;
const POLICY_SEED: u64 = 0xCA_47_F0_1E;

pub(super) struct CartPoleProducerEnvironment {
    env: AnyNativeEnv,
    policy: StdRng,
}

impl CartPoleProducerEnvironment {
    pub(super) fn new() -> Result<Self, String> {
        NativeEnvCatalog::new()
            .and_then(|catalog| {
                catalog.make(
                    NativeEnvConfig::new(CART_POLE_ID)
                        .with_seed(ENV_SEED)
                        .with_render_mode(RenderMode::Scene),
                )
            })
            .map(|env| Self {
                env,
                policy: StdRng::seed_from_u64(POLICY_SEED),
            })
            .map_err(|error| format!("construct CartPole: {error}"))
    }

    fn scene(&mut self) -> Result<Scene, String> {
        match self
            .env
            .render()
            .map_err(|error| format!("render CartPole: {error}"))?
        {
            RenderOutput::Scene(scene) => Ok(scene),
            output => Err(format!(
                "CartPole returned '{}' instead of scene output",
                output.kind_name()
            )),
        }
    }
}

impl ProducerEnvironment for CartPoleProducerEnvironment {
    fn reset(&mut self) -> Result<Scene, String> {
        self.env
            .reset()
            .map_err(|error| format!("reset CartPole: {error}"))?;
        self.scene()
    }

    fn step(&mut self) -> Result<ProducedStep, String> {
        let action = self
            .env
            .action_space()
            .sample(&mut self.policy)
            .map_err(|error| format!("sample CartPole action: {error}"))?;
        let transition = self
            .env
            .step(action)
            .map_err(|error| format!("step CartPole: {error}"))?;
        let scene = self.scene()?;
        Ok(ProducedStep {
            scene,
            reward: f64::from(transition.reward),
            terminated: transition.terminated,
            truncated: transition.truncated,
        })
    }

    fn close(&mut self) -> Result<(), String> {
        self.env
            .close()
            .map_err(|error| format!("close CartPole: {error}"))
    }
}

#[cfg(test)]
mod tests {
    use gymnasium::envs::CART_POLE_MAX_EPISODE_STEPS;

    use super::*;

    #[test]
    fn catalog_cartpole_factory_is_seeded_and_time_limited() {
        let mut first = CartPoleProducerEnvironment::new().expect("first CartPole");
        let mut second = CartPoleProducerEnvironment::new().expect("second CartPole");
        assert_eq!(
            first.env.spec().max_episode_steps(),
            Some(CART_POLE_MAX_EPISODE_STEPS)
        );
        assert_eq!(
            first.reset().expect("first reset"),
            second.reset().expect("second reset")
        );

        for _ in 0..8 {
            let first_step = first.step().expect("first step");
            let second_step = second.step().expect("second step");
            assert_eq!(first_step.scene, second_step.scene);
            assert_eq!(first_step.reward, second_step.reward);
            assert_eq!(first_step.terminated, second_step.terminated);
            assert_eq!(first_step.truncated, second_step.truncated);
            if first_step.terminated || first_step.truncated {
                break;
            }
        }
        first.close().expect("close first CartPole");
        second.close().expect("close second CartPole");
    }
}
