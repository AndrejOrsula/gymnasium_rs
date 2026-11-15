//! Catalog CartPole behind the producer's environment seam, acting under a
//! seeded uniform random policy.

use gymnasium::envs::{AnyNativeEnv, CART_POLE_ID, NativeEnvCatalog, NativeEnvConfig};
use gymnasium::{Env, RenderMode, RenderOutput, Scene};
use rand::rngs::StdRng;

use super::producer::{ProducedStep, ProducerEnvironment};

const ENV_SEED: u64 = 0xda_5a_b0_4d;
const POLICY_SEED: u64 = 0xca_47_f0_1e;

pub(super) struct CartPoleProducerEnvironment {
    env: AnyNativeEnv,
    policy: StdRng,
}

impl CartPoleProducerEnvironment {
    pub(super) fn try_new() -> Result<Self, String> {
        use rand::SeedableRng;

        NativeEnvCatalog::new()
            .and_then(|catalog| {
                catalog.make(
                    // The dashboard steps Gymnasium's discrete CartPole; the
                    // row's default is the continuous Control Suite form.
                    NativeEnvConfig::new(CART_POLE_ID)
                        .with_option("action", "discrete")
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
        let kind_name = match self
            .env
            .render()
            .map_err(|error| format!("render CartPole: {error}"))?
        {
            RenderOutput::Scene(scene) => return Ok(scene),
            RenderOutput::None => "none",
            RenderOutput::Text(_) => "text",
            RenderOutput::RgbArray { .. } => "rgb_array",
            RenderOutput::Opaque(output) => output.type_name(),
            output => output.kind_name(),
        };
        Err(format!(
            "CartPole returned '{kind_name}' instead of scene output"
        ))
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
        use gymnasium::space::SpaceSampleUniform;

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
        let mut first = CartPoleProducerEnvironment::try_new().expect("first CartPole");
        let mut second = CartPoleProducerEnvironment::try_new().expect("second CartPole");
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
