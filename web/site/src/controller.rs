//! Hand-written demo controllers, one per catalog row.
//!
//! These are small textbook heuristics (a linear balance law, energy pumping, a PD law, a short
//! lookahead search) tuned for the default parameters so the page has something purposeful to
//! show before anyone trains anything. They are not learned policies and make no optimality
//! claim; learning belongs to Oniro, whose playground the site embeds separately.

mod config;
mod dispatch;
mod flappy;
mod physics;
mod toy;

pub use config::{Config, Parameter};
pub use dispatch::{Memory, Scratch, act, act_configured, covers, follow, schema};
pub use flappy::FlappyMemory;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_configured_laws_match_legacy_actions() {
        let cases: &[(&str, &[f32])] = &[
            ("cartpole", &[0.2, 0.1, 0.05, 0.1]),
            ("mountaincar", &[-0.5, 0.001]),
            ("acrobot", &[0.0, 1.0, 0.0, 1.0, -0.1, 0.0]),
            ("pendulum", &[0.8, 0.6, -0.3]),
            ("pointmass", &[0.2, -0.1, 0.3, -0.4]),
            ("mountaincarcontinuous", &[-0.5, 0.03]),
        ];
        for &(env, obs) in cases {
            let mut legacy = Vec::new();
            let mut configured = Vec::new();
            assert!(act(
                env,
                obs,
                &mut Memory::default(),
                &mut Scratch::default(),
                &mut legacy
            ));
            let config = Config::new(env).unwrap();
            assert!(act_configured(
                env,
                obs,
                &config,
                &mut Memory::default(),
                &mut Scratch::default(),
                &mut configured
            ));
            assert_eq!(legacy, configured, "{env}");
        }
        let obs = flappy::frame(8.0, 16.0, 8.0, 3.0);
        let mut legacy = Vec::new();
        let mut configured = Vec::new();
        assert!(act(
            "flappy",
            &obs,
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut legacy
        ));
        assert!(act_configured(
            "flappy",
            &obs,
            &Config::new("flappy").unwrap(),
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut configured
        ));
        assert_eq!(legacy, configured, "flappy");
    }

    #[test]
    fn finite_extreme_observations_fail_with_an_empty_action() {
        let mut action = vec![42.0];
        let observation = [f32::MAX, 0.0, -f32::MAX, 0.0];
        assert!(!act(
            "pointmass",
            &observation,
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut action,
        ));
        assert_eq!(action, [] as [f32; 0]);

        let observation = [f32::MAX, 0.0, 0.0, 0.0];
        action.push(42.0);
        assert!(!act(
            "pointmass",
            &observation,
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut action,
        ));
        assert_eq!(action, [] as [f32; 0]);

        let config = Config::new("pointmass").unwrap();
        action.push(42.0);
        assert!(!act_configured(
            "pointmass",
            &observation,
            &config,
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut action,
        ));
        assert_eq!(action, [] as [f32; 0]);

        action.push(42.0);
        assert!(!act_configured(
            "pointmass",
            &observation,
            &config,
            &mut Memory::default(),
            &mut Scratch::default(),
            &mut action,
        ));
        assert_eq!(action, [] as [f32; 0]);
    }

    #[test]
    fn each_legacy_law_exposes_an_action_affecting_setting() {
        let cases: &[(&str, &[f32], usize, f32)] = &[
            ("cartpole", &[0.1, -0.5, 0.01, 0.0], 2, 20.0),
            ("mountaincar", &[-0.5, 0.001], 0, 0.002),
            ("acrobot", &[0.0, 0.0, 0.0, 0.0, 0.1, 0.0], 0, 0.2),
            ("pendulum", &[1.0, 0.1, 0.0], 1, 1.0),
            ("pointmass", &[0.1, 0.0, 0.0, 0.0], 0, 1.0),
        ];
        for &(env, obs, index, replacement) in cases {
            let mut config = Config::new(env).unwrap();
            let before = config.values().to_vec();
            let mut after = before.clone();
            after[index] = replacement;
            config.replace(&after).unwrap();
            let mut a = Vec::new();
            let mut b = Vec::new();
            assert!(act_configured(
                env,
                obs,
                &Config::new(env).unwrap(),
                &mut Memory::default(),
                &mut Scratch::default(),
                &mut a,
            ));
            assert!(act_configured(
                env,
                obs,
                &config,
                &mut Memory::default(),
                &mut Scratch::default(),
                &mut b,
            ));
            assert_ne!(a, b, "{env} parameter {index} did not affect the action");
        }
    }
}
