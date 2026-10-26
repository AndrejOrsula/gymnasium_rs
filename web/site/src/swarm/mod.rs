//! The batch of lanes the page steps, its catalog, and its action policies.
//!
//! [`Swarm`] owns the simulator and every lane's bookkeeping. Its concerns live in submodules:
//! `lanes` the catalog rows, their lane budgets and the all-or-nothing per-lane parameter writes;
//! `policy` the action policies and how each lane's action is chosen; `action` the action space's
//! admission, mapping and sampling rules; `stats` each lane's last transition and the episode
//! statistics; `resident` (browser builds only) the resident (CubeCL) bridge: its construction,
//! asynchronous step and read, and device-failure state.

mod action;
mod lanes;
mod policy;
#[cfg(target_arch = "wasm32")]
mod resident;
mod stats;
#[expect(
    clippy::module_inception,
    reason = "Keep the private leaf named after its primary Swarm type."
)]
mod swarm;

pub use lanes::{ENVIRONMENTS, MAX_LANES, SweepAxis, max_lanes};
pub use policy::Policy;
#[cfg(target_arch = "wasm32")]
pub(crate) use resident::{refresh, step_resident};
pub use stats::Transition;
pub use swarm::Swarm;

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "mapped actions and packed values are exact by construction"
)]
mod tests {
    use super::*;
    use crate::pack_scene;
    use gymnasium::envs::{
        ContinuousAction, DiscreteAction, NativeEnvCatalog, NativeVectorEnvConfig,
    };
    use gymnasium::{TensorLike, VectorAutoResetMode, VectorEnv};

    #[test]
    fn every_environment_builds_steps_and_renders() {
        for (short, id) in ENVIRONMENTS {
            for policy in [Policy::Random, Policy::Controller, Policy::Editable] {
                let mut swarm = Swarm::new(short, 3, 7).unwrap();
                assert_eq!(swarm.env_id(), *id);
                for _ in 0..50 {
                    swarm.step(&policy).unwrap();
                }
                assert_eq!(swarm.total_steps(), 150);
                let mut packed = Vec::new();
                pack_scene(&swarm.scene(2).unwrap(), &mut packed);
                assert!(packed[0] >= 1.0, "{short} rendered no primitives");
                assert!(
                    swarm.render_fps().is_some_and(|fps| fps > 0),
                    "{short} has no rate"
                );
            }
        }
    }

    #[test]
    fn rapier_scalar_fallback_matches_catalog_same_step_traces_and_truncates() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let lanes = 2;
        let seeds = (0..lanes)
            .map(|lane| Some(73 + lane as u64))
            .collect::<Vec<_>>();
        let mut direct = catalog
            .make_continuous_vector(
                NativeVectorEnvConfig::new("rs/physics/reacher", lanes)
                    .with_worker_seeds(seeds.clone())
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )
            .unwrap();
        let initial = direct.reset(gymnasium::VectorResetOptions::new()).unwrap();
        let mut swarm = Swarm::new("reacher", lanes, 73).unwrap();
        assert_eq!(
            initial.observations.to_vec().unwrap(),
            (0..lanes)
                .flat_map(|lane| swarm.observation(lane).unwrap().iter().copied())
                .collect::<Vec<_>>()
        );

        let actions = vec![0.0; lanes * 2];
        let mut saw_same_step_reset = false;
        let mut saw_registered_truncation = false;
        for _ in 0..205 {
            let input = ContinuousAction::from_shape_vec(&[lanes, 2][..], actions.clone()).unwrap();
            let output = direct.step(input).unwrap();
            swarm.step(&Policy::Manual(vec![0.0, 0.0])).unwrap();
            let observed = output.observations.to_vec().unwrap();
            for lane in 0..lanes {
                let transition = swarm.last_transition(lane).unwrap();
                assert_eq!(transition.reward, output.rewards[lane]);
                assert_eq!(transition.terminated, output.terminations[lane]);
                assert_eq!(transition.truncated, output.truncations[lane]);
                let start = lane * 14;
                assert_eq!(
                    swarm.observation(lane).unwrap(),
                    &observed[start..start + 14]
                );
                if output.final_observation_mask[lane] {
                    saw_same_step_reset = true;
                    assert!(transition.terminated || transition.truncated);
                    saw_registered_truncation |= transition.truncated;
                    let terminal = output
                        .final_observations
                        .as_ref()
                        .unwrap()
                        .to_vec()
                        .unwrap();
                    assert_ne!(&observed[start..start + 14], &terminal[start..start + 14]);
                }
            }
        }
        assert!(
            saw_same_step_reset,
            "registered Reacher limit did not truncate"
        );
        assert!(saw_registered_truncation, "Reacher did not truncate");

        let mut pusher = Swarm::new("pusher", 1, 5).unwrap();
        let mut pusher_truncated = false;
        for _ in 0..900 {
            pusher.step(&Policy::Manual(vec![0.0, 0.0])).unwrap();
            if pusher.last_transition(0).is_some_and(|step| step.truncated) {
                pusher_truncated = true;
                break;
            }
        }
        assert!(pusher_truncated);
    }

    #[test]
    fn rapier_discrete_scalar_fallback_retains_terminal_signal_and_same_step_reset() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut direct = catalog
            .make_discrete_vector(
                NativeVectorEnvConfig::new("rs/physics/lander", 1)
                    .with_worker_seeds(vec![Some(31)])
                    .with_auto_reset_mode(VectorAutoResetMode::SameStep),
            )
            .unwrap();
        direct.reset(gymnasium::VectorResetOptions::new()).unwrap();
        let mut swarm = Swarm::new("lander", 1, 31).unwrap();
        let mut saw_terminal_reset = false;
        for _ in 0..100 {
            let input = DiscreteAction::from_shape_vec(&[1, 1][..], vec![0]).unwrap();
            let output = direct.step(input).unwrap();
            swarm.step(&Policy::Manual(vec![0.0])).unwrap();
            let transition = swarm.last_transition(0).unwrap();
            assert_eq!(transition.reward, output.rewards[0]);
            assert_eq!(transition.terminated, output.terminations[0]);
            assert_eq!(transition.truncated, output.truncations[0]);
            assert_eq!(
                swarm.observation(0).unwrap(),
                output.observations.to_vec().unwrap().as_slice()
            );
            if output.final_observation_mask[0] {
                assert!(transition.terminated);
                assert!(!transition.truncated, "Lander terminated at its limit");
                let terminal = output
                    .final_observations
                    .as_ref()
                    .unwrap()
                    .to_vec()
                    .unwrap();
                assert_ne!(swarm.observation(0).unwrap(), &terminal);
                saw_terminal_reset = true;
                break;
            }
        }
        assert!(saw_terminal_reset, "zero-control Lander did not terminate");
    }

    #[test]
    fn lanes_are_fresh_until_their_episode_takes_a_step() {
        let mut swarm = Swarm::new("mountaincar", 4, 3).unwrap();
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(true)));
        swarm.step(&Policy::Random).unwrap();
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(false)));
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        for _ in 1..limit {
            swarm.step(&Policy::Random).unwrap();
        }
        // Random actions never reach MountainCar's flag, so every lane truncates on this step.
        assert_eq!(swarm.episodes(), 4);
        assert!((0..4).all(|lane| swarm.fresh(lane) == Some(true)));
        assert_eq!(swarm.fresh(4), None);
    }

    #[test]
    fn a_reset_swarm_replays_a_new_one() {
        for (short, _) in ENVIRONMENTS {
            let mut used = Swarm::new(short, 3, 8).unwrap();
            for _ in 0..30 {
                used.step(&Policy::Random).unwrap();
            }
            used.reset().unwrap();
            let mut fresh = Swarm::new(short, 3, 8).unwrap();
            for _ in 0..30 {
                for lane in 0..3 {
                    assert_eq!(used.observation(lane), fresh.observation(lane), "{short}");
                }
                used.step(&Policy::Random).unwrap();
                fresh.step(&Policy::Random).unwrap();
            }
        }
    }
}
