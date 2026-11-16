//! The action policies and how each lane's action is chosen from them.

use gymnasium::{GymnasiumError, GymnasiumResult};

use super::action::{self, ActionDomain};
#[cfg(target_arch = "wasm32")]
use super::swarm::Simulator;
use super::swarm::Swarm;
use crate::controller;
use crate::legal::LegalActions;
use crate::pretrained;

/// How a swarm chooses its actions.
#[derive(Clone, Debug, PartialEq)]
pub enum Policy {
    /// Uniform samples from the action space.
    Random,
    /// The hand-written heuristic in [`controller`] for this environment.
    Controller,
    /// A shipped, environment-specific policy.
    Pretrained,
    /// A visitor-editable environment-specific neural policy.
    Editable,
    /// One externally supplied action, applied to every lane.
    Manual(Vec<f32>),
}

impl Swarm {
    /// JSON metadata describing the active heuristic and its settings.
    #[must_use]
    pub fn heuristic_info(&self) -> String {
        self.heuristic.info_json()
    }

    /// Current heuristic settings in their published order.
    #[must_use]
    pub fn heuristic_values(&self) -> &[f32] {
        self.heuristic.values()
    }

    /// Replace the heuristic's settings atomically; see [`controller::Config::replace`].
    ///
    /// # Errors
    ///
    /// Propagates [`controller::Config::replace`]'s [`GymnasiumError::ValueError`] for a wrong
    /// value count or an out-of-range or non-integer value, leaving the settings unchanged.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn set_heuristic_values(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.heuristic.replace(values)
    }

    /// Restore the heuristic's default settings.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn reset_heuristic(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.heuristic.reset();
        Ok(())
    }

    /// JSON metadata describing the editable policy and its architecture.
    #[must_use]
    pub fn editable_policy_info(&self) -> String {
        self.editable.info_json().to_owned()
    }

    /// Editable policy weights in their published order.
    #[must_use]
    pub fn editable_weights(&self) -> &[f32] {
        self.editable.values()
    }

    /// Replace the editable policy's weights atomically, in their published order.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `values` does not hold exactly one value per
    /// weight or any value is not finite or lies outside `[-100, 100]`; the weights are then
    /// unchanged.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn set_editable_weights(&mut self, values: &[f32]) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.editable.replace(values)
    }

    /// Restore the editable policy's default weights.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    pub fn reset_editable_policy(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        self.editable.reset();
        Ok(())
    }

    /// Choose every lane's action into `self.actions`.
    pub(super) fn fill_actions(&mut self, policy: &Policy) -> GymnasiumResult<()> {
        self.actions.clear();
        for index in 0..self.lanes.len() {
            self.choose(index, policy)?;
            self.actions.extend_from_slice(&self.action);
        }
        Ok(())
    }

    /// Pick `lane`'s next action into `self.action` and return it. A step the controller did not
    /// choose still reaches its memory, so it can take over mid-episode.
    fn choose(&mut self, lane: usize, policy: &Policy) -> GymnasiumResult<&[f32]> {
        self.action.clear();
        let Self {
            sim,
            lanes,
            action,
            scratch,
            pretrained_scratch,
            heuristic,
            editable,
            editable_scratch,
            domain,
            short_name,
            ..
        } = self;
        #[cfg(target_arch = "wasm32")]
        if let Simulator::Resident(resident) = sim
            && resident.ended[lane]
        {
            // This step resets the lane and ignores its action, which must still be admissible.
            action::neutral_action(domain, action);
            return Ok(&self.action);
        }
        let obs = sim
            .observation(lane)
            .expect("every lane has an observation once the batch is reset");
        let lane = &mut lanes[lane];
        let mut flappy_history = lane.flappy_features.clone();
        let mut flappy_features = [0.0; 6];
        if *short_name == "flappy" {
            flappy_features = if lane.episode_steps == 0 || !lane.flappy_features_initialized {
                flappy_history.reset(obs)?
            } else {
                flappy_history.observe(obs)?
            };
        }
        let legal = LegalActions::from_observation(short_name, obs).ok_or_else(|| {
            GymnasiumError::ValueError(format!("invalid action mask for {short_name}"))
        })?;
        match policy {
            Policy::Manual(manual) => action.extend_from_slice(manual),
            Policy::Controller => {
                if !controller::act_configured(
                    short_name,
                    obs,
                    heuristic,
                    &mut lane.memory,
                    scratch,
                    action,
                ) {
                    return Err(GymnasiumError::ValueError(format!(
                        "heuristic refused observation for environment {short_name:?}"
                    )));
                }
            }
            Policy::Pretrained => {
                let policy = pretrained::for_env(short_name)
                    .expect("pretrained policy availability checked before choosing");
                action.resize(policy.action_dim(), 0.0);
                let model_obs: &[f32] = match policy.preprocessing {
                    pretrained::Preprocessing::FlappyPixelsV1 => &flappy_features,
                    pretrained::Preprocessing::Identity
                    | pretrained::Preprocessing::TaxiOneHotV1 => obs,
                };
                let chose = policy.act(model_obs, pretrained_scratch, action);
                if !chose {
                    return Err(GymnasiumError::ValueError(format!(
                        "RL policy refused observation for environment {short_name:?}"
                    )));
                }
                domain.map_pretrained(action)?;
            }
            Policy::Editable => {
                action.resize(editable.action_dim(), 0.0);
                let model_obs: &[f32] = match editable.preprocessing() {
                    pretrained::Preprocessing::FlappyPixelsV1 => &flappy_features,
                    pretrained::Preprocessing::Identity
                    | pretrained::Preprocessing::TaxiOneHotV1 => obs,
                };
                if !editable.act(model_obs, editable_scratch, action) {
                    return Err(GymnasiumError::ValueError(format!(
                        "editable policy refused observation for environment {short_name:?}"
                    )));
                }
                domain.map_pretrained(action)?;
            }
            Policy::Random => action::sample_action(domain, legal, &mut lane.rng, action),
        }
        lane.flappy_features = flappy_history;
        lane.flappy_features_initialized = true;
        if !matches!(policy, Policy::Controller) {
            controller::follow(short_name, obs, action, &mut lane.memory);
        }
        Ok(&self.action)
    }

    pub(super) fn check_pretrained(&self, policy: &Policy) -> GymnasiumResult<()> {
        if matches!(policy, Policy::Pretrained) {
            let Some(policy) = pretrained::for_env(self.short_name) else {
                return Err(GymnasiumError::ValueError(format!(
                    "no RL policy for environment {:?}",
                    self.short_name
                )));
            };
            let input_dim = policy.raw_input_dim();
            let feature_input_dim = policy.feature_input_dim();
            let output_dim = policy.layers.last().map(|layer| layer.output);
            let observation_dim = self.sim.observation(0).map(<[f32]>::len);
            let compatible = Some(input_dim) == observation_dim
                && policy
                    .layers
                    .first()
                    .is_some_and(|layer| layer.input == feature_input_dim)
                && match (&self.domain, policy.action_rule) {
                    (ActionDomain::Discrete { n, .. }, pretrained::ActionRule::Argmax) => {
                        output_dim == Some(*n)
                    }
                    (ActionDomain::Box { low, .. }, pretrained::ActionRule::TanhMean) => {
                        output_dim == Some(2 * low.len())
                    }
                    _ => false,
                };
            if !compatible {
                return Err(GymnasiumError::ValueError(format!(
                    "RL policy dimensions do not match environment {:?}",
                    self.short_name
                )));
            }
        }
        if matches!(policy, Policy::Editable) {
            let observation_dim = self.sim.observation(0).map(<[f32]>::len);
            if Some(self.editable.raw_input_dim()) != observation_dim {
                return Err(GymnasiumError::ValueError(format!(
                    "editable policy raw input dimension does not match environment {:?}",
                    self.short_name
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::float_cmp,
    reason = "mapped actions and packed values are exact by construction"
)]
mod tests {
    use super::*;
    use crate::ENVIRONMENTS;
    use gymnasium::TensorLike;

    #[test]
    fn the_controller_acts_exactly_where_it_claims_to() {
        for (short, _) in ENVIRONMENTS {
            let swarm = Swarm::try_new(short, 1, 7).unwrap();
            let mut action = Vec::new();
            let acted = controller::act(
                short,
                swarm.observation(0).unwrap(),
                &mut controller::Memory::default(),
                &mut controller::Scratch::default(),
                &mut action,
            );
            assert_eq!(acted, controller::covers(short), "{short}");
        }
        assert!(!controller::covers("constructor"));
    }

    #[test]
    fn policy_settings_are_isolated_atomic_and_retained_by_reset() {
        let mut first = Swarm::try_new("cartpole", 1, 7).unwrap();
        let second = Swarm::try_new("cartpole", 1, 7).unwrap();
        let initial_observation = first.observation(0).unwrap().to_vec();
        let heuristic_defaults = first.heuristic_values().to_vec();
        let heuristic_info: serde_json::Value =
            serde_json::from_str(&first.heuristic_info()).unwrap();
        let parameter = &heuristic_info["parameters"][0];
        let low = parameter["min"].as_f64().unwrap() as f32;
        let high = parameter["max"].as_f64().unwrap() as f32;
        let mut heuristic_edit = heuristic_defaults.clone();
        heuristic_edit[0] = if heuristic_edit[0] == low { high } else { low };
        first.set_heuristic_values(&heuristic_edit).unwrap();
        assert_eq!(first.heuristic_values(), heuristic_edit);
        assert_eq!(second.heuristic_values(), heuristic_defaults);
        let heuristic_edited = first.heuristic_values().to_vec();
        let mut invalid_heuristic = heuristic_edited.clone();
        invalid_heuristic[0] = f32::NAN;
        assert!(first.set_heuristic_values(&invalid_heuristic).is_err());
        assert_eq!(first.heuristic_values(), heuristic_edited);
        assert_eq!(first.total_steps(), 0);
        assert_eq!(first.observation(0).unwrap(), initial_observation);
        first.reset().unwrap();
        assert_eq!(first.heuristic_values(), heuristic_edited);
        first.reset_heuristic().unwrap();
        assert_eq!(first.heuristic_values(), heuristic_defaults);

        let editable_defaults = first.editable_weights().to_vec();
        let editable_info: serde_json::Value =
            serde_json::from_str(&first.editable_policy_info()).unwrap();
        let low = editable_info["min"].as_f64().unwrap() as f32;
        let high = editable_info["max"].as_f64().unwrap() as f32;
        let mut editable_edit = editable_defaults.clone();
        editable_edit[0] = if editable_edit[0] == low { high } else { low };
        first.set_editable_weights(&editable_edit).unwrap();
        assert_eq!(first.editable_weights(), editable_edit);
        assert_eq!(second.editable_weights(), editable_defaults);
        let editable_edited = first.editable_weights().to_vec();
        let mut invalid_editable = editable_edited.clone();
        invalid_editable[0] = f32::INFINITY;
        assert!(first.set_editable_weights(&invalid_editable).is_err());
        assert_eq!(first.editable_weights(), editable_edited);
        first.reset().unwrap();
        assert_eq!(first.editable_weights(), editable_edited);
        first.reset_editable_policy().unwrap();
        assert_eq!(first.editable_weights(), editable_defaults);
    }

    #[test]
    fn flappy_temporal_history_is_lane_local_policy_agnostic_and_resettable() {
        use gymnasium::envs::FlappyFeaturesV1;

        let mut swarm = Swarm::try_new("flappy", 2, 0x51_7eed).unwrap();
        let initial = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        let mut expected = [FlappyFeaturesV1::new(), FlappyFeaturesV1::new()];

        let old_history = swarm.lanes[0].flappy_features.clone();
        let old_initialized = swarm.lanes[0].flappy_features_initialized;
        swarm.editable_scratch.clear();
        assert!(swarm.step(&Policy::Editable).is_err());
        assert_eq!(swarm.lanes[0].flappy_features, old_history);
        assert_eq!(swarm.lanes[0].flappy_features_initialized, old_initialized);
        swarm.editable_scratch = vec![0.0; swarm.editable.scratch_len()];

        swarm.step(&Policy::Random).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else {
                expected[lane].reset(&initial[lane]).unwrap();
                assert!(swarm.lanes[lane].flappy_features_initialized);
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }

        let after_random = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        let reset_before_controller = [
            swarm.lanes[0].episode_steps == 0,
            swarm.lanes[1].episode_steps == 0,
        ];
        swarm.step(&Policy::Controller).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else if reset_before_controller[lane] {
                expected[lane].reset(&after_random[lane]).unwrap();
            } else {
                expected[lane].observe(&after_random[lane]).unwrap();
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }

        swarm.reset().unwrap();
        assert!(
            swarm
                .lanes
                .iter()
                .all(|lane| !lane.flappy_features_initialized)
        );
        let reset_frames = [
            swarm.observation(0).unwrap().to_vec(),
            swarm.observation(1).unwrap().to_vec(),
        ];
        swarm.step(&Policy::Random).unwrap();
        for lane in 0..2 {
            if swarm.lanes[lane].episode_steps == 0 {
                expected[lane].clear();
                assert!(!swarm.lanes[lane].flappy_features_initialized);
            } else {
                expected[lane].reset(&reset_frames[lane]).unwrap();
            }
            assert_eq!(swarm.lanes[lane].flappy_features, expected[lane]);
        }
    }

    #[test]
    fn flappy_controller_keeps_the_original_single_update_trajectory() {
        use gymnasium::Env;
        use gymnasium::envs::classic_control::flappy::{FlappyConfig, FlappyEnv};

        let seed = 0x51_7eed;
        let mut swarm = Swarm::try_new("flappy", 1, seed).unwrap();
        let mut env = FlappyEnv::new(FlappyConfig::default().with_seed(seed)).unwrap();
        let mut observation = env.reset().unwrap().observation.to_vec().unwrap();
        let config = controller::Config::new("flappy").unwrap();
        let mut memory = controller::Memory::default();
        let mut scratch = controller::Scratch::default();

        for step in 0..40 {
            assert_eq!(
                swarm.observation(0).unwrap(),
                observation,
                "state at {step}"
            );
            let mut expected_action = Vec::new();
            assert!(controller::act_configured(
                "flappy",
                &observation,
                &config,
                &mut memory,
                &mut scratch,
                &mut expected_action,
            ));
            swarm.step(&Policy::Controller).unwrap();
            let actual_action = &swarm.last_transition(0).unwrap().action;
            assert_eq!(actual_action, &expected_action, "action at {step}");
            let output = env
                .step(FlappyEnv::action(expected_action[0] as usize).unwrap())
                .unwrap();
            observation = output.observation.to_vec().unwrap();
            if output.terminated || output.truncated {
                observation = env.reset().unwrap().observation.to_vec().unwrap();
            }
            assert_eq!(
                swarm.observation(0).unwrap(),
                observation,
                "next state at {step}"
            );
        }
    }

    #[test]
    fn pretrained_policy_steps_its_shipped_environment_and_refuses_others() {
        if let Some((short, _)) = ENVIRONMENTS
            .iter()
            .find(|(short, _)| pretrained::for_env(short).is_some())
        {
            let mut supported = Swarm::try_new(short, 3, 7).unwrap();
            for _ in 0..10 {
                supported.step(&Policy::Pretrained).unwrap();
            }
            assert_eq!(supported.total_steps(), 30);
        }

        if let Some((short, _)) = ENVIRONMENTS
            .iter()
            .find(|(short, _)| pretrained::for_env(short).is_none())
        {
            let mut unsupported = Swarm::try_new(short, 2, 7).unwrap();
            let before = unsupported.observation(0).unwrap().to_vec();
            let error = unsupported.step(&Policy::Pretrained).unwrap_err();
            assert!(error.to_string().contains("no RL policy"));
            assert_eq!(unsupported.total_steps(), 0);
            assert_eq!(unsupported.observation(0).unwrap(), before.as_slice());
        }
    }

    /// Mean completed return over 16 default Flappy lanes in `steps` controller steps, with
    /// `interrupt` applied every 40 steps.
    fn flappy_mean_with(steps: usize, interrupt: impl Fn(&mut Swarm)) -> f32 {
        let mut swarm = Swarm::try_new("flappy", 16, 9).unwrap();
        for step in 1..=steps {
            if step % 40 == 0 {
                interrupt(&mut swarm);
            } else {
                swarm.step(&Policy::Controller).unwrap();
            }
        }
        let means: Vec<f32> = swarm.lane_mean_returns().flatten().collect();
        assert!(!means.is_empty(), "no Flappy episode finished");
        means.iter().sum::<f32>() / means.len() as f32
    }

    #[test]
    fn the_flappy_controller_takes_over_mid_episode() {
        // A step another policy chooses reaches the controller's memory: handing it the very
        // action the controller would have chosen leaves the trajectory unchanged. A manual
        // action covers every lane, so each seed runs alone.
        for seed in 9..25 {
            let mut plain = Swarm::try_new("flappy", 1, seed).unwrap();
            let mut handed = Swarm::try_new("flappy", 1, seed).unwrap();
            for step in 1..=1500 {
                plain.step(&Policy::Controller).unwrap();
                if step % 40 == 0 {
                    let lane = &handed.lanes[0];
                    let mut memory = lane.memory.clone();
                    let mut flap = Vec::new();
                    let scratch = &mut controller::Scratch::default();
                    assert!(controller::act(
                        "flappy",
                        handed.observation(0).unwrap(),
                        &mut memory,
                        scratch,
                        &mut flap
                    ));
                    handed.step(&Policy::Manual(flap)).unwrap();
                } else {
                    handed.step(&Policy::Controller).unwrap();
                }
                assert_eq!(plain.observation(0), handed.observation(0), "seed {seed}");
            }
        }
        // A real disturbance costs some episodes, but the fit survives it. Without that memory,
        // these score about 120 and 80.
        let mean = flappy_mean_with(2000, |swarm| {
            swarm.step(&Policy::Manual(vec![0.0])).unwrap();
        });
        assert!(mean > 200.0, "mean {mean} after manual steps");
        let mean = flappy_mean_with(2000, |swarm| {
            swarm.step(&Policy::Random).unwrap();
        });
        assert!(mean > 150.0, "mean {mean} after random steps");
    }

    #[test]
    fn pusher_editable_clone_matches_the_immutable_actor() {
        let mut shipped = Swarm::try_new("pusher", 1, 73).unwrap();
        let mut editable = Swarm::try_new("pusher", 1, 73).unwrap();
        // The editable SAC actor retains the two mean outputs; the shipped actor also
        // stores two log-standard-deviation outputs that inference does not use.
        assert_eq!(editable.editable_weights().len(), 10 * 32 + 32 + 32 * 2 + 2);
        for step in 0..64 {
            shipped.step(&Policy::Pretrained).unwrap();
            editable.step(&Policy::Editable).unwrap();
            assert_eq!(
                editable.last_transition(0).unwrap(),
                shipped.last_transition(0).unwrap(),
                "transition {step}"
            );
            assert_eq!(
                editable.observation(0),
                shipped.observation(0),
                "observation {step}"
            );
        }
    }

    #[test]
    fn lanes_draw_random_actions_from_their_own_streams() {
        // Lane 1 of a swarm seeded 4 is seeded 5, so it replays a lone lane seeded 5 only if no
        // other lane's draws reach its stream.
        let mut pair = Swarm::try_new("pointmass", 2, 4).unwrap();
        let mut alone = Swarm::try_new("pointmass", 1, 5).unwrap();
        for _ in 0..20 {
            pair.step(&Policy::Random).unwrap();
            alone.step(&Policy::Random).unwrap();
            assert_eq!(pair.observation(1), alone.observation(0));
        }
        assert_ne!(pair.observation(0), pair.observation(1));
    }

    /// Worst and average per-lane mean return once every lane has finished an episode, so each
    /// lane counts once and none hides behind a faster one.
    fn lane_returns(short: &str, policy: &Policy) -> (f32, f32) {
        let mut swarm = Swarm::try_new(short, 8, 11).unwrap();
        for _ in 0..10_000 {
            if swarm.lane_episodes().all(|done| done > 0) {
                break;
            }
            swarm.step(policy).unwrap();
        }
        let lanes: Vec<f32> = swarm
            .lane_mean_returns()
            .map(|mean| mean.expect("every lane finishes an episode"))
            .collect();
        let worst = lanes.iter().copied().fold(f32::INFINITY, f32::min);
        (worst, lanes.iter().sum::<f32>() / lanes.len() as f32)
    }

    #[test]
    fn the_flappy_controller_fits_randomized_physics() {
        // Under the lab's full randomization many worlds are hard or impossible, so the bar is a
        // margin over random play rather than the episode limit. Each world counts once: a
        // world that ends episodes fast would otherwise dominate the recent returns. Two
        // episode limits give every lane at least two episodes.
        let mean = |policy: &Policy| {
            let mut swarm = Swarm::try_new("flappy", 64, 5).unwrap();
            swarm.randomize(1.0, 0).unwrap();
            for _ in 0..1000 {
                swarm.step(policy).unwrap();
            }
            let lanes: Vec<f32> = swarm.lane_mean_returns().map(Option::unwrap).collect();
            lanes.iter().sum::<f32>() / lanes.len() as f32
        };
        let (controlled, random) = (mean(&Policy::Controller), mean(&Policy::Random));
        println!("flappy, randomized: controller {controlled:.1}, random {random:.1}");
        assert!(
            controlled > 5.0 * random,
            "{controlled} <= 5 x random {random}"
        );
    }

    #[test]
    fn controllers_beat_random_and_reach_their_goals() {
        // Minimum mean return of every lane. CartPole pays at most 1 per step over its
        // 1,000-step balance and Flappy 1 per step to its 500-step limit; a MountainCar lane that
        // never escapes pays only its action cost, so a positive return means it reached the flag.
        // Acrobot's swing-up and PointMass only need to beat random play.
        for (short, minimum) in [
            ("cartpole", 950.0),
            ("mountaincar", 0.0),
            ("acrobot", f32::NEG_INFINITY),
            ("pendulum", -400.0),
            ("flappy", 400.0),
            ("pointmass", f32::NEG_INFINITY),
        ] {
            let (worst, controlled) = lane_returns(short, &Policy::Controller);
            let (_, random) = lane_returns(short, &Policy::Random);
            println!(
                "{short}: controller {controlled:.1} (worst lane {worst:.1}), random {random:.1}"
            );
            assert!(worst > minimum, "{short}: worst lane {worst} <= {minimum}");
            assert!(
                controlled > random,
                "{short}: {controlled} <= random {random}"
            );
        }
    }
}
