//! Policy controls must cover the entire native bridge, including non-featured rows.

use gymnasium_web_demo::{ENVIRONMENTS, Policy, Swarm};
use serde_json::Value;

#[test]
fn every_native_environment_has_a_real_heuristic() {
    let missing: Vec<_> = ENVIRONMENTS
        .iter()
        .filter_map(|(id, _)| (!gymnasium_web_demo::has_heuristic(id)).then_some(*id))
        .collect();
    assert!(missing.is_empty(), "missing native heuristics: {missing:?}");
}

fn discrete_action_is_valid(action: &[f32], count: usize) -> bool {
    action.len() == 1
        && action[0].is_finite()
        && action[0].fract() == 0.0
        && (0.0..count as f32).contains(&action[0])
}

fn assert_policy_action(env: &str, swarm: &Swarm) {
    let transition = swarm
        .last_transition(0)
        .expect("a stepped lane should have a transition");
    let bounds = swarm.action_bounds();
    if bounds.is_empty() {
        assert!(
            discrete_action_is_valid(&transition.action, swarm.discrete_actions()),
            "{env}: invalid discrete action {:?}",
            transition.action
        );
    } else {
        assert_eq!(transition.action.len(), bounds.len() / 2, "{env}");
        for (index, value) in transition.action.iter().enumerate() {
            let low = bounds[index * 2];
            let high = bounds[index * 2 + 1];
            assert!(
                value.is_finite() && (low..=high).contains(value),
                "{env}: {value} outside [{low}, {high}]"
            );
        }
    }
}

#[test]
fn every_native_heuristic_steps_with_an_admitted_action() {
    for (env, _) in ENVIRONMENTS {
        let mut swarm =
            Swarm::new(env, 1, 0x51_7eed).expect("supported native environment should construct");
        for step in 0..64 {
            swarm
                .step(&Policy::Controller)
                .unwrap_or_else(|error| panic!("{env} heuristic failed on step {step}: {error}"));
            assert_policy_action(env, &swarm);
            assert!(
                swarm
                    .observation(0)
                    .expect("constructed lane should have an observation")
                    .iter()
                    .all(|value| value.is_finite()),
                "{env}"
            );
        }
    }
}

#[test]
fn rejected_policy_replacements_preserve_state_and_random_streams() {
    for (env, _) in ENVIRONMENTS {
        let mut tested = Swarm::new(env, 1, 0xa11_0bad)
            .expect("supported native environment should construct the tested swarm");
        let mut control = Swarm::new(env, 1, 0xa11_0bad)
            .expect("supported native environment should construct the control swarm");
        tested
            .step(&Policy::Random)
            .expect("tested random step should succeed");
        control
            .step(&Policy::Random)
            .expect("control random step should succeed");

        let heuristic_defaults = tested.heuristic_values().to_vec();
        let heuristic_info: Value = serde_json::from_str(&tested.heuristic_info())
            .expect("heuristic info should be valid JSON");
        let descriptors = heuristic_info["parameters"]
            .as_array()
            .expect("heuristic info should contain parameter descriptors");
        let heuristic_max = descriptors[0]["max"]
            .as_f64()
            .expect("heuristic maximum should be numeric") as f32;
        let mut bad_heuristic = heuristic_defaults.clone();
        bad_heuristic[0] = f32::NAN;
        assert!(
            tested.set_heuristic_values(&bad_heuristic).is_err(),
            "{env}: NaN heuristic accepted"
        );
        bad_heuristic[0] = f32::INFINITY;
        assert!(
            tested.set_heuristic_values(&bad_heuristic).is_err(),
            "{env}: infinity heuristic accepted"
        );
        bad_heuristic[0] = heuristic_max + 1.0;
        assert!(
            tested.set_heuristic_values(&bad_heuristic).is_err(),
            "{env}: out-of-range heuristic accepted"
        );
        assert!(
            tested
                .set_heuristic_values(&heuristic_defaults[..heuristic_defaults.len() - 1])
                .is_err(),
            "{env}: short heuristic accepted"
        );
        assert_eq!(
            tested.heuristic_values(),
            heuristic_defaults,
            "{env}: rejected heuristic partially applied"
        );

        let editable_defaults = tested.editable_weights().to_vec();
        for (name, invalid) in [
            ("NaN", f32::NAN),
            ("infinity", f32::INFINITY),
            ("over-bound", 101.0),
        ] {
            let mut candidate = editable_defaults.clone();
            candidate[0] = invalid;
            assert!(
                tested.set_editable_weights(&candidate).is_err(),
                "{env}: {name} weight accepted"
            );
        }
        assert!(
            tested
                .set_editable_weights(&editable_defaults[..editable_defaults.len() - 1])
                .is_err(),
            "{env}: short editable model accepted"
        );
        assert_eq!(
            tested.editable_weights(),
            editable_defaults,
            "{env}: rejected model partially applied"
        );
        assert_eq!(
            tested.observation(0),
            control.observation(0),
            "{env}: rejected edit changed observation"
        );
        assert_eq!(
            tested.last_transition(0),
            control.last_transition(0),
            "{env}: rejected edit changed transition"
        );

        tested
            .step(&Policy::Random)
            .expect("tested follow-up random step should succeed");
        control
            .step(&Policy::Random)
            .expect("control follow-up random step should succeed");
        assert_eq!(
            tested.last_transition(0),
            control.last_transition(0),
            "{env}: rejected edit changed next random transition"
        );
        assert_eq!(
            tested.observation(0),
            control.observation(0),
            "{env}: rejected edit changed next state"
        );
    }
}

#[test]
fn policy_settings_are_per_swarm_resettable_and_survive_environment_reset() {
    for (env, _) in ENVIRONMENTS {
        let mut first = Swarm::new(env, 1, 23)
            .expect("supported native environment should construct the first swarm");
        let second = Swarm::new(env, 1, 23)
            .expect("supported native environment should construct the second swarm");
        let heuristic_defaults = first.heuristic_values().to_vec();
        let info: Value = serde_json::from_str(&first.heuristic_info())
            .expect("heuristic info should be valid JSON");
        let first_param = &info["parameters"][0];
        let default = first_param["default"]
            .as_f64()
            .expect("parameter default should be numeric") as f32;
        let min = first_param["min"]
            .as_f64()
            .expect("parameter minimum should be numeric") as f32;
        let max = first_param["max"]
            .as_f64()
            .expect("parameter maximum should be numeric") as f32;
        let step = first_param["step"]
            .as_f64()
            .expect("parameter step should be numeric") as f32;
        let changed_value = if default + step <= max {
            default + step
        } else {
            default - step
        };
        assert!(
            changed_value >= min && changed_value <= max,
            "{env}: no adjacent parameter value"
        );
        let mut edited_heuristic = heuristic_defaults.clone();
        edited_heuristic[0] = changed_value;
        first
            .set_heuristic_values(&edited_heuristic)
            .expect("valid heuristic values should be accepted");
        assert_eq!(
            second.heuristic_values(),
            heuristic_defaults,
            "{env}: heuristic leaked between swarms"
        );

        let editable_defaults = first.editable_weights().to_vec();
        let mut edited_weights = editable_defaults.clone();
        edited_weights[0] += 0.01;
        first
            .set_editable_weights(&edited_weights)
            .expect("valid editable weights should be accepted");
        assert_eq!(
            second.editable_weights(),
            editable_defaults,
            "{env}: neural edit leaked between swarms"
        );

        first.reset().expect("environment reset should succeed");
        assert_eq!(
            first.heuristic_values(),
            edited_heuristic,
            "{env}: environment reset discarded heuristic settings"
        );
        assert_eq!(
            first.editable_weights(),
            edited_weights,
            "{env}: environment reset discarded network weights"
        );
        first
            .reset_heuristic()
            .expect("heuristic reset should succeed");
        first
            .reset_editable_policy()
            .expect("editable policy reset should succeed");
        assert_eq!(
            first.heuristic_values(),
            heuristic_defaults,
            "{env}: heuristic restore missed defaults"
        );
        assert_eq!(
            first.editable_weights(),
            editable_defaults,
            "{env}: network restore missed defaults"
        );
        assert_eq!(
            second.heuristic_values(),
            heuristic_defaults,
            "{env}: reset changed second swarm heuristic"
        );
        assert_eq!(
            second.editable_weights(),
            editable_defaults,
            "{env}: reset changed second swarm network"
        );
    }
}

#[test]
fn editable_defaults_match_all_shipped_actor_actions_through_swarm_api() {
    for env in ["cartpole", "acrobot", "pendulum", "pointmass"] {
        let mut trained = Swarm::new(env, 1, 91)
            .expect("supported actor environment should construct trained swarm");
        let mut editable = Swarm::new(env, 1, 91)
            .expect("supported actor environment should construct editable swarm");
        trained
            .step(&Policy::Pretrained)
            .expect("shipped actor step should succeed");
        editable
            .step(&Policy::Editable)
            .expect("editable actor step should succeed");
        assert_eq!(
            trained
                .last_transition(0)
                .expect("trained actor step should record a transition")
                .action,
            editable
                .last_transition(0)
                .expect("editable actor step should record a transition")
                .action,
            "{env}: default editable action differs from shipped actor"
        );
    }
}

#[test]
fn flappy_editable_descriptor_names_raw_and_model_inputs() {
    let swarm = Swarm::new("flappy", 1, 91).expect("Flappy swarm should construct");
    let descriptor: Value = serde_json::from_str(&swarm.editable_policy_info())
        .expect("Flappy editable descriptor should be valid JSON");
    assert_eq!(descriptor["raw_input_dim"], 256);
    match descriptor["preprocessing"]
        .as_str()
        .expect("Flappy descriptor should name its preprocessing")
    {
        "identity" => assert_eq!(descriptor["feature_input_dim"], 256),
        "gymnasium.flappy_pixels_v1" => assert_eq!(descriptor["feature_input_dim"], 6),
        other => panic!("unknown Flappy editable preprocessing: {other}"),
    }
}

#[test]
fn frozenlake_seeded_goal_rate_is_measured_against_matched_random() {
    use serde_json::json;

    const SEEDS: u64 = 128;
    const HORIZON: usize = 100;
    let mut successes = [0_u64; 2];
    for seed in 0..SEEDS {
        for (index, policy) in [Policy::Controller, Policy::Random].into_iter().enumerate() {
            let mut swarm = Swarm::new("frozenlake", 1, seed)
                .expect("FrozenLake swarm should construct for each seed");
            for _ in 0..HORIZON {
                swarm
                    .step(&policy)
                    .expect("FrozenLake policy step should succeed");
                let transition = swarm
                    .last_transition(0)
                    .expect("FrozenLake step should record a transition");
                if transition.terminated || transition.truncated {
                    successes[index] += u64::from(transition.reward > 0.0);
                    break;
                }
            }
        }
    }
    println!(
        "FROZENLAKE_MATCHED_SEEDS_JSON={}",
        json!({
            "seeds": SEEDS,
            "horizon": HORIZON,
            "heuristic_goals": successes[0],
            "random_goals": successes[1],
        })
    );
    assert!(
        successes[0] * 2 >= SEEDS,
        "FrozenLake heuristic goal rate below 50%: {successes:?} / {SEEDS}"
    );
    assert!(
        successes[0] > successes[1],
        "FrozenLake heuristic did not beat matched random: {successes:?} / {SEEDS}"
    );
}

#[test]
fn seeded_heuristic_rollouts_report_task_progress() {
    // Fixed one-lane seeds make this a repeatable host-simulation quality probe. Metrics are
    // task-facing: route rewards/terminations, peak progress, or distance to the observed goal.
    let cases = [
        ("frozenlake", 0x1001_u64),
        ("cliffwalking", 0x1002),
        ("taxi", 0x1003),
        ("blackjack", 0x1004),
        ("gridworld", 0x1005),
        ("mountaincarcontinuous", 0x1006),
        ("cartpoleswingup", 0x1007),
        ("lander", 0x1008),
        ("landercontinuous", 0x1009),
        ("reacher", 0x1010),
        ("pusher", 0x1011),
    ];
    let mut report = Vec::new();
    for (env, seed) in cases {
        for (policy_name, policy) in [
            ("heuristic", Policy::Controller),
            ("random", Policy::Random),
        ] {
            let metrics = collect_rollout_metrics(env, seed, policy_name, &policy);
            if policy_name == "heuristic" {
                assert_task_outcome(env, &metrics);
            }
            report.push(metrics);
        }
    }
    println!("POLICY_ROLLOUTS_JSON={}", Value::Array(report));
}

fn collect_rollout_metrics(env: &str, seed: u64, policy_name: &str, policy: &Policy) -> Value {
    use serde_json::json;

    let mut swarm = Swarm::new(env, 1, seed).expect("rollout environment should construct");
    let initial = swarm
        .observation(0)
        .expect("constructed rollout lane should have an observation")
        .to_vec();
    let mut max_reward = f32::NEG_INFINITY;
    let mut min_reward = f32::INFINITY;
    let mut terminal_steps = Vec::new();
    let mut completed_returns = Vec::new();
    let mut peak_position = f32::NEG_INFINITY;
    let mut peak_upright_cos = f32::NEG_INFINITY;
    let mut min_height = f32::INFINITY;
    let mut positive_rewards = 0_u32;
    let mut reacher_start_distance = None;
    let mut reacher_best_distance = f32::INFINITY;
    let mut pusher_start_distance = None;
    let mut pusher_best_distance = f32::INFINITY;
    let horizon = if matches!(
        env,
        "taxi" | "blackjack" | "cliffwalking" | "frozenlake" | "gridworld"
    ) {
        512
    } else {
        1000
    };
    for step in 0..horizon {
        swarm
            .step(policy)
            .unwrap_or_else(|error| panic!("{env}/{policy_name} step {step}: {error}"));
        let transition = swarm
            .last_transition(0)
            .expect("rollout step should record a transition");
        max_reward = max_reward.max(transition.reward);
        min_reward = min_reward.min(transition.reward);
        positive_rewards += u32::from(transition.reward > 0.0);
        if transition.terminated || transition.truncated {
            terminal_steps.push(step + 1);
        }
        let next_returns: Vec<_> = swarm.recent_returns().collect();
        if next_returns.len() > completed_returns.len() {
            completed_returns.extend_from_slice(&next_returns[completed_returns.len()..]);
        }
        update_rollout_metrics(
            env,
            swarm
                .observation(0)
                .expect("rollout lane should retain its observation"),
            &initial,
            &mut peak_position,
            &mut peak_upright_cos,
            &mut min_height,
            &mut reacher_start_distance,
            &mut reacher_best_distance,
            &mut pusher_start_distance,
            &mut pusher_best_distance,
        );
    }
    json!({
        "env": env,
        "policy": policy_name,
        "seed": seed,
        "horizon": horizon,
        "initial_position": initial.first(),
        "peak_reward": max_reward,
        "minimum_reward": min_reward,
        "completed_returns": completed_returns,
        "terminal_steps": terminal_steps,
        "positive_reward_steps": positive_rewards,
        "peak_position": (peak_position.is_finite()).then_some(peak_position),
        "peak_upright_cos": (peak_upright_cos.is_finite()).then_some(peak_upright_cos),
        "minimum_height": (min_height.is_finite()).then_some(min_height),
        "reacher_start_distance": reacher_start_distance,
        "reacher_best_distance": (reacher_best_distance.is_finite()).then_some(reacher_best_distance),
        "pusher_start_distance": pusher_start_distance,
        "pusher_best_distance": (pusher_best_distance.is_finite()).then_some(pusher_best_distance),
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "the test helper mirrors the browser's rollout metric inputs"
)]
fn update_rollout_metrics(
    env: &str,
    obs: &[f32],
    initial: &[f32],
    peak_position: &mut f32,
    peak_upright_cos: &mut f32,
    min_height: &mut f32,
    reacher_start_distance: &mut Option<f32>,
    reacher_best_distance: &mut f32,
    pusher_start_distance: &mut Option<f32>,
    pusher_best_distance: &mut f32,
) {
    match env {
        "mountaincarcontinuous" => *peak_position = peak_position.max(obs[0]),
        "cartpoleswingup" => *peak_upright_cos = peak_upright_cos.max(obs[2]),
        "lander" | "landercontinuous" => *min_height = min_height.min(obs[1]),
        "reacher" => {
            let distance = (obs[6] - obs[12]).hypot(obs[7] - obs[13]);
            reacher_start_distance
                .get_or_insert_with(|| (initial[6] - initial[12]).hypot(initial[7] - initial[13]));
            *reacher_best_distance = reacher_best_distance.min(distance);
        }
        "pusher" => {
            let distance = (obs[4] - obs[8]).hypot(obs[5] - obs[9]);
            pusher_start_distance
                .get_or_insert_with(|| (initial[4] - initial[8]).hypot(initial[5] - initial[9]));
            *pusher_best_distance = pusher_best_distance.min(distance);
        }
        _ => {}
    }
}

fn assert_task_outcome(env: &str, metrics: &Value) {
    let number = |key: &str| {
        metrics[key]
            .as_f64()
            .unwrap_or_else(|| panic!("rollout metric {key:?} should be numeric")) as f32
    };
    match env {
        "cliffwalking" => assert!(
            number("minimum_reward") > -100.0,
            "default CliffWalking route stepped into the cliff: {}",
            number("minimum_reward")
        ),
        "taxi" => assert!(
            number("peak_reward") >= 20.0,
            "Taxi heuristic did not complete a legal delivery: peak reward {}",
            number("peak_reward")
        ),
        "mountaincarcontinuous" => assert!(
            number("peak_position") > number("initial_position") + 0.1,
            "continuous MountainCar made no uphill progress: {} -> {}",
            number("initial_position"),
            number("peak_position")
        ),
        "cartpoleswingup" => assert!(
            number("peak_upright_cos") > 0.6,
            "swing-up heuristic never approached upright: cos={}",
            number("peak_upright_cos")
        ),
        "reacher" => assert!(
            number("reacher_best_distance") < number("reacher_start_distance"),
            "Reacher never reduced target distance: {} -> {}",
            number("reacher_start_distance"),
            number("reacher_best_distance")
        ),
        "pusher" => assert!(
            number("pusher_best_distance") < number("pusher_start_distance"),
            "Pusher never moved puck closer to target: {} -> {}",
            number("pusher_start_distance"),
            number("pusher_best_distance")
        ),
        _ => {}
    }
}
