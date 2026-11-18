//! CLI smoke coverage for the newly registered native environment families.

#[test]
#[cfg(feature = "envs")]
fn toy_text_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&["rs/toy_text/taxi", "rs/toy_text/blackjack"]);
    smoke_variants(&[
        ("rs/toy_text/grid_world", &[], "rs/toy_text/grid_world"),
        (
            "rs/toy_text/grid_world",
            &["map=frozen_lake"],
            "rs/toy_text/grid_world",
        ),
        (
            "rs/toy_text/grid_world",
            &["map=cliff_walking"],
            "rs/toy_text/grid_world",
        ),
    ]);
}

#[test]
#[cfg(feature = "envs")]
fn continuous_control_rows_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/classic_control/ball_beam",
        "rs/classic_control/furuta_pendulum",
        "rs/classic_control/quadrotor_2d",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "envs")]
fn masked_decision_and_swarm_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&[
        "rs/board_games/four_in_a_row",
        "rs/board_games/reversi",
        "rs/combinatorial/tsp",
        "rs/combinatorial/knapsack",
        "rs/board_games/block_tower",
        "rs/swarm/flocking",
        "rs/swarm/target_tracking",
    ]);
}

#[test]
#[cfg(feature = "envs")]
fn arcade_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&[
        "rs/arcade/volleyball",
        "rs/arcade/air_hockey",
        "rs/arcade/paddle_ball",
    ]);
}

#[test]
#[cfg(feature = "envs")]
fn device_task_rows_are_listed_discoverable_and_runnable() {
    smoke_variants(&[
        (
            "rs/physics/lander",
            &["dynamics=hidden"],
            "rs/physics/lander",
        ),
        ("rs/maze/maze", &[], "rs/maze/maze"),
        ("rs/maze/maze", &["task=keys"], "rs/maze/maze"),
        ("rs/maze/maze", &["task=recall"], "rs/maze/maze"),
    ]);
    smoke_new_envs(&[
        "rs/fields/fluid_herding",
        "rs/fields/wildfire",
        "rs/fields/pattern_sculpting",
        "rs/fields/cell_garden",
        "rs/fields/echo_locate",
        "rs/swarm/shepherd",
    ]);
}

#[test]
#[cfg(feature = "rapier")]
fn rapier_envs_are_listed_discoverable_and_runnable() {
    smoke_variants(&[
        ("rs/physics/lander", &[], "rs/physics/lander"),
        (
            "rs/physics/lander",
            &["action=discrete"],
            "rs/physics/lander",
        ),
    ]);
    smoke_new_envs(&["rs/physics/reacher", "rs/physics/pusher"]);
}

#[test]
#[cfg(feature = "envs")]
fn control_suite_cartpole_is_listed_discoverable_and_runnable() {
    smoke_variants(&[
        (
            "rs/classic_control/cart_pole",
            &[],
            "rs/classic_control/cart_pole",
        ),
        (
            "rs/classic_control/cart_pole",
            &["task=swingup"],
            "rs/classic_control/cart_pole",
        ),
    ]);
}

#[test]
#[cfg(feature = "rapier")]
fn locomotion_and_control_suite_rows_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/physics/half_cheetah",
        "rs/physics/hopper",
        "rs/physics/walker2d",
        "rs/control_suite/finger_spin",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "rapier")]
fn analytic_chain_and_more_control_suite_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&["rs/physics/swimmer"]);
    smoke_variants(&[(
        "rs/classic_control/acrobot",
        &[],
        "rs/classic_control/acrobot",
    )]);
}

#[test]
#[cfg(feature = "rapier3d")]
fn spatial_locomotion_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&["rs/physics/ant", "rs/physics/humanoid"]);
}

/// Rows without options, each its own implementation.
#[cfg(feature = "envs")]
fn smoke_new_envs(ids: &[&str]) {
    let variants: Vec<(&str, &[&str], &str)> = ids.iter().map(|id| (*id, &[][..], *id)).collect();
    smoke_variants(&variants);
}

/// Each `(row, options, implementation)`: the row is listed, and `params` and `rollout` with
/// those `--option` values select that implementation.
#[cfg(feature = "envs")]
fn smoke_variants(variants: &[(&str, &[&str], &str)]) {
    let listed = crate::gymnasium(&["list"]);
    assert!(
        listed.status.success(),
        "stderr: {}",
        crate::stderr(&listed)
    );
    let listed = crate::stdout(&listed);

    for &(id, options, implementation) in variants {
        assert_eq!(
            listed
                .lines()
                .any(|line| line.split_whitespace().next() == Some(id)),
            id != "rs/physics/lander" || cfg!(feature = "rapier"),
            "{id} missing from list: {listed}"
        );
        let option_args: Vec<&str> = options
            .iter()
            .flat_map(|option| ["--option", *option])
            .collect();

        let mut params_args = vec!["params", id, "--all"];
        params_args.extend(&option_args);
        let params = crate::gymnasium(&params_args);
        assert!(
            params.status.success(),
            "{id} {options:?} params stderr: {}",
            crate::stderr(&params)
        );

        let mut rollout_args = vec!["rollout", id, "--steps", "1", "--seed", "17"];
        rollout_args.extend(&option_args);
        let rollout = crate::gymnasium(&rollout_args);
        assert!(
            rollout.status.success(),
            "{id} {options:?} rollout stderr: {}",
            crate::stderr(&rollout)
        );
        let rollout = crate::stdout(&rollout);
        assert!(
            rollout.contains(&format!("env_id: {implementation}")),
            "{id} {options:?}: {rollout}"
        );
        assert!(rollout.contains("step=1"), "{id}: {rollout}");
    }
}
