//! CLI smoke coverage for the newly registered native environment families.

#[cfg(feature = "envs")]
use crate::{gymnasium, stderr, stdout};

#[test]
#[cfg(feature = "envs")]
fn toy_text_and_swing_up_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/toy_text/frozen_lake",
        "rs/toy_text/cliff_walking",
        "rs/toy_text/taxi",
        "rs/toy_text/blackjack",
        "rs/toy_text/grid_world",
        "rs/classic_control/cart_pole_swing_up",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "envs")]
fn continuous_control_rows_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/classic_control/double_cart_pole",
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
    smoke_new_envs(&[
        "rs/maze/beacon",
        "rs/maze/keys",
        "rs/maze/recall",
        "rs/fields/fluid_herding",
        "rs/fields/wildfire",
        "rs/fields/pattern_sculpting",
        "rs/fields/cell_garden",
        "rs/fields/echo_locate",
        "rs/swarm/shepherd",
        "rs/meta/hidden_lander",
    ]);
}

#[test]
#[cfg(feature = "rapier")]
fn rapier_envs_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/physics/lander",
        "rs/physics/lander_continuous",
        "rs/physics/reacher",
        "rs/physics/pusher",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "envs")]
fn control_suite_cartpole_is_listed_discoverable_and_runnable() {
    smoke_new_envs(&[
        "rs/control_suite/cartpole_swingup",
        "rs/control_suite/cartpole_swingup_sparse",
        "rs/control_suite/cartpole_balance",
        "rs/control_suite/cartpole_balance_sparse",
    ]);
}

#[test]
#[cfg(feature = "rapier")]
fn locomotion_and_control_suite_rows_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/physics/half_cheetah",
        "rs/physics/hopper",
        "rs/physics/walker2d",
        "rs/control_suite/cheetah_run",
        "rs/control_suite/walker_walk",
        "rs/control_suite/walker_run",
        "rs/control_suite/finger_spin",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "rapier")]
fn analytic_chain_and_more_control_suite_rows_are_listed_discoverable_and_runnable() {
    let ids = [
        "rs/physics/inverted_pendulum",
        "rs/physics/inverted_double_pendulum",
        "rs/physics/swimmer",
        "rs/control_suite/walker_stand",
        "rs/control_suite/pendulum_swingup",
        "rs/control_suite/acrobot_swingup",
        "rs/control_suite/acrobot_swingup_sparse",
        "rs/control_suite/reacher_easy",
        "rs/control_suite/reacher_hard",
        "rs/control_suite/point_mass_easy",
    ];
    smoke_new_envs(&ids);
}

#[test]
#[cfg(feature = "rapier")]
fn control_suite_swimmer_multi_pole_and_hopper_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&[
        "rs/control_suite/swimmer_swimmer6",
        "rs/control_suite/swimmer_swimmer15",
        "rs/control_suite/cartpole_two_poles",
        "rs/control_suite/cartpole_three_poles",
        "rs/control_suite/hopper_stand",
        "rs/control_suite/hopper_hop",
    ]);
}

#[test]
#[cfg(feature = "rapier3d")]
fn spatial_locomotion_rows_are_listed_discoverable_and_runnable() {
    smoke_new_envs(&[
        "rs/physics/ant",
        "rs/physics/humanoid",
        "rs/physics/humanoid_standup",
    ]);
}

#[cfg(any(feature = "envs", feature = "rapier"))]
fn smoke_new_envs(ids: &[&str]) {
    let listed = gymnasium(&["list"]);
    assert!(listed.status.success(), "stderr: {}", stderr(&listed));
    let listed = stdout(&listed);

    for id in ids {
        assert!(
            listed.lines().any(|line| line == *id),
            "{id} missing from list: {listed}"
        );

        let params = gymnasium(&["params", id, "--all"]);
        assert!(
            params.status.success(),
            "{id} params stderr: {}",
            stderr(&params)
        );

        let rollout = gymnasium(&["rollout", id, "--steps", "1", "--seed", "17"]);
        assert!(
            rollout.status.success(),
            "{id} rollout stderr: {}",
            stderr(&rollout)
        );
        let rollout = stdout(&rollout);
        assert!(
            rollout.contains(&format!("env_id: {id}")),
            "{id}: {rollout}"
        );
        assert!(rollout.contains("step=1"), "{id}: {rollout}");
    }
}
