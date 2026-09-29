//! Scripted-policy solve smokes: each reachable native terminal condition is
//! DRIVEN to from a real reset, pinning boundary semantics.
//!
//! Unlike the golden traces (which inject crafted near-boundary initial states),
//! these tests start from a seeded DEFAULT reset and drive a deterministic
//! scripted policy until the env's own termination predicate fires, asserting
//! on every step that the predicate did not hold before the motion, that
//! `terminated` mirrors the post-step predicate exactly, and that flag/reward
//! semantics at the boundary match the source equations.

use gymnasium_core::Env;
use gymnasium_envs::{
    ACROBOT_MAX_EPISODE_STEPS, AcrobotConfig, AcrobotEnv, CART_POLE_MAX_EPISODE_STEPS,
    CartPoleConfig, CartPoleEnv, CartPoleState, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS,
    MOUNTAIN_CAR_MAX_EPISODE_STEPS, MountainCarConfig, MountainCarContinuousConfig,
    MountainCarContinuousEnv, MountainCarEnv, MountainCarState,
};

#[test]
fn mountain_car_continuous_energy_pumping_drives_default_reset_to_goal_boundary() {
    // Seed 0 with the DEFAULT reset bounds (position drawn from [-0.6, -0.4),
    // velocity 0; no initial_state injection). The energy-pumping bang-bang
    // `force = +1 if velocity >= 0 else -1` reaches the goal in 105 steps when
    // probed — far below the 999-step spec TimeLimit (the raw env itself never
    // truncates).
    let mut env =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(0)).unwrap();
    let reset = env.reset().unwrap();
    let start = env.state().unwrap();
    assert_eq!(start.velocity, 0.0, "default reset starts at rest");
    assert!(
        (-0.6..-0.4).contains(&start.position),
        "default reset draws the position from [-0.6, -0.4), got {}",
        start.position
    );
    // Python-parity stepping semantics: the observation IS the f64 state cast
    // to f32, from the very first reset.
    assert_eq!(
        reset.observation.as_slice_memory_order().unwrap(),
        &[start.position as f32, start.velocity as f32],
    );

    let mut termination_step = None;
    for step_index in 1..=MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS {
        let before = env.state().unwrap();
        // Termination is reported on exactly the first step whose POST-step
        // state satisfies `position >= 0.45 && velocity >= goal_velocity (0.0)`,
        // so the goal predicate must never hold before a step's motion.
        assert!(
            !(before.position >= 0.45 && before.velocity >= 0.0),
            "goal predicate already held before step {step_index}'s motion"
        );

        let force: f32 = if before.velocity >= 0.0 { 1.0 } else { -1.0 };
        let step = env
            .step(MountainCarContinuousEnv::action(force).unwrap())
            .unwrap();
        let after = env.state().unwrap();

        // The observation equals the post-step state cast to f32.
        assert_eq!(
            step.observation.as_slice_memory_order().unwrap(),
            &[after.position as f32, after.velocity as f32],
        );
        assert!(!step.truncated, "the raw env never truncates");
        assert_eq!(
            step.terminated,
            after.position >= 0.45 && after.velocity >= 0.0,
            "terminated must mirror the post-step goal predicate at step {step_index}"
        );

        // Mirror the source reward arithmetic exactly: f64
        // `(100 if terminated else 0) - a^2 * 0.1` on the RAW f32 action,
        // narrowed to the f32 reward dtype.
        let mut expected_reward = if step.terminated { 100.0_f64 } else { 0.0 };
        expected_reward -= f64::from(force) * f64::from(force) * 0.1;
        assert_eq!(step.reward, expected_reward as f32);

        if step.terminated {
            assert_eq!(
                step.reward, 99.9_f32,
                "terminal reward = 100 - 0.1 * (+-1)^2"
            );
            assert!(after.position >= 0.45 && after.velocity >= 0.0);
            termination_step = Some(step_index);
            break;
        }
        // Pre-terminal steps pay only the action penalty, inside [-0.1, 0)
        // (compared in f32: the reward dtype).
        assert!(
            step.reward >= -0.1_f32 && step.reward < 0.0_f32,
            "pre-terminal reward {} outside [-0.1, 0)",
            step.reward
        );
    }

    let termination_step = termination_step.expect("the energy-pumping policy must reach the goal");
    assert!(
        termination_step < MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS,
        "must terminate in fewer than the 999-step spec TimeLimit, took {termination_step}"
    );
}

#[test]
fn mountain_car_energy_pumping_drives_default_reset_to_goal_within_spec_cap() {
    // Seed 0 with the DEFAULT reset bounds; the discrete energy-pumping
    // bang-bang `action = 2 (push right) if velocity >= 0 else 0 (push left)`
    // reaches the goal in 122 steps when probed — inside the 200-step spec cap.
    let mut env = MountainCarEnv::new(MountainCarConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();
    let start = env.state().unwrap();
    assert_eq!(start.velocity, 0.0, "default reset starts at rest");
    assert!(
        (-0.6..-0.4).contains(&start.position),
        "default reset draws the position from [-0.6, -0.4), got {}",
        start.position
    );

    let mut termination_step = None;
    for step_index in 1..=MOUNTAIN_CAR_MAX_EPISODE_STEPS {
        let before = env.state().unwrap();
        assert!(
            before.position < 0.5,
            "goal position reached before step {step_index} without terminating"
        );

        let action = if before.velocity >= 0.0 { 2 } else { 0 };
        let step = env.step(MountainCarEnv::action(action).unwrap()).unwrap();
        let after = env.state().unwrap();

        // Reward is a flat -1.0 on EVERY step, including the terminal one.
        assert_eq!(step.reward, -1.0);
        assert!(!step.truncated, "the raw env never truncates");
        assert_eq!(
            step.terminated,
            after.position >= 0.5 && after.velocity >= 0.0,
            "terminated must mirror the post-step goal predicate at step {step_index}"
        );

        if step.terminated {
            assert!(after.position >= 0.5 && after.velocity >= 0.0);
            termination_step = Some(step_index);
            break;
        }
    }

    let termination_step = termination_step.expect("the energy-pumping policy must reach the goal");
    assert!(
        termination_step <= MOUNTAIN_CAR_MAX_EPISODE_STEPS,
        "must terminate within the 200-step spec cap, took {termination_step}"
    );
}

#[test]
fn cart_pole_constant_push_drives_default_reset_to_failure_boundary() {
    // Thresholds from src/classic_control/cart_pole.rs: |x| <= 2.4 and
    // |theta| <= 12 degrees; termination is the STRICT exceedance of either.
    const X_THRESHOLD: f64 = 2.4;
    const THETA_THRESHOLD_RADIANS: f64 = 12.0 * 2.0 * std::f64::consts::PI / 360.0;

    // Seed 0 with the DEFAULT reset bounds (all four fields in [-0.05, 0.05)).
    // A constant push left (action 0) topples the pole past the +theta bound in
    // 10 steps when probed, long before |x| approaches its own bound.
    let mut env = CartPoleEnv::new(CartPoleConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();

    let mut termination_step = None;
    for step_index in 1..=CART_POLE_MAX_EPISODE_STEPS {
        let before = env.state().unwrap();
        assert!(
            before.x.abs() <= X_THRESHOLD && before.theta.abs() <= THETA_THRESHOLD_RADIANS,
            "both bounds must hold before step {step_index}'s motion"
        );

        let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
        let after = env.state().unwrap();

        // The default reward regime pays 1.0 on every step, including the
        // FIRST terminal step.
        assert_eq!(step.reward, 1.0);
        assert!(!step.truncated, "the raw env never truncates");

        let x_violated = after.x < -X_THRESHOLD || after.x > X_THRESHOLD;
        let theta_violated =
            after.theta < -THETA_THRESHOLD_RADIANS || after.theta > THETA_THRESHOLD_RADIANS;
        assert_eq!(
            step.terminated,
            x_violated || theta_violated,
            "terminated must mirror the post-step bound exceedance at step {step_index}"
        );

        if step.terminated {
            assert!(
                x_violated ^ theta_violated,
                "exactly one bound must be newly violated at the failure boundary \
                 (x_violated = {x_violated}, theta_violated = {theta_violated})"
            );
            termination_step = Some(step_index);
            break;
        }
    }

    let termination_step = termination_step.expect("a constant push must topple the pole");
    assert!(
        termination_step <= CART_POLE_MAX_EPISODE_STEPS,
        "must terminate within a few hundred steps, took {termination_step}"
    );
}

#[test]
fn mountain_car_left_wall_stops_the_car_instead_of_letting_it_push_through() {
    // MountainCar clamps position into `[MIN_POSITION, MAX_POSITION]` and then
    // zeroes the velocity if the car is sitting on the left wall still moving
    // into it, matching upstream Gymnasium. Nothing exercised that branch:
    // mutation testing (2026-08-19) inverted the `velocity < 0.0` guard and the
    // whole workspace suite stayed green, so the car could have kept
    // accumulating inward momentum against the wall undetected.
    //
    // `MIN_POSITION` is private, so the boundary is restated here the same way
    // the CartPole companions restate their thresholds.
    const MIN_POSITION: f64 = -1.2;

    let mut env = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_seed(0)
            .with_initial_state(MountainCarState::new(MIN_POSITION, -0.05)),
    )
    .unwrap();
    env.reset().unwrap();

    // Action 0 pushes left, so the car is driven further into the wall it is
    // already resting against.
    env.step(MountainCarEnv::action(0).unwrap()).unwrap();
    let after = env.state().unwrap();

    assert_eq!(
        after.position, MIN_POSITION,
        "position must stay clamped at the left wall"
    );
    assert_eq!(
        after.velocity, 0.0,
        "resting on the left wall while pushed into it must zero the velocity, \
         not preserve inward momentum"
    );
}

#[test]
fn cart_pole_terminates_when_the_cart_leaves_the_track_on_the_negative_side() {
    // Termination is `|x|` exceedance OR `|theta|` exceedance, but every drive
    // above topples the pole first, so only the POSITIVE `x` bound is ever
    // reached. Mutation testing (2026-08-19) showed `next.x < -X_THRESHOLD`
    // could be disabled with the whole workspace suite still green, while the
    // positive mirror was caught — so this pins the untested half.
    //
    // The pole is left upright and the cart injected just inside the negative
    // bound with leftward velocity, so a single step crosses it on position
    // alone and `theta` stays far from its own threshold.
    const X_THRESHOLD: f64 = 2.4;

    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_seed(0)
            .with_initial_state(CartPoleState::new(-2.39, -1.0, 0.0, 0.0)),
    )
    .unwrap();
    env.reset().unwrap();

    let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
    let after = env.state().unwrap();

    assert!(
        after.x < -X_THRESHOLD,
        "the cart must cross the negative track bound, got x = {}",
        after.x
    );
    assert!(
        after.theta.abs() < 12.0 * 2.0 * std::f64::consts::PI / 360.0,
        "theta must stay inside its own bound so the position alone terminates, got {}",
        after.theta
    );
    assert!(
        step.terminated,
        "leaving the track on the negative side must terminate"
    );
}

#[test]
fn cart_pole_sutton_barto_regime_pays_zero_until_the_terminating_step() {
    // The companion above pins the DEFAULT reward regime (1.0 on every step,
    // including the first terminal one). This pins the other regime, whose
    // values are inverted relative to it: upstream Gymnasium's
    // `sutton_barto_reward` pays 0.0 while balancing and -1.0 on the step that
    // terminates, so the sign carries the entire learning signal.
    //
    // Only the declared reward RANGE was previously asserted, and that range
    // spans both signs, so flipping -1.0 to 1.0 passed the whole workspace
    // suite. Mutation testing surfaced it (2026-08-19).
    let mut env = CartPoleEnv::new(
        CartPoleConfig::default()
            .with_seed(0)
            .with_sutton_barto_reward(true),
    )
    .unwrap();
    env.reset().unwrap();

    let mut terminated_at = None;
    for step_index in 1..=CART_POLE_MAX_EPISODE_STEPS {
        let step = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
        if step.terminated {
            assert_eq!(
                step.reward, -1.0,
                "the terminating step pays -1.0 under sutton_barto_reward"
            );
            terminated_at = Some(step_index);
            break;
        }
        assert_eq!(
            step.reward, 0.0,
            "every balancing step pays 0.0 under sutton_barto_reward (step {step_index})"
        );
    }

    let terminated_at = terminated_at.expect("a constant push must topple the pole");

    // Stepping beyond termination keeps paying -1.0 in this regime, which is the
    // branch guarded by `steps_beyond_terminated` being already set.
    let beyond = env.step(CartPoleEnv::action(0).unwrap()).unwrap();
    assert_eq!(
        beyond.reward, -1.0,
        "steps beyond termination keep paying -1.0 under sutton_barto_reward \
         (terminated at {terminated_at})"
    );
}

#[test]
fn acrobot_counter_swing_pumping_drives_default_reset_to_swing_up() {
    // Feasibility was probed empirically over seeds 0..10 (500-step cap): the
    // straightforward polarity `action = 2 if dtheta1 >= 0 else 0` NEVER
    // terminates (under the coarse DT = 0.2 discretization it fights the
    // resonance), and open-loop square waves fail too. The INVERTED bang-bang
    // `action = 0 (torque -1) if dtheta1 >= 0 else 2 (torque +1)` solves for
    // EVERY probed seed in 72..=100 steps. Seed 0 is hardcoded (78 steps when
    // probed).
    let mut env = AcrobotEnv::new(AcrobotConfig::default().with_seed(0)).unwrap();
    env.reset().unwrap();

    // The free-end height from src/classic_control/acrobot.rs: termination is
    // `-cos(theta1) - cos(theta2 + theta1) > 1.0` on the post-step state.
    let height = |theta1: f64, theta2: f64| -theta1.cos() - (theta2 + theta1).cos();

    let mut termination_step = None;
    for step_index in 1..=ACROBOT_MAX_EPISODE_STEPS {
        let before = env.state().unwrap();
        assert!(
            height(before.theta1, before.theta2) <= 1.0,
            "swing-up boundary already exceeded before step {step_index}'s motion"
        );

        let action = if before.dtheta1 >= 0.0 { 0 } else { 2 };
        let step = env.step(AcrobotEnv::action(action).unwrap()).unwrap();
        let after = env.state().unwrap();

        assert!(!step.truncated, "the raw env never truncates");
        assert_eq!(
            step.terminated,
            height(after.theta1, after.theta2) > 1.0,
            "terminated must mirror the post-step free-end height predicate at step {step_index}"
        );
        // Reward mirrors src: 0.0 on the terminal step, -1.0 otherwise.
        assert_eq!(step.reward, if step.terminated { 0.0 } else { -1.0 });

        if step.terminated {
            assert!(height(after.theta1, after.theta2) > 1.0);
            termination_step = Some(step_index);
            break;
        }
    }

    let termination_step =
        termination_step.expect("the counter-swing pumping policy must swing up");
    assert!(
        termination_step <= ACROBOT_MAX_EPISODE_STEPS,
        "must terminate within the 500-step spec cap, took {termination_step}"
    );
}
