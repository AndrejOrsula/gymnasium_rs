//! Config- and input-validation policy: invalid configurations fail at the
//! owning interface (`Env::new`) before construction, accepted configurations
//! reset inside the declared observation space, and non-finite actions are
//! rejected without mutating state.

use gymnasium_core::{Env, ParameterizedEnv, Space};
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::classic_control::mountain_car_params::MountainCarParams;
use gymnasium_envs::{
    AcrobotConfig, AcrobotEnv, AcrobotState, CartPoleConfig, CartPoleEnv, CartPoleState,
    MountainCarConfig, MountainCarContinuousConfig, MountainCarContinuousEnv,
    MountainCarContinuousState, MountainCarEnv, MountainCarState, PendulumConfig, PendulumEnv,
    PendulumState, PointMassConfig, PointMassEnv, PointMassState,
};

#[test]
fn continuous_envs_reject_nonfinite_actions_without_mutating_state() {
    let mut pendulum = PendulumEnv::new(PendulumConfig::default().with_seed(7)).unwrap();
    pendulum.reset().unwrap();
    let pendulum_state = pendulum.state().unwrap();
    let error = match pendulum.step(PendulumEnv::action(f32::NAN).unwrap()) {
        Ok(_) => panic!("Pendulum accepted a NaN action"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must be finite"));
    assert_eq!(pendulum.state().unwrap(), pendulum_state);

    let mut mountain_car =
        MountainCarContinuousEnv::new(MountainCarContinuousConfig::default().with_seed(11))
            .unwrap();
    mountain_car.reset().unwrap();
    let mountain_car_state = mountain_car.state().unwrap();
    let error = match mountain_car.step(MountainCarContinuousEnv::action(f32::INFINITY).unwrap()) {
        Ok(_) => panic!("MountainCarContinuous accepted an infinite action"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must be finite"));
    assert_eq!(mountain_car.state().unwrap(), mountain_car_state);

    // PointMass validates the 2-dim action's shape and finiteness (bounds are clipped, not
    // rejected, like every continuous env here) without mutating state on rejection.
    let mut point_mass = PointMassEnv::new(PointMassConfig::default().with_seed(13)).unwrap();
    point_mass.reset().unwrap();
    let point_mass_state = point_mass.state().unwrap();
    let error = match point_mass.step(PointMassEnv::action(0.0, f32::NAN).unwrap()) {
        Ok(_) => panic!("PointMass accepted a NaN action component"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("must be finite"));
    assert_eq!(point_mass.state().unwrap(), point_mass_state);

    let wrong_shape = <gymnasium_envs::ContinuousAction as gymnasium_core::backend::TensorLike<
        f32,
    >>::from_shape_vec(&[1], vec![0.5])
    .unwrap();
    let error = match point_mass.step(wrong_shape) {
        Ok(_) => panic!("PointMass accepted a 1-dim action"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("shape [2]"));
    assert_eq!(point_mass.state().unwrap(), point_mass_state);
}

#[test]
fn cart_pole_rejects_nonfinite_next_state_without_mutating_state() {
    let initial_state = CartPoleState::new(0.0, 0.0, 0.1, f64::from(f32::MAX));
    let mut cart_pole =
        CartPoleEnv::new(CartPoleConfig::default().with_initial_state(initial_state)).unwrap();
    cart_pole.reset().unwrap();

    for attempt in 0..2 {
        let error = match cart_pole.step(CartPoleEnv::action(1).unwrap()) {
            Ok(_) => panic!("CartPole accepted a non-finite next state on attempt {attempt}"),
            Err(error) => error,
        };
        assert!(
            matches!(error, gymnasium_core::GymnasiumError::EnvLifecycleError(_)),
            "unexpected CartPole error: {error}"
        );
        assert!(error.to_string().contains("non-finite"), "{error}");
        assert_eq!(cart_pole.state(), Some(initial_state));
    }
}

/// A velocity the f32 observation cannot carry is refused at every door that sets an initial
/// state, rather than published as an infinite observation outside the observation space.
#[test]
fn cart_pole_refuses_an_initial_velocity_beyond_the_f32_observation_range() {
    for state in [
        CartPoleState::new(0.0, 1e39, 0.0, 0.0),
        CartPoleState::new(0.0, 0.0, 0.0, -1e39),
    ] {
        let error = CartPoleEnv::new(CartPoleConfig::default().with_initial_state(state))
            .err()
            .expect("an unrepresentable initial velocity constructs nothing");
        assert!(
            error.to_string().contains("f32 observation range"),
            "{error}"
        );
    }
    let mut cart_pole = CartPoleEnv::new(CartPoleConfig::default()).unwrap();
    let error = cart_pole
        .validate_reset_candidate(cart_pole.params(), Some(&[0.0, 1e39, 0.0, 0.0]))
        .unwrap_err();
    assert!(
        error.to_string().contains("f32 observation range"),
        "{error}"
    );
    cart_pole.reset().unwrap();
}

#[test]
fn native_config_validation_rejects_invalid_values_before_construction() {
    // Non-finite reset bounds previously survived construction and panicked inside
    // reset()'s random_range; they must fail at the owning interface, Env::new.
    assert!(CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(f64::NAN, 0.05)).is_err());
    assert!(
        CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(-0.05, f64::INFINITY))
            .is_err()
    );
    assert!(
        MountainCarContinuousEnv::new(
            MountainCarContinuousConfig::default().with_reset_bounds(f64::NAN, -0.4)
        )
        .is_err()
    );

    // The reset draw feeds state fields directly, so the range must stay inside the
    // state domain that the declared observation space bounds.
    assert!(CartPoleEnv::new(CartPoleConfig::default().with_reset_bounds(-1.0, 1.0)).is_err());
    assert!(
        MountainCarEnv::new(MountainCarConfig::default().with_reset_bounds(-2.0, -1.9)).is_err()
    );

    // Non-finite scalar parameters are rejected.
    assert!(
        MountainCarEnv::new(MountainCarConfig::default().with_goal_velocity(f64::NAN)).is_err()
    );
    assert!(
        MountainCarContinuousEnv::new(
            MountainCarContinuousConfig::default().with_goal_velocity(f64::INFINITY)
        )
        .is_err()
    );
    assert!(PendulumEnv::new(PendulumConfig::default().with_gravity(f64::NAN)).is_err());
    assert!(PendulumEnv::new(PendulumConfig::default().with_gravity(f64::INFINITY)).is_err());

    // PointMass reset ring: finite, ordered, non-negative, inside the arena.
    assert!(
        PointMassEnv::new(PointMassConfig::default().with_reset_radius(f64::NAN, 2.5)).is_err()
    );
    assert!(PointMassEnv::new(PointMassConfig::default().with_reset_radius(2.5, 1.5)).is_err());
    assert!(PointMassEnv::new(PointMassConfig::default().with_reset_radius(-0.5, 2.5)).is_err());
    assert!(PointMassEnv::new(PointMassConfig::default().with_reset_radius(1.5, 3.5)).is_err());

    // Initial states must be finite and inside the state domain the observation
    // space declares, so that every accepted configuration resets in-space.
    assert!(
        CartPoleEnv::new(
            CartPoleConfig::default().with_initial_state(CartPoleState::new(
                f64::NAN,
                0.0,
                0.0,
                0.0
            ))
        )
        .is_err()
    );
    assert!(
        CartPoleEnv::new(
            CartPoleConfig::default().with_initial_state(CartPoleState::new(10.0, 0.0, 0.0, 0.0))
        )
        .is_err()
    );
    assert!(
        MountainCarEnv::new(
            MountainCarConfig::default().with_initial_state(MountainCarState::new(2.0, 0.0))
        )
        .is_err()
    );
    assert!(
        MountainCarContinuousEnv::new(
            MountainCarContinuousConfig::default()
                .with_initial_state(MountainCarContinuousState::new(-0.5, 1.0))
        )
        .is_err()
    );
    assert!(
        PendulumEnv::new(
            PendulumConfig::default().with_initial_state(PendulumState::new(0.0, 100.0))
        )
        .is_err()
    );
    assert!(
        AcrobotEnv::new(
            AcrobotConfig::default().with_initial_state(AcrobotState::new(0.0, 0.0, 100.0, 0.0))
        )
        .is_err()
    );
    assert!(
        AcrobotEnv::new(
            AcrobotConfig::default().with_initial_state(AcrobotState::new(
                f64::INFINITY,
                0.0,
                0.0,
                0.0
            ))
        )
        .is_err()
    );
    assert!(
        PointMassEnv::new(
            PointMassConfig::default().with_initial_state(PointMassState::new(4.0, 0.0, 0.0, 0.0))
        )
        .is_err()
    );
    assert!(
        PointMassEnv::new(
            PointMassConfig::default().with_initial_state(PointMassState::new(0.0, 0.0, 0.0, 6.0))
        )
        .is_err()
    );
    assert!(
        PointMassEnv::new(
            PointMassConfig::default().with_initial_state(PointMassState::new(
                f64::NAN,
                0.0,
                0.0,
                0.0
            ))
        )
        .is_err()
    );
}

#[test]
fn custom_track_rejects_a_goal_above_its_right_wall() {
    let discrete = MountainCarParams {
        max_position: 0.4,
        ..MountainCarParams::default()
    };
    let error = match MountainCarEnv::new(MountainCarConfig::default().with_params(discrete)) {
        Ok(_) => panic!("a goal above the custom track must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("goal_position") && error.contains("unreachable"),
        "{error}"
    );

    let continuous = MountainCarContinuousParams {
        max_position: 0.4,
        ..MountainCarContinuousParams::default()
    };
    let error = match MountainCarContinuousEnv::new(
        MountainCarContinuousConfig::default().with_params(continuous),
    ) {
        Ok(_) => panic!("a goal above the custom track must be refused"),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("goal_position") && error.contains("unreachable"),
        "{error}"
    );
}

#[test]
fn accepted_configs_reset_inside_the_declared_observation_space() {
    // Wide-but-in-domain reset bounds stay accepted and reset in-space.
    let mut mountain_car = MountainCarEnv::new(
        MountainCarConfig::default()
            .with_seed(3)
            .with_reset_bounds(-1.2, 0.6),
    )
    .unwrap();
    let reset = mountain_car.reset().unwrap();
    assert!(
        mountain_car
            .observation_space()
            .contains(&reset.observation)
    );

    // Edge-of-domain initial states stay accepted and reset in-space.
    let mut cart_pole = CartPoleEnv::new(
        CartPoleConfig::default().with_initial_state(CartPoleState::new(4.7, 12.0, 0.0, 0.0)),
    )
    .unwrap();
    let reset = cart_pole.reset().unwrap();
    assert!(cart_pole.observation_space().contains(&reset.observation));

    // Pendulum's angle deliberately stays unbounded (the observation trig-encodes
    // it), so a large finite theta remains a valid initial state.
    let mut pendulum = PendulumEnv::new(
        PendulumConfig::default().with_initial_state(PendulumState::new(123.0, -8.0)),
    )
    .unwrap();
    let reset = pendulum.reset().unwrap();
    assert!(pendulum.observation_space().contains(&reset.observation));
}
