//! Parameters reach the device-resident kernels on every enabled CubeCL runtime.
//!
//! The per-lane parameter buffer is only worth having if a kernel actually reads it, and the
//! agreement suites cannot show that: they all run at the defaults, where reading the buffer and
//! baking a literal are indistinguishable. Each test here constructs one environment at the
//! defaults and one at a single changed field, and asserts the observable difference that field
//! is supposed to make. A kernel that ignored its parameter row would pass every other resident
//! test and fail exactly these.

use super::{HostCartPole, Rt};
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType, EnvParams, GymnasiumResult};
use gymnasium_envs::classic_control::acrobot_params::AcrobotParams;
use gymnasium_envs::classic_control::cart_pole_params::CartPoleParams;
use gymnasium_envs::classic_control::flappy_params::FlappyParams;
use gymnasium_envs::classic_control::mountain_car_continuous_params::MountainCarContinuousParams;
use gymnasium_envs::classic_control::mountain_car_params::MountainCarParams;
use gymnasium_envs::classic_control::pendulum_params::PendulumParams;
use gymnasium_envs::classic_control::point_mass_params::PointMassParams;
use gymnasium_envs::{
    ResidentAcrobot, ResidentContinuousEnv, ResidentDiscreteEnv, ResidentFlappy,
    ResidentMountainCar, ResidentMountainCarContinuous, ResidentPendulum, ResidentPixelEnv,
    ResidentPointMass,
};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type Flappy = ResidentFlappy<Rt>;
type Pendulum = ResidentPendulum<Rt>;
type MountainCar = ResidentMountainCarContinuous<Rt>;
type PointMass = ResidentPointMass<Rt>;

#[test]
fn new_discrete_families_read_lane_parameters() {
    let mut base = ResidentMountainCar::<Rt>::new(2, 815);
    let mut changed = ResidentMountainCar::<Rt>::new(2, 815);
    base.try_reset_device().expect("reset baseline MountainCar");
    changed
        .try_reset_device()
        .expect("reset changed MountainCar");
    let params = MountainCarParams {
        force: 0.005,
        ..Default::default()
    };
    changed
        .set_lane_params(0, params)
        .expect("update MountainCar lane parameters");
    base.step_host_actions(&[2, 2])
        .expect("step baseline MountainCar");
    changed
        .step_host_actions(&[2, 2])
        .expect("step changed MountainCar");
    let a = read(
        base.obs_packed_buffer()
            .expect("get baseline MountainCar observation lease")
            .into_handle(),
    );
    let b = read(
        changed
            .obs_packed_buffer()
            .expect("get changed MountainCar observation lease")
            .into_handle(),
    );
    assert_ne!(&a[..2], &b[..2]);
    assert_eq!(&a[2..], &b[2..]);

    let mut base = ResidentAcrobot::<Rt>::new(2, 816);
    let mut changed = ResidentAcrobot::<Rt>::new(2, 816);
    base.try_reset_device().expect("reset baseline Acrobot");
    changed.try_reset_device().expect("reset changed Acrobot");
    let params = AcrobotParams {
        torque_magnitude: 20.0,
        ..Default::default()
    };
    changed
        .set_lanes_params(&[(0, params)])
        .expect("update Acrobot lane parameters");
    base.step_host_actions(&[2, 2])
        .expect("step baseline Acrobot");
    changed
        .step_host_actions(&[2, 2])
        .expect("step changed Acrobot");
    let a = read(
        base.obs_packed_buffer()
            .expect("get baseline Acrobot observation lease")
            .into_handle(),
    );
    let b = read(
        changed
            .obs_packed_buffer()
            .expect("get changed Acrobot observation lease")
            .into_handle(),
    );
    assert_ne!(&a[..6], &b[..6]);
    assert_eq!(&a[6..], &b[6..]);
}

fn client() -> Client {
    Rt::client(&Dev::default())
}

fn read(handle: Handle) -> Vec<f32> {
    f32::from_bytes(&client().read_one_unchecked(handle)).to_vec()
}

/// A typed `f32` action lease over a handle allocated by the default client.
fn action_lease(handle: Handle, shape: Vec<usize>) -> GymnasiumResult<Lease> {
    // SAFETY: every caller allocates `handle` from the default client, whose selector is
    // `Dev::default()`.
    unsafe { Lease::try_from_handle(handle, shape, DeviceDType::F32, Dev::default()) }
}

fn continuous_action(n: usize, act_dim: usize, value: f32) -> Lease {
    action_lease(
        client().create_from_slice(f32::as_bytes(&vec![value; n * act_dim])),
        vec![n, act_dim],
    )
    .expect("typed continuous action")
}

/// Gravity is the textbook randomization knob, and on a Pendulum released at rest it changes the
/// very first angular velocity the kernel writes.
#[test]
fn pendulum_reads_gravity_from_the_parameter_buffer() {
    let mut heavy = PendulumParams::defaults();
    heavy.gravity = 40.0;

    let mut baseline =
        Pendulum::try_new_on(4, 11, Dev::default()).expect("default resident Pendulum");
    let mut retargeted = Pendulum::try_new_with_params_on(4, 11, heavy, Dev::default())
        .expect("parameterized resident Pendulum");

    // The first step autoresets every lane from the same seed, so both start identically.
    baseline
        .step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");
    retargeted
        .step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");
    let start_a = read(
        baseline
            .obs_packed_buffer()
            .expect("obs lease")
            .into_handle(),
    );
    let start_b = read(
        retargeted
            .obs_packed_buffer()
            .expect("obs lease")
            .into_handle(),
    );
    assert_eq!(
        start_a, start_b,
        "the reset draw does not depend on gravity, so both must start identically"
    );

    baseline
        .step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");
    retargeted
        .step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");
    let after_a = read(
        baseline
            .obs_packed_buffer()
            .expect("obs lease")
            .into_handle(),
    );
    let after_b = read(
        retargeted
            .obs_packed_buffer()
            .expect("obs lease")
            .into_handle(),
    );
    assert_ne!(
        after_a, after_b,
        "a four-fold gravity change must move the very next transition"
    );
}

/// The reset draw itself comes from the buffer: pinning the range to a single point makes every
/// lane's initial angle identical, which the default range never does.
#[test]
fn pendulum_reads_its_reset_range_from_the_parameter_buffer() {
    let mut pinned = PendulumParams::defaults();
    pinned.reset_theta_bound = 0.0;
    pinned.reset_thetadot_bound = 0.0;

    let mut env = Pendulum::try_new_with_params_on(8, 5, pinned, Dev::default())
        .expect("parameterized resident Pendulum");
    env.step_device(continuous_action(8, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");

    // Observation is [cos θ, sin θ, θ̇] per lane; a zero-width draw puts every lane at θ = 0.
    let obs = read(env.obs_packed_buffer().expect("obs lease").into_handle());
    for lane in 0..8 {
        assert!((obs[lane * 3] - 1.0).abs() < 1e-5, "cos θ at lane {lane}");
        assert!((obs[lane * 3 + 1]).abs() < 1e-5, "sin θ at lane {lane}");
        assert!((obs[lane * 3 + 2]).abs() < 1e-5, "θ̇ at lane {lane}");
    }
}

/// Moving the goal behind the start makes the very first step terminate, which the default goal
/// never does.
#[test]
fn mountain_car_continuous_reads_its_goal_from_the_parameter_buffer() {
    let mut reachable = MountainCarContinuousParams::defaults();
    reachable.goal_position = -1.2;
    reachable.goal_velocity = -0.07;

    let mut env = MountainCar::try_new_with_params_on(4, 7, reachable, Dev::default())
        .expect("parameterized resident MountainCarContinuous");
    let act_dim = MountainCar::ACT_DIM;

    // First step autoresets every lane; the second is the first real transition.
    env.step_device(continuous_action(4, act_dim, 0.0))
        .expect("resident step");
    let step = env
        .step_device(continuous_action(4, act_dim, 0.0))
        .expect("resident step");
    let terminated = u32::from_bytes(
        &client().read_one_unchecked(step.terminated_buffer().expect("lease").into_handle()),
    )
    .to_vec();
    assert!(
        terminated.iter().all(|flag| *flag == 1),
        "a goal every reachable state satisfies must terminate immediately, got {terminated:?}"
    );
}

/// Drag is the dynamics knob a randomization loop reaches for, and it changes the transition
/// after the point mass has picked up speed.
#[test]
fn point_mass_reads_drag_from_the_parameter_buffer() {
    let mut sticky = PointMassParams::defaults();
    sticky.drag = 5.0;

    let act_dim = PointMass::ACT_DIM;
    let mut baseline = PointMass::try_new_on(4, 3, Dev::default()).expect("default PointMass");
    let mut retargeted = PointMass::try_new_with_params_on(4, 3, sticky, Dev::default())
        .expect("parameterized PointMass");

    let mut last = (Vec::new(), Vec::new());
    for _ in 0..4 {
        baseline
            .step_device(continuous_action(4, act_dim, 1.0))
            .expect("resident step");
        retargeted
            .step_device(continuous_action(4, act_dim, 1.0))
            .expect("resident step");
        last = (
            read(
                baseline
                    .obs_packed_buffer()
                    .expect("obs lease")
                    .into_handle(),
            ),
            read(
                retargeted
                    .obs_packed_buffer()
                    .expect("obs lease")
                    .into_handle(),
            ),
        );
    }
    assert_ne!(
        last.0, last.1,
        "a fifty-fold drag change must move the trajectory"
    );
}

/// A pinned gap-centre draw puts every lane's pipe hole at the same row, which the default
/// ten-unit draw range never does across eight lanes.
#[test]
fn flappy_reads_its_gap_draw_range_from_the_parameter_buffer() {
    let mut pinned = FlappyParams::defaults();
    pinned.gap_draw_low = 8.0;
    pinned.gap_draw_span = 0.0;

    let mut env = Flappy::try_new_with_params_on(8, 9, pinned, Dev::default())
        .expect("parameterized resident Flappy");
    env.reset_env();

    let frames = read(
        env.render_packed_buffer()
            .expect("render lease")
            .into_handle(),
    );
    let pixels = Flappy::RENDER_C * Flappy::RENDER_H * Flappy::RENDER_W;
    let first = &frames[..pixels];
    for lane in 1..8 {
        assert_eq!(
            &frames[lane * pixels..(lane + 1) * pixels],
            first,
            "with the gap draw pinned to one value every lane must render the same frame"
        );
    }
}

/// The renderer reads the SAME gap half-height the collision test does, so widening the gap
/// widens the drawn hole. If the renderer kept its own baked constant the picture would
/// desynchronise from the physics the moment a lane was retargeted.
#[test]
fn the_flappy_renderer_reads_the_gap_half_height_from_the_parameter_buffer() {
    let bright = |params: FlappyParams| -> usize {
        let mut env = Flappy::try_new_with_params_on(1, 4, params, Dev::default())
            .expect("parameterized resident Flappy");
        env.reset_env();
        read(
            env.render_packed_buffer()
                .expect("render lease")
                .into_handle(),
        )
        .into_iter()
        .filter(|value| *value > 0.5)
        .count()
    };

    let mut narrow = FlappyParams::defaults();
    narrow.gap_half_height = 1.0;
    let mut wide = FlappyParams::defaults();
    wide.gap_half_height = 6.0;

    assert!(
        bright(narrow) > bright(wide),
        "a wider gap cuts more pipe out of the frame, so fewer pixels stay lit"
    );
}

/// The host-state accelerated vector environment routes its physics through the parameter-aware
/// door, so a heavier pole changes the trajectory its GPU kernel produces.
#[test]
fn the_accelerated_cart_pole_vector_env_passes_its_parameters_to_the_kernel() {
    use gymnasium_core::{VectorAutoResetMode, VectorEnv, VectorResetOptions};
    use gymnasium_envs::CartPoleConfig;

    let mut heavy = CartPoleParams::defaults();
    heavy.mass_pole = 5.0;

    let rollout = |params: CartPoleParams| -> Vec<f32> {
        let cfg = CartPoleConfig::default().with_seed(19).with_params(params);
        let mut env = HostCartPole::new(cfg, 2, VectorAutoResetMode::NextStep)
            .expect("accelerated CartPole vector env");
        env.reset(VectorResetOptions::new()).expect("seeded reset");
        let actions = gymnasium_core::batch_tensors(&[
            gymnasium_envs::CartPoleEnv::action(1).expect("action"),
            gymnasium_envs::CartPoleEnv::action(1).expect("action"),
        ])
        .expect("batched actions");
        let step = env.step(actions).expect("vector step");
        step.observations
            .as_slice()
            .expect("contiguous observation")
            .to_vec()
    };

    let baseline = rollout(CartPoleParams::defaults());
    let retargeted = rollout(heavy);
    assert_ne!(
        baseline, retargeted,
        "a fifty-fold pole mass must change the transition the kernel computes"
    );
}

/// A physics provider written before parameters existed keeps working at the defaults and is
/// refused for any other level, rather than silently simulating the wrong world.
#[test]
fn a_parameter_agnostic_physics_provider_is_refused_for_a_non_default_level() {
    use gymnasium_envs::classic_control::cart_pole_cubecl::{
        CartPolePhysics, CartPolePhysicsOutput,
    };

    #[derive(Debug, Default, Clone, Copy)]
    struct LegacyPhysics;

    impl CartPolePhysics for LegacyPhysics {
        fn new() -> Self {
            Self
        }

        fn step(
            &self,
            in_x: &[f64],
            in_x_dot: &[f64],
            in_theta: &[f64],
            in_theta_dot: &[f64],
            _in_action: &[u32],
        ) -> CartPolePhysicsOutput {
            (
                in_x.to_vec(),
                in_x_dot.to_vec(),
                in_theta.to_vec(),
                in_theta_dot.to_vec(),
            )
        }
    }

    let state = [0.0_f64];
    let action = [0_u32];
    LegacyPhysics
        .try_step_with_params(
            &CartPoleParams::defaults(),
            &state,
            &state,
            &state,
            &state,
            &action,
        )
        .expect("the default level is exactly what a legacy provider simulates");

    let mut heavy = CartPoleParams::defaults();
    heavy.gravity = 3.0;
    let error = LegacyPhysics
        .try_step_with_params(&heavy, &state, &state, &state, &state, &action)
        .expect_err("legacy provider rejects non-default parameters")
        .to_string();
    assert!(error.contains("try_step_with_params"), "{error}");
}

/// The write lands before the next launch, so a lane that autoresets on that launch draws its
/// fresh state from the NEW bounds inside the kernel, with no host synchronisation. This is the
/// property that makes keeping parameters on the device worth the buffer.
#[test]
fn a_lane_retargeted_before_its_reset_draws_from_the_new_bounds() {
    let mut env = Pendulum::try_new_on(4, 21, Dev::default()).expect("default resident Pendulum");

    // The first step autoresets every lane from the default range.
    env.step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");

    let mut pinned = PendulumParams::defaults();
    pinned.reset_theta_bound = 0.0;
    pinned.reset_thetadot_bound = 0.0;
    env.set_params(pinned).expect("dynamic parameter write");

    // Force every lane to reset on the next launch, which happens entirely in the kernel.
    env.reset();
    env.step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");

    let obs = read(env.obs_packed_buffer().expect("obs lease").into_handle());
    for lane in 0..4 {
        assert!(
            (obs[lane * 3] - 1.0).abs() < 1e-5 && obs[lane * 3 + 2].abs() < 1e-5,
            "lane {lane} reset from the old bounds: {:?}",
            &obs[lane * 3..lane * 3 + 3]
        );
    }
}

/// A per-lane write retargets exactly one lane. Every other lane keeps the level it had, which is
/// what a population-based or level-replay loop needs from a batched environment.
#[test]
fn a_per_lane_write_changes_only_that_lane() {
    let mut env = Pendulum::try_new_on(4, 33, Dev::default()).expect("default resident Pendulum");
    env.step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");

    let mut pinned = PendulumParams::defaults();
    pinned.reset_theta_bound = 0.0;
    pinned.reset_thetadot_bound = 0.0;
    env.set_lane_params(2, pinned).expect("per-lane write");

    env.reset();
    env.step_device(continuous_action(4, Pendulum::ACT_DIM, 0.0))
        .expect("resident step");

    let obs = read(env.obs_packed_buffer().expect("obs lease").into_handle());
    assert!(
        (obs[2 * 3] - 1.0).abs() < 1e-5 && obs[2 * 3 + 2].abs() < 1e-5,
        "the retargeted lane must reset at rest, got {:?}",
        &obs[6..9]
    );
    for lane in [0usize, 1, 3] {
        assert!(
            (obs[lane * 3] - 1.0).abs() > 1e-5 || obs[lane * 3 + 2].abs() > 1e-5,
            "lane {lane} was not retargeted and must still draw from the default range"
        );
    }
}

/// A resident environment publishes its spaces as compile-time constants, so a static field must
/// stay at its default. The refusal is typed, and it leaves the environment untouched.
#[test]
fn a_static_field_is_refused_by_a_resident_environment() {
    let mut narrowed = PendulumParams::defaults();
    narrowed.max_speed = 2.0;

    let error = match Pendulum::try_new_with_params_on(2, 1, narrowed, Dev::default()) {
        Ok(_) => panic!("a static field must be refused at construction too"),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("static"), "{error}");

    let mut env = Pendulum::try_new_on(2, 1, Dev::default()).expect("default resident Pendulum");
    let error = env
        .set_params(narrowed)
        .expect_err("resident provider rejects a changed static field")
        .to_string();
    assert!(error.contains("static"), "{error}");

    // The refused write changed nothing: the environment still steps.
    env.step_device(continuous_action(2, Pendulum::ACT_DIM, 0.0))
        .expect("resident step after a refused write");
}

/// A cross-field violation is refused by the same door, so a level that no environment could
/// honour never reaches the device.
#[test]
fn a_cross_field_violation_is_refused_by_a_resident_environment() {
    let mut invalid = FlappyParams::defaults();
    invalid.gap_draw_span = 15.0;

    let mut env = Flappy::try_new_on(2, 2, Dev::default()).expect("default resident Flappy");
    let error = env
        .set_params(invalid)
        .expect_err("resident provider rejects a cross-field violation")
        .to_string();
    assert!(error.contains("outside the"), "{error}");
}
