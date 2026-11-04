//! UI-agnostic drawable scenes for native environments.
//!
//! [`scene_from_obs`] turns an environment's name plus a live observation vector into a
//! [`gymnasium_core::Scene`] of normalized 2D [`gymnasium_core::Primitive`]s that any frontend
//! (e.g. an egui web app) can paint without knowing anything about the physics. The renderer is
//! stateless: it only needs the observation. Every classic-control observation except host
//! Flappy's is state-sufficient for drawing (the angle envs trig-encode their angles, which we
//! recover via `atan2`). Host Flappy observes a `[1, 16, 16]` pixel frame from which the state
//! cannot be recovered, so its frame is drawn as pixels rather than decoded.
//!
//! This module owns the NAME door and the observation decoding, and nothing else. Every drawing
//! decision belongs to [`crate::classic_control::visual`], the one visual owner, which takes a state and that
//! environment's parameters. Because this door is handed a name and an observation and has no
//! environment to ask, it passes the SCHEMA DEFAULTS. An environment's own `render()` passes its
//! own parameters instead, so a retargeted environment draws the world it simulates while this
//! stateless door keeps drawing the published one.
//!
//! Coordinate convention: normalized space with x,y in [-1, 1], origin at the center, +y up.
//! Colors are straight RGBA bytes.

use gymnasium_core::{EnvParams, Scene};

use super::acrobot::AcrobotState;
use super::cart_pole::CartPoleState;
use super::flappy_params::FlappyParams;
use super::mountain_car::MountainCarState;
use super::mountain_car_continuous::MountainCarContinuousState;
use super::pendulum::PendulumState;
use super::point_mass::PointMassState;
use super::visual;
#[cfg(feature = "rapier")]
use crate::physics::lander::LanderParams;
#[cfg(test)]
use crate::toy_text::grid_world::{GridWorldConfig, GridWorldEnv};

/// Build a drawable [`Scene`] from an environment's NAME and its current observation vector —
/// the stateless renderer the web frontend calls with a live training observation. Returns
/// `None` for an unknown env or a wrong-length obs. Every observation layout is decoded into
/// state and drawn, except Flappy's `16 x 16` pixel frame, which is drawn pixel for pixel because
/// it does not determine the state.
#[must_use]
pub fn scene_from_obs(env: &str, obs: &[f32]) -> Option<Scene> {
    draw_named(env, obs, None)
}

/// [`scene_from_obs`] drawn with explicit parameters: `params` holds one value per field of the
/// environment's parameter schema, in schema order (the [`EnvParams::to_values`] layout).
///
/// This is the door for a consumer that holds a lane's observation and that lane's parameters
/// but no environment to ask, such as a browser reading a resident batch back: a lane retargeted
/// to a longer pole is drawn with one, as the environment's own `render()` would draw it.
/// Returns `None` where [`scene_from_obs`] does, and for values the schema or the parameter
/// type's cross-field validation refuses. Flappy's pixel frame is drawn as pixels whatever the
/// parameters.
#[must_use]
pub fn scene_from_obs_with_params(env: &str, obs: &[f32], params: &[f64]) -> Option<Scene> {
    draw_named(env, obs, Some(params))
}

fn draw_named(env: &str, obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    match normalize_name(env).as_str() {
        "cartpole" => draw(obs, params, cart_pole_state, visual::cart_pole_scene),
        "pendulum" => draw(obs, params, pendulum_state, visual::pendulum_scene),
        "mountaincar" => draw(obs, params, mountain_car_state, visual::mountain_car_scene),
        "mountaincarcontinuous" => draw(
            obs,
            params,
            mountain_car_continuous_state,
            visual::mountain_car_continuous_scene,
        ),
        "acrobot" => draw(obs, params, acrobot_state, visual::acrobot_scene),
        "pointmass" => draw(obs, params, point_mass_state, visual::point_mass_scene),
        "cartpoleswingup" => super::cart_pole_swing_up::scene_from_observation(obs, params),
        "doublecartpole" => super::double_cart_pole::scene_from_observation(obs, params),
        "ballbeam" => super::ball_beam::scene_from_observation(obs, params),
        "furutapendulum" => super::furuta_pendulum::scene_from_observation(obs, params),
        "quadrotor2d" => super::quadrotor_2d::scene_from_observation(obs, params),
        "frozenlake" => crate::toy_text::frozen_lake::scene_from_observation(obs, params),
        "cliffwalking" => crate::toy_text::cliff_walking::scene_from_observation(obs, params),
        "taxi" => crate::toy_text::taxi::scene_from_observation(obs, params),
        "blackjack" => crate::toy_text::blackjack::scene_from_observation(obs, params),
        "gridworld" => crate::toy_text::grid_world::scene_from_observation(obs, params),
        "fourinarow" => crate::board_games::four_in_a_row::scene_from_observation(obs, params),
        "reversi" => crate::board_games::reversi::scene_from_observation(obs, params),
        "tsp" => crate::combinatorial::tsp::scene_from_observation(obs, params),
        "knapsack" => crate::combinatorial::knapsack::scene_from_observation(obs, params),
        "blocktower" => crate::board_games::block_tower::scene_from_observation(obs, params),
        "flocking" => crate::swarm::flocking::scene_from_observation(obs, params),
        "targettracking" => crate::swarm::target_tracking::scene_from_observation(obs, params),
        "volleyball" => crate::arcade::volleyball::scene_from_observation(obs, params),
        "airhockey" => crate::arcade::air_hockey::scene_from_observation(obs, params),
        "paddleball" => crate::arcade::paddle_ball::scene_from_observation(obs, params),
        "mazebeacon" => crate::device_tasks::maze::beacon_scene_from_observation(obs, params),
        "mazekeys" => crate::device_tasks::maze::keys_scene_from_observation(obs, params),
        "mazerecall" => crate::device_tasks::maze::recall_scene_from_observation(obs, params),
        "wildfire" => crate::device_tasks::wildfire::scene_from_observation(obs, params),
        "cellgarden" => crate::device_tasks::cell_garden::scene_from_observation(obs, params),
        "fluidherding" => crate::device_tasks::fluid_herding::scene_from_observation(obs, params),
        "patternsculpting" => {
            crate::device_tasks::pattern_sculpting::scene_from_observation(obs, params)
        }
        "echolocate" => crate::device_tasks::echo_locate::scene_from_observation(obs, params),
        "shepherd" => crate::device_tasks::shepherd::scene_from_observation(obs, params),
        "hiddenlander" => crate::device_tasks::hidden_lander::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "lander" => lander_scene(obs, params),
        #[cfg(feature = "rapier")]
        "landercontinuous" => lander_scene(obs, params),
        #[cfg(feature = "rapier")]
        "reacher" => crate::physics::reacher::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "pusher" => crate::physics::pusher::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "halfcheetah" => crate::physics::HalfCheetahEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "hopper" => crate::physics::HopperEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "walker2d" => crate::physics::Walker2dEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier3d")]
        "ant" => crate::physics::AntEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier3d")]
        "humanoid" => crate::physics::HumanoidEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier3d")]
        "humanoidstandup" => {
            crate::physics::HumanoidStandupEnv::scene_from_observation(obs, params)
        }
        "controlsuitecartpoleswingup"
        | "controlsuitecartpoleswingupsparse"
        | "controlsuitecartpolebalance"
        | "controlsuitecartpolebalancesparse" => {
            crate::control_suite::cartpole::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "invertedpendulum" => {
            crate::physics::InvertedPendulumEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "inverteddoublependulum" => {
            crate::physics::InvertedDoublePendulumEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "swimmer" => crate::physics::SwimmerEnv::scene_from_observation(obs, params),
        #[cfg(feature = "rapier")]
        "controlsuitewalkerstand" => {
            crate::control_suite::WalkerStandEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitependulumswingup" => {
            crate::control_suite::PendulumSwingupEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuiteacrobotswingup" => {
            crate::control_suite::AcrobotSwingupEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuiteacrobotswingupsparse" => {
            crate::control_suite::AcrobotSwingupSparseEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitereachereasy" => {
            crate::control_suite::ReacherEasyEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitereacherhard" => {
            crate::control_suite::ReacherHardEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitepointmasseasy" => {
            crate::control_suite::PointMassEasyEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitecheetahrun" => {
            crate::control_suite::CheetahRunEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitewalkerwalk" => {
            crate::control_suite::WalkerWalkEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitewalkerrun" => {
            crate::control_suite::WalkerRunEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitefingerspin" => {
            crate::control_suite::FingerSpinEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuiteswimmerswimmer6" => {
            crate::control_suite::Swimmer6Env::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuiteswimmerswimmer15" => {
            crate::control_suite::Swimmer15Env::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitecartpoletwopoles" => {
            crate::control_suite::CartpoleTwoPolesEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitecartpolethreepoles" => {
            crate::control_suite::CartpoleThreePolesEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitehopperstand" => {
            crate::control_suite::HopperStandEnv::scene_from_observation(obs, params)
        }
        #[cfg(feature = "rapier")]
        "controlsuitehopperhop" => {
            crate::control_suite::HopperHopEnv::scene_from_observation(obs, params)
        }
        // Flappy's observation is a pixel frame. This door accepts that frame, which it draws as
        // pixels because the frame does not determine the state, and the four-value state row
        // `[bird_y, bird_vy, pipe_x, gap_y]` the resident twin packs, which it draws like every
        // other row. The two lengths, 256 and 4, cannot be confused.
        "flappy" => {
            let params = resolve_params::<FlappyParams>(params)?;
            match visual::FlappyState::from_obs(obs) {
                Some(state) => Some(visual::flappy_scene(state, &params)),
                None => visual::flappy_frame_scene(obs),
            }
        }
        _ => None,
    }
}

#[cfg(feature = "rapier")]
fn lander_scene(obs: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    if let Some(values) = params {
        LanderParams::from_values_checked(values).ok()?;
    }
    crate::physics::lander::scene_from_observation(obs, params)
}

/// The schema defaults when no values are given, else the checked values.
fn resolve_params<P: EnvParams>(params: Option<&[f64]>) -> Option<P> {
    match params {
        None => Some(P::defaults()),
        Some(values) => P::from_values_checked(values).ok(),
    }
}

fn draw<P: EnvParams, S>(
    obs: &[f32],
    params: Option<&[f64]>,
    decode: fn(&[f32]) -> Option<S>,
    scene: fn(S, &P) -> Scene,
) -> Option<Scene> {
    let params = resolve_params::<P>(params)?;
    Some(scene(decode(obs)?, &params))
}

// The per-family observation decoders, each the ONE decode of its observation layout. The
// `pub(super)` ones also decode the resident environments' per-lane scene rows, so a stateless
// scene and a resident lane's scene recover the same state from the same row.

pub(super) fn cart_pole_state(obs: &[f32]) -> Option<CartPoleState> {
    let [x, x_dot, theta, theta_dot] = <[f32; 4]>::try_from(obs).ok()?;
    Some(CartPoleState::new(
        f64::from(x),
        f64::from(x_dot),
        f64::from(theta),
        f64::from(theta_dot),
    ))
}

pub(super) fn pendulum_state(obs: &[f32]) -> Option<PendulumState> {
    let [cos_theta, sin_theta, thetadot] = <[f32; 3]>::try_from(obs).ok()?;
    Some(PendulumState::new(
        f64::from(sin_theta).atan2(f64::from(cos_theta)),
        f64::from(thetadot),
    ))
}

pub(super) fn mountain_car_state(obs: &[f32]) -> Option<MountainCarState> {
    let [position, velocity] = <[f32; 2]>::try_from(obs).ok()?;
    Some(MountainCarState::new(
        f64::from(position),
        f64::from(velocity),
    ))
}

pub(super) fn mountain_car_continuous_state(obs: &[f32]) -> Option<MountainCarContinuousState> {
    let [position, velocity] = <[f32; 2]>::try_from(obs).ok()?;
    Some(MountainCarContinuousState::new(
        f64::from(position),
        f64::from(velocity),
    ))
}

pub(super) fn acrobot_state(obs: &[f32]) -> Option<AcrobotState> {
    let [cos1, sin1, cos2, sin2, dtheta1, dtheta2] = <[f32; 6]>::try_from(obs).ok()?;
    Some(AcrobotState::new(
        f64::from(sin1).atan2(f64::from(cos1)),
        f64::from(sin2).atan2(f64::from(cos2)),
        f64::from(dtheta1),
        f64::from(dtheta2),
    ))
}

pub(super) fn point_mass_state(obs: &[f32]) -> Option<PointMassState> {
    let [x, y, vx, vy] = <[f32; 4]>::try_from(obs).ok()?;
    Some(PointMassState::new(
        f64::from(x),
        f64::from(y),
        f64::from(vx),
        f64::from(vy),
    ))
}

/// Fold an env name or id into a bare lowercase key: strips any registry path prefix
/// (`rs/classic_control/mountain_car` -> `mountain_car`), a trailing Gymnasium-style version
/// suffix (`CartPole-v1` -> `CartPole`), and any `_`/`-`/space separators
/// (`mountain_car` -> `mountaincar`) so short names, registry ids, and Python-Gymnasium-style
/// versioned ids all match.
fn normalize_name(env: &str) -> String {
    let tail = env.rsplit('/').next().unwrap_or(env);
    let tail = strip_version_suffix(tail);
    // Control Suite rows keep their family in the key: `rs/control_suite/cartpole_swingup` and
    // `rs/classic_control/cart_pole_swing_up` share a tail, and the Python-folded name
    // (`ControlSuiteCartpoleSwingup-v0`) already carries the family.
    // The maze rows' tails (`beacon`, `keys`, `recall`) need their family the same way.
    let family = if env.contains("control_suite/") {
        "controlsuite"
    } else if env.contains("maze/") {
        "maze"
    } else {
        ""
    };
    family
        .chars()
        .chain(tail.chars())
        .filter(char::is_ascii_alphanumeric)
        .flat_map(char::to_lowercase)
        .collect()
}

/// Strip a trailing `-v<digits>` or `_v<digits>` version suffix (e.g. `-v0`, `-v1`, `_v2`) if
/// present, leaving the rest of the string untouched. Mirrors the version-suffix shape checked
/// by `looks_like_version_suffix` in `gymnasium_core::registration`, adapted for a bare
/// `<name>-v<n>` id instead of a `/`-separated path segment.
fn strip_version_suffix(name: &str) -> &str {
    for sep in ['-', '_'] {
        if let Some((head, number)) = name.rsplit_once(sep)
            && number.starts_with('v')
            && number.len() > 1
            && number[1..].chars().all(|c| c.is_ascii_digit())
        {
            return head;
        }
    }
    name
}

#[cfg(test)]
mod tests {
    use super::super::cart_pole_params::{CartPoleParams, IDX_LENGTH};
    use super::*;
    use gymnasium_core::{Env, Primitive};

    /// Every coordinate a primitive carries must be finite and within a sane normalized
    /// bound. Returns the count of coordinates checked so callers can assert non-empty.
    fn assert_primitive_coords_sane(prim: &Primitive) -> usize {
        let check = |v: f32| {
            assert!(v.is_finite(), "coordinate must be finite, got {v}");
            assert!(v.abs() <= 2.0, "coordinate {v} outside |coord| <= 2.0");
        };
        match prim {
            Primitive::Line { x1, y1, x2, y2, .. } => {
                for v in [*x1, *y1, *x2, *y2] {
                    check(v);
                }
                4
            }
            Primitive::Circle { x, y, radius, .. } => {
                for v in [*x, *y, *radius] {
                    check(v);
                }
                3
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                ..
            } => {
                for v in [*x, *y, *width, *height] {
                    check(v);
                }
                4
            }
            Primitive::Polygon { points, .. } => {
                for (px, py) in points {
                    check(*px);
                    check(*py);
                }
                points.len() * 2
            }
        }
    }

    fn assert_scene_sane(scene: &Scene) {
        assert!(
            !scene.primitives.is_empty(),
            "scene must have at least one primitive"
        );
        assert!(
            scene.aspect_ratio.is_finite() && scene.aspect_ratio > 0.0,
            "aspect ratio must be a positive finite number"
        );
        let mut total = 0;
        for prim in &scene.primitives {
            total += assert_primitive_coords_sane(prim);
        }
        assert!(total > 0, "scene must carry some coordinates");
    }

    #[test]
    fn scene_cartpole() {
        // Plausible near-reset state: cart near center, pole slightly tilted.
        let scene = scene_from_obs("cartpole", &[0.1, 0.0, 0.05, 0.0]).expect("cartpole scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 2.0);
        // Registry id form must resolve to the same env.
        assert!(scene_from_obs("rs/classic_control/cart_pole", &[0.0, 0.0, 0.0, 0.0]).is_some());
    }

    #[test]
    fn scene_pendulum() {
        // Upright: theta = 0 => cos = 1, sin = 0.
        let scene = scene_from_obs("pendulum", &[1.0, 0.0, 0.0]).expect("pendulum scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.0);
        // Hanging down: theta = pi => cos = -1, sin = 0.
        assert!(scene_from_obs("pendulum", &[-1.0, 0.0, 0.0]).is_some());
    }

    #[test]
    fn scene_mountaincar() {
        // Typical reset position ~ -0.5, zero velocity.
        let scene = scene_from_obs("mountaincar", &[-0.5, 0.0]).expect("mountaincar scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.5);
    }

    #[test]
    fn scene_mountaincarcontinuous() {
        let scene =
            scene_from_obs("mountaincarcontinuous", &[-0.5, 0.0]).expect("mountaincarcont scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.5);
    }

    #[test]
    fn scene_acrobot() {
        // Hanging down: theta1 = theta2 = 0 => cos = 1, sin = 0 for both.
        let scene =
            scene_from_obs("acrobot", &[1.0, 0.0, 1.0, 0.0, 0.0, 0.0]).expect("acrobot scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.0);
        // A non-trivial pose stays in bounds too.
        assert!(scene_from_obs("acrobot", &[0.5, 0.87, -0.5, 0.87, 1.0, -2.0]).is_some());
    }

    #[test]
    fn scene_pointmass() {
        // Typical reset state: on the outer ring, zero velocity.
        let scene = scene_from_obs("pointmass", &[1.5, -1.0, 0.0, 0.0]).expect("pointmass scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.0);
        // Registry id form and a moving state must resolve too, staying in bounds.
        assert!(scene_from_obs("rs/classic_control/point_mass", &[3.0, -3.0, 5.0, -5.0]).is_some());
        // Wrong-length obs for the known env correctly returns None.
        assert!(scene_from_obs("pointmass", &[0.0, 0.0]).is_none());
    }

    #[test]
    fn scene_flappy_draws_the_host_frame_pixel_for_pixel() {
        let params = FlappyParams::defaults();
        let frame = visual::FlappyState::new(8.0, 0.0, 12.0, 8.0).pixels(&params);
        let lit = frame.iter().filter(|&&value| value > 0.0).count();
        assert!(lit > 0, "the frame must light the bird and the pipe");

        let scene =
            scene_from_obs("rs/classic_control/flappy", &frame).expect("flappy frame scene");
        assert_scene_sane(&scene);
        assert_eq!(scene.aspect_ratio, 1.0);
        let rects: Vec<_> = scene
            .primitives
            .iter()
            .filter_map(|primitive| match primitive {
                Primitive::Rect { x, y, .. } => Some((*x, *y)),
                _ => None,
            })
            .collect();
        assert_eq!(rects.len(), lit, "one square per lit pixel");
        // The bird's centre pixel (row 8, column 4) sits at world (4, 8): x = -0.5, y = 0.
        assert!(rects.contains(&(-0.5, 0.0)), "rects: {rects:?}");
        // The resident state row still decodes; any other length is refused.
        assert!(scene_from_obs("flappy", &[8.0, 0.0, 12.0, 8.0]).is_some());
        assert!(scene_from_obs("flappy", &frame[1..]).is_none());
    }

    #[test]
    fn unknown_env_and_wrong_length_return_none() {
        assert!(scene_from_obs("nonsense", &[]).is_none());
        // Wrong-length obs for a known env.
        assert!(scene_from_obs("cartpole", &[0.0, 0.0]).is_none());
        assert!(scene_from_obs("pendulum", &[0.0, 0.0]).is_none());
    }

    #[test]
    fn scene_routes_native_toy_text_ids_and_names() {
        let frozen_lake: [f32; 16] =
            std::array::from_fn(|index| if index == 0 { 1.0 } else { 0.0 });
        assert_eq!(
            scene_from_obs("rs/toy_text/frozen_lake", &frozen_lake),
            crate::toy_text::frozen_lake::scene_from_observation(&frozen_lake, None)
        );
        assert!(scene_from_obs("FrozenLake-v1", &frozen_lake).is_some());
        assert!(scene_from_obs("frozen_lake", &frozen_lake[..15]).is_none());

        assert_eq!(
            scene_from_obs("rs/toy_text/cliff_walking", &[0.0]),
            crate::toy_text::cliff_walking::scene_from_observation(&[0.0], None)
        );
        assert!(scene_from_obs("CliffWalking-v0", &[0.0]).is_some());
        assert!(scene_from_obs("cliff_walking", &[]).is_none());

        let taxi = [0.0, 0.0, 0.0, 0.0];
        assert_eq!(
            scene_from_obs("rs/toy_text/taxi", &taxi),
            crate::toy_text::taxi::scene_from_observation(&taxi, None)
        );
        assert!(scene_from_obs("Taxi-v3", &taxi).is_some());
        assert!(scene_from_obs("taxi", &taxi[..3]).is_none());

        let blackjack = [20.0, 10.0, 0.0];
        assert_eq!(
            scene_from_obs("rs/toy_text/blackjack", &blackjack),
            crate::toy_text::blackjack::scene_from_observation(&blackjack, None)
        );
        assert!(scene_from_obs("Blackjack-v1", &blackjack).is_some());
        assert!(scene_from_obs("blackjack", &blackjack[..2]).is_none());

        let grid_world = GridWorldEnv::new(GridWorldConfig::default())
            .expect("default GridWorld")
            .reset()
            .expect("GridWorld reset")
            .observation;
        let grid_world = grid_world
            .as_slice()
            .expect("contiguous GridWorld observation");
        assert_eq!(
            scene_from_obs("rs/toy_text/grid_world", grid_world),
            crate::toy_text::grid_world::scene_from_observation(grid_world, None)
        );
        assert!(scene_from_obs("GridWorld-v0", grid_world).is_some());
        assert!(scene_from_obs("grid_world", &grid_world[..grid_world.len() - 1]).is_none());

        assert!(scene_from_obs_with_params("taxi", &taxi, &[]).is_none());
    }

    #[test]
    fn scene_routes_the_host_only_continuous_control_rows() {
        type Direct = fn(&[f32], Option<&[f64]>) -> Option<Scene>;
        let rows: [(&str, &str, &[f32], Direct); 4] = [
            (
                "rs/classic_control/double_cart_pole",
                "DoubleCartPole-v0",
                &[0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                super::super::double_cart_pole::scene_from_observation,
            ),
            (
                "rs/classic_control/ball_beam",
                "BallBeam-v0",
                &[0.1, 0.0, 0.05, 0.0, -0.2],
                super::super::ball_beam::scene_from_observation,
            ),
            (
                "rs/classic_control/furuta_pendulum",
                "FurutaPendulum-v0",
                &[1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
                super::super::furuta_pendulum::scene_from_observation,
            ),
            (
                "rs/classic_control/quadrotor_2d",
                "Quadrotor2D-v0",
                &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.5, 2.0],
                super::super::quadrotor_2d::scene_from_observation,
            ),
        ];
        for (id, alias, observation, direct) in rows {
            let routed = scene_from_obs(id, observation);
            assert!(routed.is_some(), "{id}");
            assert_eq!(routed, direct(observation, None), "{id}");
            assert_eq!(scene_from_obs(alias, observation), routed, "{alias}");
            assert!(
                scene_from_obs(id, &observation[1..]).is_none(),
                "{id} short"
            );
            assert!(
                scene_from_obs_with_params(id, observation, &[]).is_none(),
                "{id} params"
            );
        }
    }

    #[test]
    fn control_suite_rows_keep_their_family_in_the_routing_key() {
        let cartpole = [0.0, -1.0, 0.0, 0.0, 0.0];
        let suite = crate::control_suite::cartpole::scene_from_observation(&cartpole, None);
        assert!(suite.is_some());
        assert_eq!(
            scene_from_obs("rs/control_suite/cartpole_swingup", &cartpole),
            suite
        );
        assert_eq!(
            scene_from_obs("rs/ControlSuiteCartpoleSwingup-v0", &cartpole),
            suite
        );
        for variant in ["swingup_sparse", "balance", "balance_sparse"] {
            assert_eq!(
                scene_from_obs(&format!("rs/control_suite/cartpole_{variant}"), &cartpole),
                suite
            );
        }
        // The classic swing-up shares the tail but draws its own five-value layout.
        let classic = [0.0, 0.0, -1.0, 0.0, 0.0];
        assert_eq!(
            scene_from_obs("rs/classic_control/cart_pole_swing_up", &classic),
            super::super::cart_pole_swing_up::scene_from_observation(&classic, None)
        );
        assert_ne!(
            scene_from_obs("rs/classic_control/cart_pole_swing_up", &classic),
            scene_from_obs("rs/control_suite/cartpole_swingup", &classic)
        );
    }

    #[cfg(feature = "rapier")]
    #[test]
    fn scene_routes_the_locomotion_rows() {
        use crate::physics::{HalfCheetahEnv, HopperEnv, Walker2dEnv};

        let cheetah = [0.0_f32; 17];
        assert_eq!(
            scene_from_obs("rs/physics/half_cheetah", &cheetah),
            HalfCheetahEnv::scene_from_observation(&cheetah, None)
        );
        assert!(scene_from_obs("HalfCheetah-v4", &cheetah).is_some());
        let mut hopper = [0.0_f32; 11];
        hopper[0] = 1.25;
        assert_eq!(
            scene_from_obs("rs/physics/hopper", &hopper),
            HopperEnv::scene_from_observation(&hopper, None)
        );
        assert!(scene_from_obs("rs/physics/walker2d", &[0.0; 17]).is_some());
        assert_eq!(
            scene_from_obs("rs/physics/walker2d", &[0.0; 17]),
            Walker2dEnv::scene_from_observation(&[0.0; 17], None)
        );
        assert!(scene_from_obs("rs/control_suite/cheetah_run", &cheetah).is_some());
        let mut walker = [0.0_f32; 24];
        for body in 0..7 {
            walker[2 * body] = 1.0;
        }
        walker[14] = 1.25;
        assert!(scene_from_obs("rs/control_suite/walker_walk", &walker).is_some());
        assert!(scene_from_obs("rs/control_suite/walker_run", &walker).is_some());
        assert!(scene_from_obs("rs/control_suite/walker_stand", &walker).is_some());
        assert!(scene_from_obs("rs/physics/inverted_pendulum", &[0.0; 4]).is_some());
        let idp = [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(scene_from_obs("rs/physics/inverted_double_pendulum", &idp).is_some());
        assert!(scene_from_obs("InvertedDoublePendulum-v4", &idp).is_some());
        assert!(scene_from_obs("rs/physics/swimmer", &[0.0; 8]).is_some());
        assert!(scene_from_obs("rs/control_suite/pendulum_swingup", &[1.0, 0.0, 0.0]).is_some());
        let acrobot = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        assert!(scene_from_obs("rs/control_suite/acrobot_swingup", &acrobot).is_some());
        assert!(scene_from_obs("rs/control_suite/acrobot_swingup_sparse", &acrobot).is_some());
        assert!(scene_from_obs("rs/control_suite/reacher_easy", &[0.0; 6]).is_some());
        assert!(scene_from_obs("rs/control_suite/reacher_hard", &[0.0; 6]).is_some());
        assert!(scene_from_obs("rs/control_suite/point_mass_easy", &[0.0; 4]).is_some());
        // The suite's point mass keeps its family and does not draw as the classic one.
        assert_ne!(
            scene_from_obs("rs/control_suite/point_mass_easy", &[0.1, 0.0, 0.0, 0.0]),
            scene_from_obs("rs/classic_control/point_mass", &[0.1, 0.0, 0.0, 0.0])
        );
        let finger = [0.0, 0.0, 0.0, 0.13, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(scene_from_obs("rs/control_suite/finger_spin", &finger).is_some());
        assert!(scene_from_obs("rs/control_suite/finger_spin", &finger[..8]).is_none());
        assert!(scene_from_obs("rs/control_suite/swimmer_swimmer6", &[0.0; 25]).is_some());
        assert!(scene_from_obs("rs/control_suite/swimmer_swimmer15", &[0.0; 61]).is_some());
        assert!(scene_from_obs("rs/control_suite/swimmer_swimmer6", &[0.0; 61]).is_none());
        let poles = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert!(scene_from_obs("rs/control_suite/cartpole_two_poles", &poles).is_some());
        let poles = [0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(scene_from_obs("rs/control_suite/cartpole_three_poles", &poles).is_some());
        assert!(scene_from_obs("rs/control_suite/hopper_stand", &[0.0; 15]).is_some());
        assert!(scene_from_obs("rs/control_suite/hopper_hop", &[0.0; 15]).is_some());
        // The suite's hopper keeps its family and does not draw as Gymnasium's.
        assert!(scene_from_obs("rs/physics/hopper", &[0.0; 15]).is_none());
    }

    #[test]
    fn scene_routes_the_masked_swarm_arcade_and_device_task_rows() {
        use gymnasium_core::Env;

        type Direct = fn(&[f32], Option<&[f64]>) -> Option<Scene>;
        fn first_observation<E: Env<TensorLike = super::super::Observation>>() -> Vec<f32>
        where
            E::Config: Default,
        {
            let mut env = E::new(E::Config::default()).expect("environment");
            env.reset()
                .expect("reset")
                .observation
                .iter()
                .copied()
                .collect()
        }
        let rows: [(&str, &str, Vec<f32>, Direct); 20] = [
            (
                "rs/board_games/four_in_a_row",
                "FourInARow-v0",
                first_observation::<crate::board_games::FourInARowEnv>(),
                crate::board_games::four_in_a_row::scene_from_observation,
            ),
            (
                "rs/board_games/reversi",
                "Reversi-v0",
                first_observation::<crate::board_games::ReversiEnv>(),
                crate::board_games::reversi::scene_from_observation,
            ),
            (
                "rs/combinatorial/tsp",
                "Tsp-v0",
                first_observation::<crate::combinatorial::TspEnv>(),
                crate::combinatorial::tsp::scene_from_observation,
            ),
            (
                "rs/combinatorial/knapsack",
                "Knapsack-v0",
                first_observation::<crate::combinatorial::KnapsackEnv>(),
                crate::combinatorial::knapsack::scene_from_observation,
            ),
            (
                "rs/board_games/block_tower",
                "BlockTower-v0",
                first_observation::<crate::board_games::BlockTowerEnv>(),
                crate::board_games::block_tower::scene_from_observation,
            ),
            (
                "rs/swarm/flocking",
                "Flocking-v0",
                first_observation::<crate::swarm::FlockingEnv>(),
                crate::swarm::flocking::scene_from_observation,
            ),
            (
                "rs/swarm/target_tracking",
                "TargetTracking-v0",
                first_observation::<crate::swarm::TargetTrackingEnv>(),
                crate::swarm::target_tracking::scene_from_observation,
            ),
            (
                "rs/arcade/volleyball",
                "Volleyball-v0",
                first_observation::<crate::arcade::VolleyballEnv>(),
                crate::arcade::volleyball::scene_from_observation,
            ),
            (
                "rs/arcade/air_hockey",
                "AirHockey-v0",
                first_observation::<crate::arcade::AirHockeyEnv>(),
                crate::arcade::air_hockey::scene_from_observation,
            ),
            (
                "rs/arcade/paddle_ball",
                "PaddleBall-v0",
                first_observation::<crate::arcade::PaddleBallEnv>(),
                crate::arcade::paddle_ball::scene_from_observation,
            ),
            (
                "rs/maze/beacon",
                "MazeBeacon-v0",
                first_observation::<crate::device_tasks::MazeBeaconEnv>(),
                crate::device_tasks::maze::beacon_scene_from_observation,
            ),
            (
                "rs/maze/keys",
                "MazeKeys-v0",
                first_observation::<crate::device_tasks::MazeKeysEnv>(),
                crate::device_tasks::maze::keys_scene_from_observation,
            ),
            (
                "rs/maze/recall",
                "MazeRecall-v0",
                first_observation::<crate::device_tasks::MazeRecallEnv>(),
                crate::device_tasks::maze::recall_scene_from_observation,
            ),
            (
                "rs/fields/wildfire",
                "Wildfire-v0",
                first_observation::<crate::device_tasks::WildfireEnv>(),
                crate::device_tasks::wildfire::scene_from_observation,
            ),
            (
                "rs/fields/cell_garden",
                "CellGarden-v0",
                first_observation::<crate::device_tasks::CellGardenEnv>(),
                crate::device_tasks::cell_garden::scene_from_observation,
            ),
            (
                "rs/fields/fluid_herding",
                "FluidHerding-v0",
                first_observation::<crate::device_tasks::FluidHerdingEnv>(),
                crate::device_tasks::fluid_herding::scene_from_observation,
            ),
            (
                "rs/fields/pattern_sculpting",
                "PatternSculpting-v0",
                first_observation::<crate::device_tasks::PatternSculptingEnv>(),
                crate::device_tasks::pattern_sculpting::scene_from_observation,
            ),
            (
                "rs/fields/echo_locate",
                "EchoLocate-v0",
                first_observation::<crate::device_tasks::EchoLocateEnv>(),
                crate::device_tasks::echo_locate::scene_from_observation,
            ),
            (
                "rs/swarm/shepherd",
                "Shepherd-v0",
                first_observation::<crate::device_tasks::ShepherdEnv>(),
                crate::device_tasks::shepherd::scene_from_observation,
            ),
            (
                "rs/meta/hidden_lander",
                "HiddenLander-v0",
                first_observation::<crate::device_tasks::HiddenLanderEnv>(),
                crate::device_tasks::hidden_lander::scene_from_observation,
            ),
        ];
        for (id, alias, observation, direct) in rows {
            let routed = scene_from_obs(id, &observation);
            assert!(routed.is_some(), "{id}");
            assert_eq!(routed, direct(&observation, None), "{id}");
            assert_eq!(scene_from_obs(alias, &observation), routed, "{alias}");
            assert!(
                scene_from_obs(id, &observation[1..]).is_none(),
                "{id} short"
            );
            assert!(
                scene_from_obs_with_params(id, &observation, &[]).is_none(),
                "{id} params"
            );
        }
    }

    #[test]
    fn scene_routes_cart_pole_swing_up() {
        let observation = [0.0, 0.0, -1.0, 0.0, 0.0];
        assert_eq!(
            scene_from_obs("rs/classic_control/cart_pole_swing_up", &observation),
            super::super::cart_pole_swing_up::scene_from_observation(&observation, None)
        );
        assert!(scene_from_obs("CartPoleSwingUp-v0", &observation).is_some());
        assert!(scene_from_obs("cart_pole_swing_up", &observation[..4]).is_none());
        assert!(scene_from_obs_with_params("cart_pole_swing_up", &observation, &[]).is_none());
    }

    #[cfg(feature = "rapier")]
    #[test]
    fn scene_routes_native_physics_ids_and_names() {
        let lander = [0.0, 5.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(
            scene_from_obs("rs/physics/lander", &lander),
            crate::physics::lander::scene_from_observation(&lander, None)
        );
        assert!(scene_from_obs("Lander-v0", &lander).is_some());
        assert!(scene_from_obs("lander", &lander[..8]).is_none());
        assert!(scene_from_obs_with_params("lander", &lander, &[]).is_none());

        assert_eq!(
            scene_from_obs("rs/physics/lander_continuous", &lander),
            crate::physics::lander::scene_from_observation(&lander, None)
        );
        assert!(scene_from_obs("LanderContinuous-v0", &lander).is_some());

        let reacher = [0.0; 14];
        assert_eq!(
            scene_from_obs("rs/physics/reacher", &reacher),
            crate::physics::reacher::scene_from_observation(&reacher, None)
        );
        assert!(scene_from_obs("Reacher-v0", &reacher).is_some());
        assert!(scene_from_obs("reacher", &reacher[..13]).is_none());

        let pusher = [0.0; 10];
        assert_eq!(
            scene_from_obs("rs/physics/pusher", &pusher),
            crate::physics::pusher::scene_from_observation(&pusher, None)
        );
        assert!(scene_from_obs("Pusher-v0", &pusher).is_some());
        assert!(scene_from_obs("pusher", &pusher[..9]).is_none());
        assert!(scene_from_obs_with_params("pusher", &pusher, &[0.0]).is_none());
    }

    #[test]
    fn scene_name_normalization_handles_version_suffixes_and_unknown_ids() {
        let obs = [0.0, 0.0, 0.0, 0.0];
        // Python-Gymnasium-style versioned ids must resolve like the bare name.
        assert!(scene_from_obs("CartPole-v1", &obs).is_some());
        assert!(scene_from_obs("CartPole-v0", &obs).is_some());
        // Registry path form (no version suffix) must still resolve.
        assert!(scene_from_obs("rs/classic_control/cart_pole", &obs).is_some());
        // A genuinely-unknown env id must still correctly return None.
        assert!(scene_from_obs("NotARealEnv-v1", &obs).is_none());
    }

    #[test]
    fn explicit_parameters_draw_the_world_they_describe() {
        let obs = [0.0, 0.0, 0.3, 0.0];
        let defaults = CartPoleParams::defaults();
        let published = scene_from_obs("cartpole", &obs).expect("default scene");
        assert_eq!(
            scene_from_obs_with_params("cartpole", &obs, &defaults.to_values()),
            Some(published.clone()),
            "the defaults draw the published scene"
        );
        let mut longer = defaults;
        longer.length *= 2.0;
        let retargeted = scene_from_obs_with_params("cartpole", &obs, &longer.to_values())
            .expect("retargeted scene");
        assert_eq!(
            retargeted,
            visual::cart_pole_scene(cart_pole_state(&obs).unwrap(), &longer)
        );
        assert_ne!(retargeted, published, "a longer pole is drawn longer");
        // Refused values and a short vector draw nothing, rather than the defaults.
        let mut refused = defaults.to_values();
        refused[IDX_LENGTH] = -1.0;
        assert!(scene_from_obs_with_params("cartpole", &obs, &refused).is_none());
        assert!(scene_from_obs_with_params("cartpole", &obs, &refused[1..]).is_none());
        // Flappy's pixel frame ignores the parameters but still refuses bad ones.
        let flappy = FlappyParams::defaults();
        let frame = visual::FlappyState::new(8.0, 0.0, 12.0, 8.0).pixels(&flappy);
        assert!(scene_from_obs_with_params("flappy", &frame, &flappy.to_values()).is_some());
        assert!(scene_from_obs_with_params("flappy", &frame, &[]).is_none());
    }
}
