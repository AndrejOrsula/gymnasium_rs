//! UI-agnostic drawable scenes for the classic-control environments.
//!
//! [`scene_from_obs`] turns an environment's name plus a live observation vector into a
//! [`gymnasium_core::Scene`] of normalized 2D [`gymnasium_core::Primitive`]s that any
//! frontend (e.g. an egui web app) can
//! paint without knowing anything about the physics. The renderer is stateless: it only
//! needs the observation, because every classic-control env's observation layout is
//! state-sufficient for drawing (the angle envs trig-encode their angles, which we recover
//! via `atan2`).
//!
//! Coordinate convention: normalized space with x,y ∈ [-1, 1], origin at the center, +y up.
//! Colors are straight RGBA bytes.

use gymnasium_core::{Primitive, Scene};

// Shared palette (straight RGBA).
const TRACK_GREY: [u8; 4] = [120, 120, 120, 255];
const HILL_GREY: [u8; 4] = [90, 90, 90, 255];
const BODY_BLUE: [u8; 4] = [70, 130, 220, 255];
const ACCENT_ORANGE: [u8; 4] = [230, 140, 40, 255];
const GOAL_GREEN: [u8; 4] = [60, 190, 80, 255];
const PIVOT_DARK: [u8; 4] = [50, 50, 50, 255];

// --- CartPole geometry ---
// obs = [x, x_dot, theta, theta_dot]; theta measured from vertical (0 = up), the pole tip
// sits at pivot + LENGTH*(sin theta, cos theta) matching the env's state->obs encoding.
const CART_POLE_X_THRESHOLD: f32 = 2.4; // X_THRESHOLD in cart_pole.rs
const CART_POLE_LENGTH: f32 = 0.5; // LENGTH (half pole length) in cart_pole.rs

// --- MountainCar geometry ---
// obs = [position, velocity]; hill height y = sin(3*position) over position ∈ [-1.2, 0.6].
const MC_MIN_POSITION: f32 = -1.2; // MIN_POSITION
const MC_MAX_POSITION: f32 = 0.6; // MAX_POSITION
const MC_GOAL_POSITION: f32 = 0.5; // GOAL_POSITION (discrete mountain_car)
const MC_CONTINUOUS_GOAL_POSITION: f32 = 0.45; // GOAL_POSITION (mountain_car_continuous)

// --- Pendulum / Acrobot link lengths (normalized drawing lengths) ---
const PENDULUM_ROD_LEN: f32 = 0.85;
const ACROBOT_LINK_LEN: f32 = 0.45; // two links of equal length fill roughly [-1, 1]

// --- PointMass geometry ---
// obs = [x, y, vx, vy]; the arena is [-3, 3]^2 (ARENA_BOUND in point_mass.rs), mapped onto the
// normalized [-1, 1]^2 square. Velocities are clamped per component to ±5 (MAX_SPEED).
const POINT_MASS_ARENA: f32 = 3.0;
const POINT_MASS_MAX_SPEED: f32 = 5.0;

/// Build a drawable [`Scene`] from an environment's NAME and its current observation vector —
/// the stateless renderer the web frontend calls with a live training observation. Returns
/// `None` for an unknown env or a wrong-length obs. Obs layouts are state-sufficient for all
/// classic-control envs.
#[must_use]
pub fn scene_from_obs(env: &str, obs: &[f32]) -> Option<Scene> {
    match normalize_name(env).as_str() {
        "cartpole" => cart_pole_scene(obs),
        "pendulum" => pendulum_scene(obs),
        "mountaincar" => mountain_car_scene(obs, MC_GOAL_POSITION),
        "mountaincarcontinuous" => mountain_car_scene(obs, MC_CONTINUOUS_GOAL_POSITION),
        "acrobot" => acrobot_scene(obs),
        "pointmass" => point_mass_scene(obs),
        _ => None,
    }
}

/// Fold an env name or id into a bare lowercase key: strips any registry path prefix
/// (`rs/classic_control/mountain_car` -> `mountain_car`), a trailing Gymnasium-style version
/// suffix (`CartPole-v1` -> `CartPole`), and any `_`/`-`/space separators
/// (`mountain_car` -> `mountaincar`) so short names, registry ids, and Python-Gymnasium-style
/// versioned ids all match.
fn normalize_name(env: &str) -> String {
    let tail = env.rsplit('/').next().unwrap_or(env);
    let tail = strip_version_suffix(tail);
    tail.chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// Strip a trailing `-v<digits>` or `_v<digits>` version suffix (e.g. `-v0`, `-v1`, `_v2`) if
/// present, leaving the rest of the string untouched. Mirrors the version-suffix shape checked
/// by `looks_like_version_suffix` in `gymnasium_core::registration`, adapted for a bare
/// `<name>-v<n>` id instead of a `/`-separated path segment.
fn strip_version_suffix(name: &str) -> &str {
    for sep in ['-', '_'] {
        if let Some((head, number)) = name.rsplit_once(sep) {
            if number.starts_with('v')
                && number.len() > 1
                && number[1..].chars().all(|c| c.is_ascii_digit())
            {
                return head;
            }
        }
    }
    name
}

fn cart_pole_scene(obs: &[f32]) -> Option<Scene> {
    let [x, _x_dot, theta, _theta_dot] = <[f32; 4]>::try_from(obs).ok()?;

    // Normalize cart x into [-1, 1] via the termination threshold.
    let cart_x = (x / CART_POLE_X_THRESHOLD).clamp(-1.0, 1.0);
    let cart_y = -0.1_f32; // cart sits just below center on the track
    let cart_w = 0.24_f32;
    let cart_h = 0.14_f32;

    // Pole: pivot at the top of the cart, tip at angle theta (0 = up). The env encodes the
    // pole tip via (sin theta, cos theta), so we mirror that exactly.
    let pivot_x = cart_x;
    let pivot_y = cart_y + cart_h / 2.0;
    let pole_len = CART_POLE_LENGTH; // ~0.5 in normalized space reads as a visible pole
    let tip_x = pivot_x + pole_len * theta.sin();
    let tip_y = pivot_y + pole_len * theta.cos();

    let primitives = vec![
        // Track line across the full width at cart height.
        Primitive::Line {
            x1: -1.0,
            y1: cart_y,
            x2: 1.0,
            y2: cart_y,
            width: 0.01,
            color: TRACK_GREY,
        },
        // Cart body.
        Primitive::Rect {
            x: cart_x,
            y: cart_y,
            width: cart_w,
            height: cart_h,
            color: BODY_BLUE,
        },
        // Pole.
        Primitive::Line {
            x1: pivot_x,
            y1: pivot_y,
            x2: tip_x,
            y2: tip_y,
            width: 0.03,
            color: ACCENT_ORANGE,
        },
    ];

    Some(Scene {
        primitives,
        aspect_ratio: 2.0,
    })
}

fn pendulum_scene(obs: &[f32]) -> Option<Scene> {
    let [cos_theta, sin_theta, _thetadot] = <[f32; 3]>::try_from(obs).ok()?;

    // theta = atan2(sin, cos); theta = 0 is UP (obs cos component is the upright axis). The
    // env encodes the rod tip via (sin theta, cos theta), so the +y-up tip is (sin, cos)*len.
    let len = PENDULUM_ROD_LEN;
    let tip_x = sin_theta * len;
    let tip_y = cos_theta * len;

    let primitives = vec![
        // Rod from the pivot at origin to the bob.
        Primitive::Line {
            x1: 0.0,
            y1: 0.0,
            x2: tip_x,
            y2: tip_y,
            width: 0.04,
            color: ACCENT_ORANGE,
        },
        // Pivot at origin.
        Primitive::Circle {
            x: 0.0,
            y: 0.0,
            radius: 0.05,
            color: PIVOT_DARK,
        },
        // Bob at the tip.
        Primitive::Circle {
            x: tip_x,
            y: tip_y,
            radius: 0.1,
            color: BODY_BLUE,
        },
    ];

    Some(Scene {
        primitives,
        aspect_ratio: 1.0,
    })
}

fn mountain_car_scene(obs: &[f32], goal_position: f32) -> Option<Scene> {
    let [position, _velocity] = <[f32; 2]>::try_from(obs).ok()?;

    // Map physical position ∈ [-1.2, 0.6] onto normalized x ∈ [-1, 1].
    let norm_x = |pos: f32| {
        (2.0 * (pos - MC_MIN_POSITION) / (MC_MAX_POSITION - MC_MIN_POSITION) - 1.0).clamp(-1.0, 1.0)
    };
    // Hill height y = sin(3*pos); sin ∈ [-1, 1] already, scale down to leave headroom.
    let hill_y = |pos: f32| ((3.0 * pos).sin() * 0.6).clamp(-1.0, 1.0);

    // Sample the hill as a filled polygon (top curve, then closed along the bottom edge).
    const SAMPLES: usize = 40;
    let mut points: Vec<(f32, f32)> = Vec::with_capacity(SAMPLES + 3);
    for i in 0..=SAMPLES {
        let t = i as f32 / SAMPLES as f32;
        let pos = MC_MIN_POSITION + t * (MC_MAX_POSITION - MC_MIN_POSITION);
        points.push((norm_x(pos), hill_y(pos)));
    }
    // Close the polygon along the bottom.
    points.push((1.0, -1.0));
    points.push((-1.0, -1.0));

    // Car sits on the hill at its position.
    let car_x = norm_x(position);
    let car_y = hill_y(position) + 0.07; // slightly above the surface
    let goal_x = norm_x(goal_position);
    let goal_y = hill_y(goal_position);

    let primitives = vec![
        // Hill surface.
        Primitive::Polygon {
            points,
            color: HILL_GREY,
        },
        // Goal flag marker.
        Primitive::Line {
            x1: goal_x,
            y1: goal_y,
            x2: goal_x,
            y2: goal_y + 0.3,
            width: 0.02,
            color: GOAL_GREEN,
        },
        // Car body.
        Primitive::Rect {
            x: car_x,
            y: car_y,
            width: 0.14,
            height: 0.09,
            color: BODY_BLUE,
        },
    ];

    Some(Scene {
        primitives,
        aspect_ratio: 1.5,
    })
}

fn point_mass_scene(obs: &[f32]) -> Option<Scene> {
    let [x, y, vx, vy] = <[f32; 4]>::try_from(obs).ok()?;

    // Map the physical [-3, 3]^2 arena onto normalized [-1, 1]^2.
    let norm = |v: f32| (v / POINT_MASS_ARENA).clamp(-1.0, 1.0);
    let body_x = norm(x);
    let body_y = norm(y);
    // Velocity indicator: a short line in the direction of travel, at most ~0.2 long
    // (velocity components are clamped to ±POINT_MASS_MAX_SPEED in the env).
    let vel_scale = 0.2 / POINT_MASS_MAX_SPEED;
    let tip_x = (body_x + vx * vel_scale).clamp(-1.0, 1.0);
    let tip_y = (body_y + vy * vel_scale).clamp(-1.0, 1.0);

    // Arena border: four lines around the normalized [-1, 1]^2 square.
    let border = [
        (-1.0, -1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0, 1.0),
        (-1.0, 1.0, -1.0, -1.0),
    ];
    let mut primitives: Vec<Primitive> = border
        .into_iter()
        .map(|(x1, y1, x2, y2)| Primitive::Line {
            x1,
            y1,
            x2,
            y2,
            width: 0.01,
            color: TRACK_GREY,
        })
        .collect();
    primitives.extend([
        // Goal marker at the origin.
        Primitive::Circle {
            x: 0.0,
            y: 0.0,
            radius: 0.06,
            color: GOAL_GREEN,
        },
        // Velocity indicator.
        Primitive::Line {
            x1: body_x,
            y1: body_y,
            x2: tip_x,
            y2: tip_y,
            width: 0.02,
            color: ACCENT_ORANGE,
        },
        // Point-mass body.
        Primitive::Circle {
            x: body_x,
            y: body_y,
            radius: 0.08,
            color: BODY_BLUE,
        },
    ]);

    Some(Scene {
        primitives,
        aspect_ratio: 1.0,
    })
}

fn acrobot_scene(obs: &[f32]) -> Option<Scene> {
    let [cos1, sin1, cos2, sin2, _dt1, _dt2] = <[f32; 6]>::try_from(obs).ok()?;

    // Recover the two joint angles. Gymnasium's Acrobot hangs DOWN at theta1 = 0 (the
    // termination check `-cos(theta1) - cos(theta1+theta2) > 1` treats down as the low
    // state), so the vertical component of a link at angle theta is -cos(theta) with the
    // horizontal component sin(theta).
    let theta1 = sin1.atan2(cos1);
    let theta2 = sin2.atan2(cos2);
    let l = ACROBOT_LINK_LEN;

    // Link 1 from the pivot at origin.
    let j_x = l * theta1.sin();
    let j_y = -l * theta1.cos();
    // Link 2 from the joint at combined angle theta1 + theta2.
    let sum = theta1 + theta2;
    let e_x = j_x + l * sum.sin();
    let e_y = j_y - l * sum.cos();

    let primitives = vec![
        // Pivot at origin.
        Primitive::Circle {
            x: 0.0,
            y: 0.0,
            radius: 0.05,
            color: PIVOT_DARK,
        },
        // Link 1.
        Primitive::Line {
            x1: 0.0,
            y1: 0.0,
            x2: j_x,
            y2: j_y,
            width: 0.04,
            color: ACCENT_ORANGE,
        },
        // Joint circle.
        Primitive::Circle {
            x: j_x,
            y: j_y,
            radius: 0.05,
            color: PIVOT_DARK,
        },
        // Link 2.
        Primitive::Line {
            x1: j_x,
            y1: j_y,
            x2: e_x,
            y2: e_y,
            width: 0.04,
            color: BODY_BLUE,
        },
        // End effector.
        Primitive::Circle {
            x: e_x,
            y: e_y,
            radius: 0.07,
            color: ACCENT_ORANGE,
        },
    ];

    Some(Scene {
        primitives,
        aspect_ratio: 1.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn unknown_env_and_wrong_length_return_none() {
        assert!(scene_from_obs("nonsense", &[]).is_none());
        // Wrong-length obs for a known env.
        assert!(scene_from_obs("cartpole", &[0.0, 0.0]).is_none());
        assert!(scene_from_obs("pendulum", &[0.0, 0.0]).is_none());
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
}
