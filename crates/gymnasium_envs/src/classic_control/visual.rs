//! The one owner of every classic-control environment's visual form, so scenes and glyph strips
//! cannot drift from the simulated geometry.
//!
//! Every function here takes a STATE and that environment's PARAMETERS, and every drawing range
//! is derived from the parameters rather than from a literal. Two consequences follow, and they
//! are the point of the module:
//!
//! - An environment's own `render()` passes its own parameters, so a picture of a retargeted
//!   environment shows the world being simulated.
//! - The stateless [`super::scene::scene_from_obs`] function, which takes a name and an
//!   observation and has no environment to ask, passes the SCHEMA DEFAULTS. At the defaults every
//!   function below reproduces the literals it replaced, coordinate for coordinate and primitive
//!   for primitive, so no existing picture moved.

use gymnasium_core::{Primitive, Scene};

use super::acrobot::AcrobotState;
use super::acrobot_params::AcrobotParams;
use super::cart_pole::CartPoleState;
use super::cart_pole_params::CartPoleParams;
use super::flappy_params::{
    BIRD_COLUMN, BIRD_HALF_EXTENT, FlappyParams, PIPE_HALF_WIDTH, WORLD_HEIGHT,
};
use super::mountain_car::MountainCarState;
use super::mountain_car_continuous::MountainCarContinuousState;
use super::mountain_car_continuous_params::MountainCarContinuousParams;
use super::mountain_car_params::MountainCarParams;
use super::pendulum::PendulumState;
use super::pendulum_params::PendulumParams;
use super::point_mass::PointMassState;
use super::point_mass_params::PointMassParams;

// Shared palette (straight RGBA).
pub(crate) const TRACK_GREY: [u8; 4] = [120, 120, 120, 255];
pub(crate) const HILL_GREY: [u8; 4] = [90, 90, 90, 255];
pub(crate) const BODY_BLUE: [u8; 4] = [70, 130, 220, 255];
pub(crate) const ACCENT_ORANGE: [u8; 4] = [230, 140, 40, 255];
pub(crate) const GOAL_GREEN: [u8; 4] = [60, 190, 80, 255];
pub(crate) const PIVOT_DARK: [u8; 4] = [50, 50, 50, 255];

/// Strip widths for the environments that already published one.
///
/// CartPole and MountainCar strips keep their own widths and background characters because
/// they are byte-stable published output.
const CART_POLE_STRIP_WIDTH: usize = 33;
/// See [`CART_POLE_STRIP_WIDTH`].
const MOUNTAIN_CAR_STRIP_WIDTH: usize = 41;
/// Width for the strips this module introduces.
const STRIP_WIDTH: usize = 33;

/// The fraction of the normalized frame a drawn body may span.
///
/// Drawing lengths are derived from physical lengths, and a physical length has no upper bound
/// worth respecting in a picture, so every derived length is scaled to fit this and then clamped.
const FRAME_SPAN: f32 = 0.9;

/// Place a value from `[low, high]` at a character index in a strip of `STRIP_WIDTH`.
fn strip_index(value: f64, low: f64, high: f64, width: usize) -> usize {
    if high <= low || width < 2 {
        return 0;
    }
    let normalized = ((value - low) / (high - low)).clamp(0.0, 1.0);
    (normalized * (width - 1) as f64).round() as usize
}

/// A strip of `background` with `marker` at the position `value` occupies in `[low, high]`.
fn marker_strip(
    value: f64,
    low: f64,
    high: f64,
    marker: char,
    background: char,
    width: usize,
) -> String {
    let index = strip_index(value, low, high, width);
    let mut strip = String::with_capacity(width);
    for position in 0..width {
        strip.push(if position == index {
            marker
        } else {
            background
        });
    }
    strip
}

/// A strip carrying two markers, with `first` winning when they collide.
fn two_marker_strip(
    first: (f64, char),
    second: (f64, char),
    low: f64,
    high: f64,
    background: char,
    width: usize,
) -> String {
    let first_index = strip_index(first.0, low, high, width);
    let second_index = strip_index(second.0, low, high, width);
    let mut strip = String::with_capacity(width);
    for position in 0..width {
        strip.push(if position == first_index {
            first.1
        } else if position == second_index {
            second.1
        } else {
            background
        });
    }
    strip
}

/// A one-marker strip of the shared [`STRIP_WIDTH`] on a `.` background, for the host-only
/// continuous-control rows whose text frames are new.
pub(crate) fn position_strip(value: f64, low: f64, high: f64, marker: char) -> String {
    marker_strip(value, low, high, marker, '.', STRIP_WIDTH)
}

/// A strip with a body marker and a target `G`, the body winning a collision, for the host-only
/// continuous-control rows whose text frames are new.
pub(crate) fn target_strip(value: f64, target: f64, low: f64, high: f64, marker: char) -> String {
    two_marker_strip((value, marker), (target, 'G'), low, high, '.', STRIP_WIDTH)
}

// --- CartPole -----------------------------------------------------------------------------

/// The cart's position on its track, as a text strip.
pub(super) fn cart_pole_strip(state: CartPoleState, params: &CartPoleParams) -> String {
    marker_strip(
        state.x,
        -params.x_threshold,
        params.x_threshold,
        'C',
        '-',
        CART_POLE_STRIP_WIDTH,
    )
}

/// CartPole as a scene: a track, the cart, and the pole leaning at `theta` (0 is up).
pub(super) fn cart_pole_scene(state: CartPoleState, params: &CartPoleParams) -> Scene {
    let theta = state.theta as f32;
    // The termination threshold is what "the edge of the picture" means for this environment.
    let cart_x = (state.x as f32 / params.x_threshold as f32).clamp(-1.0, 1.0);
    let cart_y = -0.1_f32;
    let cart_w = 0.24_f32;
    let cart_h = 0.14_f32;

    let pivot_x = cart_x;
    let pivot_y = cart_y + cart_h / 2.0;
    // The pole is drawn at its physical half-length, which is what the observation encodes.
    let pole_len = (params.length as f32).clamp(0.02, FRAME_SPAN);
    let tip_x = pivot_x + pole_len * theta.sin();
    let tip_y = pivot_y + pole_len * theta.cos();

    Scene {
        primitives: vec![
            Primitive::Line {
                x1: -1.0,
                y1: cart_y,
                x2: 1.0,
                y2: cart_y,
                width: 0.01,
                color: TRACK_GREY,
            },
            Primitive::Rect {
                x: cart_x,
                y: cart_y,
                width: cart_w,
                height: cart_h,
                color: BODY_BLUE,
            },
            Primitive::Line {
                x1: pivot_x,
                y1: pivot_y,
                x2: tip_x,
                y2: tip_y,
                width: 0.03,
                color: ACCENT_ORANGE,
            },
        ],
        aspect_ratio: 2.0,
    }
}

// --- Pendulum -----------------------------------------------------------------------------

/// The bob's horizontal position, as a text strip. `theta` is measured from upright, so the
/// strip reads as the shadow the rod casts on the floor, on the same side as the scene's bob.
pub(super) fn pendulum_strip(state: PendulumState) -> String {
    marker_strip(-state.theta.sin(), -1.0, 1.0, 'O', '.', STRIP_WIDTH)
}

/// Pendulum as a scene: a pivot at the origin and a bob at the rod tip.
pub(super) fn pendulum_scene(state: PendulumState, params: &PendulumParams) -> Scene {
    let theta = state.theta as f32;
    // The rod is drawn at 0.85 of the frame at the default length, and in proportion to the
    // physical length away from it, so a longer rod visibly reaches further.
    let len = (0.85 * (params.length / super::pendulum_params::DEFAULT_LENGTH) as f32)
        .clamp(0.02, FRAME_SPAN + 0.05);
    // Gymnasium draws the rod rotated by `theta` counterclockwise from upright, so a positive
    // angle puts the bob on the left.
    let tip_x = -theta.sin() * len;
    let tip_y = theta.cos() * len;

    Scene {
        primitives: vec![
            Primitive::Line {
                x1: 0.0,
                y1: 0.0,
                x2: tip_x,
                y2: tip_y,
                width: 0.04,
                color: ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.05,
                color: PIVOT_DARK,
            },
            Primitive::Circle {
                x: tip_x,
                y: tip_y,
                radius: 0.1,
                color: BODY_BLUE,
            },
        ],
        aspect_ratio: 1.0,
    }
}

// --- MountainCar and MountainCarContinuous --------------------------------------------------

/// The car's position on the hill with the goal marked, as a text strip.
pub(super) fn mountain_car_strip(
    position: f64,
    goal_position: f64,
    min_position: f64,
    max_position: f64,
) -> String {
    two_marker_strip(
        (position, 'C'),
        (goal_position, 'G'),
        min_position,
        max_position,
        '-',
        MOUNTAIN_CAR_STRIP_WIDTH,
    )
}

/// The shared hill scene. Both mountain-car environments draw the same picture; only the goal
/// position and the reachable range differ, and both come from the caller's parameters.
fn mountain_scene(
    position: f64,
    goal_position: f64,
    min_position: f64,
    max_position: f64,
) -> Scene {
    const SAMPLES: usize = 40;

    let (min_position, max_position) = (min_position as f32, max_position as f32);
    let span = (max_position - min_position).max(f32::EPSILON);
    let norm_x = |pos: f32| (2.0 * (pos - min_position) / span - 1.0).clamp(-1.0, 1.0);
    let hill_y = |pos: f32| ((3.0 * pos).sin() * 0.6).clamp(-1.0, 1.0);

    let mut points: Vec<(f32, f32)> = Vec::with_capacity(SAMPLES + 3);
    for index in 0..=SAMPLES {
        let t = index as f32 / SAMPLES as f32;
        let pos = min_position + t * span;
        points.push((norm_x(pos), hill_y(pos)));
    }
    points.push((1.0, -1.0));
    points.push((-1.0, -1.0));

    let car_x = norm_x(position as f32);
    let car_y = hill_y(position as f32) + 0.07;
    let goal_x = norm_x(goal_position as f32);
    let goal_y = hill_y(goal_position as f32);

    Scene {
        primitives: vec![
            Primitive::Polygon {
                points,
                color: HILL_GREY,
            },
            Primitive::Line {
                x1: goal_x,
                y1: goal_y,
                x2: goal_x,
                y2: goal_y + 0.3,
                width: 0.02,
                color: GOAL_GREEN,
            },
            Primitive::Rect {
                x: car_x,
                y: car_y,
                width: 0.14,
                height: 0.09,
                color: BODY_BLUE,
            },
        ],
        aspect_ratio: 1.5,
    }
}

/// MountainCar as a scene.
pub(super) fn mountain_car_scene(state: MountainCarState, params: &MountainCarParams) -> Scene {
    mountain_scene(
        state.position,
        params.goal_position,
        params.min_position,
        params.max_position,
    )
}

/// MountainCarContinuous as a scene.
pub(super) fn mountain_car_continuous_scene(
    state: MountainCarContinuousState,
    params: &MountainCarContinuousParams,
) -> Scene {
    mountain_scene(
        state.position,
        params.goal_position,
        params.min_position,
        params.max_position,
    )
}

// --- PointMass ------------------------------------------------------------------------------

/// The point mass's horizontal position in its arena with the goal marked, as a text strip.
///
/// The arena is two-dimensional and a strip is not, so this shows the x axis only; the labelled
/// first line carries both coordinates.
pub(super) fn point_mass_strip(state: PointMassState, params: &PointMassParams) -> String {
    two_marker_strip(
        (state.x, 'o'),
        (0.0, 'G'),
        -params.arena_bound,
        params.arena_bound,
        '.',
        STRIP_WIDTH,
    )
}

/// PointMass as a scene: the arena border, the goal at the origin, the body, and a short line
/// showing the direction of travel.
pub(super) fn point_mass_scene(state: PointMassState, params: &PointMassParams) -> Scene {
    let arena = params.arena_bound as f32;
    let norm = |value: f32| (value / arena).clamp(-1.0, 1.0);
    let body_x = norm(state.x as f32);
    let body_y = norm(state.y as f32);
    // The indicator is at most ~0.2 long, because the environment clamps each velocity
    // component to the speed limit this reads.
    let vel_scale = 0.2 / params.max_speed as f32;
    let tip_x = (body_x + state.vx as f32 * vel_scale).clamp(-1.0, 1.0);
    let tip_y = (body_y + state.vy as f32 * vel_scale).clamp(-1.0, 1.0);

    let border = [
        (-1.0, -1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0, 1.0),
        (-1.0, 1.0, -1.0, -1.0),
    ];
    // The four border lines, then the goal, the velocity line, and the body.
    let mut primitives = Vec::with_capacity(border.len() + 3);
    primitives.extend(border.map(|(x1, y1, x2, y2)| Primitive::Line {
        x1,
        y1,
        x2,
        y2,
        width: 0.01,
        color: TRACK_GREY,
    }));
    primitives.extend([
        Primitive::Circle {
            x: 0.0,
            y: 0.0,
            radius: 0.06,
            color: GOAL_GREEN,
        },
        Primitive::Line {
            x1: body_x,
            y1: body_y,
            x2: tip_x,
            y2: tip_y,
            width: 0.02,
            color: ACCENT_ORANGE,
        },
        Primitive::Circle {
            x: body_x,
            y: body_y,
            radius: 0.08,
            color: BODY_BLUE,
        },
    ]);

    Scene {
        primitives,
        aspect_ratio: 1.0,
    }
}

// --- Acrobot --------------------------------------------------------------------------------

/// The height of the end effector above the pivot, as a text strip.
///
/// This is the quantity the termination rule reads, so the strip shows progress toward the goal
/// rather than an angle nobody can read at a glance.
pub(super) fn acrobot_strip(state: AcrobotState, params: &AcrobotParams) -> String {
    let (length_1, length_2) = acrobot_link_lengths(params);
    let reach = length_1 + length_2;
    let height = -length_1 * state.theta1.cos() - length_2 * (state.theta1 + state.theta2).cos();
    marker_strip(height, -reach, reach, 'E', '.', STRIP_WIDTH)
}

/// The two drawn link lengths.
///
/// The "book" formulation this environment implements uses link 2's centre-of-mass position but
/// never its length, so the schema has no `link_length_2` to read. Taking twice the
/// centre-of-mass position recovers the length of a uniform link, which is what the reference
/// picture draws and what the defaults describe: `2 * 0.5 == 1.0`, matching `link_length_1`.
fn acrobot_link_lengths(params: &AcrobotParams) -> (f64, f64) {
    (params.link_length_1, 2.0 * params.link_com_pos_2)
}

/// Acrobot as a scene: two links from a pivot, hanging DOWN at `theta1 = 0`.
pub(super) fn acrobot_scene(state: AcrobotState, params: &AcrobotParams) -> Scene {
    let theta1 = state.theta1 as f32;
    let sum = (state.theta1 + state.theta2) as f32;
    // Both links are scaled together so the fully extended arm spans the frame, which keeps the
    // picture readable for any link lengths while preserving their proportions.
    let (length_1, length_2) = acrobot_link_lengths(params);
    let reach = (length_1 + length_2) as f32;
    let scale = if reach > f32::EPSILON {
        FRAME_SPAN / reach
    } else {
        0.0
    };
    let len_1 = length_1 as f32 * scale;
    let len_2 = length_2 as f32 * scale;

    let joint_x = len_1 * theta1.sin();
    let joint_y = -len_1 * theta1.cos();
    let end_x = joint_x + len_2 * sum.sin();
    let end_y = joint_y - len_2 * sum.cos();

    Scene {
        primitives: vec![
            Primitive::Circle {
                x: 0.0,
                y: 0.0,
                radius: 0.05,
                color: PIVOT_DARK,
            },
            Primitive::Line {
                x1: 0.0,
                y1: 0.0,
                x2: joint_x,
                y2: joint_y,
                width: 0.04,
                color: ACCENT_ORANGE,
            },
            Primitive::Circle {
                x: joint_x,
                y: joint_y,
                radius: 0.05,
                color: PIVOT_DARK,
            },
            Primitive::Line {
                x1: joint_x,
                y1: joint_y,
                x2: end_x,
                y2: end_y,
                width: 0.04,
                color: BODY_BLUE,
            },
            Primitive::Circle {
                x: end_x,
                y: end_y,
                radius: 0.07,
                color: ACCENT_ORANGE,
            },
        ],
        aspect_ratio: 1.0,
    }
}

// --- Flappy -------------------------------------------------------------------------------

pub(super) use super::flappy::FlappyState;

/// Map a Flappy world coordinate in `[0, WORLD_HEIGHT]` into the normalized `[-1, 1]` frame.
///
/// Flappy's world rows grow downward (row 0 is the top of the rendered frame) while the scene
/// convention is `+y` up, so the row mapping is flipped and the column mapping is not.
fn flappy_axis(value: f64, flip: bool) -> f32 {
    let normalized = (value / WORLD_HEIGHT).clamp(0.0, 1.0) * 2.0 - 1.0;
    if flip {
        -(normalized as f32)
    } else {
        normalized as f32
    }
}

/// Flappy as a scene: the two pipe columns, the gap between them, and the bird in its fixed
/// column.
///
/// The gap half-height and the pipe geometry come from the same owner the render kernel reads,
/// so a lane flying through a widened gap is drawn with the gap it is actually flying through.
pub(super) fn flappy_scene(state: FlappyState, params: &FlappyParams) -> Scene {
    let pipe_left = flappy_axis(state.pipe_x - PIPE_HALF_WIDTH, false);
    let pipe_right = flappy_axis(state.pipe_x + PIPE_HALF_WIDTH, false);
    let pipe_width = (pipe_right - pipe_left).abs().max(0.02);
    let pipe_center_x = f32::midpoint(pipe_left, pipe_right);

    let gap_top = state.gap_y - params.gap_half_height;
    let gap_bottom = state.gap_y + params.gap_half_height;
    // Each pipe is the frame span above the gap and below it; a rect is centered on its midpoint,
    // which is what keeps this drawing correct when the gap is off-center.
    let upper_height = (flappy_axis(0.0, true) - flappy_axis(gap_top, true)).abs();
    let upper_center = f32::midpoint(flappy_axis(0.0, true), flappy_axis(gap_top, true));
    let lower_height = (flappy_axis(gap_bottom, true) - flappy_axis(WORLD_HEIGHT, true)).abs();
    let lower_center = f32::midpoint(
        flappy_axis(gap_bottom, true),
        flappy_axis(WORLD_HEIGHT, true),
    );

    // The floor, at most the two pipes, and the bird.
    let mut primitives = Vec::with_capacity(4);
    primitives.push(Primitive::Line {
        x1: -1.0,
        y1: flappy_axis(WORLD_HEIGHT, true),
        x2: 1.0,
        y2: flappy_axis(WORLD_HEIGHT, true),
        width: 0.01,
        color: TRACK_GREY,
    });
    // The render kernel draws a pipe column wherever `|col - pipe_x| < PIPE_HALF_WIDTH`, so a
    // pipe entering at the respawn column is already partly visible and a pipe leaving on the
    // left is still partly visible. The scene draws it under exactly that condition — its band
    // overlapping the frame — so the two views agree at the moment a pipe respawns.
    let band_overlaps_frame =
        state.pipe_x + PIPE_HALF_WIDTH > 0.0 && state.pipe_x - PIPE_HALF_WIDTH < WORLD_HEIGHT;
    if band_overlaps_frame {
        primitives.push(Primitive::Rect {
            x: pipe_center_x,
            y: upper_center,
            width: pipe_width,
            height: upper_height,
            color: GOAL_GREEN,
        });
        primitives.push(Primitive::Rect {
            x: pipe_center_x,
            y: lower_center,
            width: pipe_width,
            height: lower_height,
            color: GOAL_GREEN,
        });
    }
    primitives.push(Primitive::Circle {
        x: flappy_axis(BIRD_COLUMN, false),
        y: flappy_axis(state.bird_y, true),
        // The kernel paints the bird wherever both axes are within `BIRD_HALF_EXTENT` of it, so
        // the circle is drawn at that same half-extent in normalized units rather than at a
        // literal chosen to look right.
        radius: (BIRD_HALF_EXTENT / WORLD_HEIGHT * 2.0) as f32,
        color: ACCENT_ORANGE,
    });

    Scene {
        primitives,
        // The world is a square frame, and the render kernel draws it as one.
        aspect_ratio: 1.0,
    }
}

/// Edge of Flappy's square observation frame, in pixels; one pixel per world unit.
const FLAPPY_FRAME: usize = WORLD_HEIGHT as usize;

/// Flappy's observation frame drawn as itself: one square per lit pixel over the floor line.
///
/// The frame cannot be decoded back into a [`FlappyState`] faithfully. Bird and pipe pixels share
/// one value and overlap whenever the pipe passes the bird's column, positions are quantized to
/// whole pixels, a bird outside the frame leaves no pixels, and velocity is absent. So this draws
/// exactly the pixels the policy saw rather than a reconstruction that would guess. Each square is
/// centred on the integer world coordinate the render kernel samples for that pixel, so the
/// squares cover the span [`flappy_scene`] draws for the same bird and pipe, to within the pixel
/// quantization. It is the one function here drawn from an observation rather than a state, so
/// it has no parameters to honour: the frame already carries them. Returns `None` unless `frame`
/// holds exactly one row-major `16 x 16` frame.
pub(super) fn flappy_frame_scene(frame: &[f32]) -> Option<Scene> {
    if frame.len() != FLAPPY_FRAME * FLAPPY_FRAME {
        return None;
    }
    let pixel = (2.0 / WORLD_HEIGHT) as f32;
    let centre = |index: usize| (index as f64 / WORLD_HEIGHT * 2.0 - 1.0) as f32;
    // The same lit test the host text renderer applies to this frame.
    let lit = |value: f32| value > 0.0;
    // The floor and one square per lit pixel.
    let mut primitives = Vec::with_capacity(1 + frame.iter().filter(|&&value| lit(value)).count());
    primitives.push(Primitive::Line {
        x1: -1.0,
        y1: flappy_axis(WORLD_HEIGHT, true),
        x2: 1.0,
        y2: flappy_axis(WORLD_HEIGHT, true),
        width: 0.01,
        color: TRACK_GREY,
    });
    for (row, line) in frame.as_chunks::<FLAPPY_FRAME>().0.iter().enumerate() {
        for (col, &value) in line.iter().enumerate() {
            if lit(value) {
                primitives.push(Primitive::Rect {
                    x: centre(col),
                    // Rows grow downward in the frame and `+y` is up in the scene.
                    y: -centre(row),
                    width: pixel,
                    height: pixel,
                    color: BODY_BLUE,
                });
            }
        }
    }
    Some(Scene {
        primitives,
        aspect_ratio: 1.0,
    })
}
