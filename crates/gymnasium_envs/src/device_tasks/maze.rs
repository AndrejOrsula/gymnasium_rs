//! First-person navigation of a procedural maze, observed through a raycast `[3, 32, 32]` image.
//!
//! The maze is an 8 × 8-cell binary-tree maze on a 17 × 17 tile map, computed from the episode
//! key on demand: each cell (other than those on the top row and right column) opens its east or
//! north wall by one hash bit, the top row opens east and the right column north. That gives a
//! perfect maze (exactly one path between any two cells) without storing a map, so every
//! wall query is a few integer operations and a hash, which is what a ray-per-column render
//! kernel needs. The agent has a continuous pose in tile units and three actions: move forward,
//! turn left and turn right. Moves slide along walls; a step never tunnels through one.
//!
//! The observation is a 66° field-of-view raycast (one ray per column, the classic DDA wall
//! march), fogged by distance; the walls around a special cell glow in its colour.
//!
//! - `rs/maze/maze` with `task=beacon`: reach the green cell (`+1`, terminal).
//! - `rs/maze/maze` with `task=keys`: pass the yellow key cell (`key_reward`), then reach the exit, red while
//!   locked and green once the key is held (`+1`, terminal; the locked exit does nothing).
//! - `rs/maze/maze` with `task=recall`: for the first 8 steps a red or blue bar fills the view's top rows; two white
//!   cells then look alike, and the one the cue named pays `+1` while the other pays
//!   `-wrong_penalty`, both terminal.
//!
//! Every step costs `step_cost`.

use std::f32::consts::{PI, TAU};

use gymnasium_core::{Info, InfoValue, Scene};

use super::{DeviceTask, HEADER, STEP, TERMINAL, device_row};
use crate::device_tasks;
use crate::task_env::DiscreteActions;
use crate::task_params::task_params;

/// Public maze row ID; select the task with `task=beacon`, `keys`, or `recall`.
pub const MAZE_ID: &str = "rs/maze/maze";

/// Cells per maze side.
pub const CELLS: i32 = 8;
/// Tiles per map side: walls between and around the cells.
pub const TILES: i32 = 2 * CELLS + 1;
/// Image height and width.
pub const VIEW: usize = 32;
/// Steps the recall cue shows for.
pub const CUE_STEPS: f32 = 8.0;
/// Image rows the recall cue fills.
pub const CUE_ROWS: usize = 3;
/// The agent's collision radius, in tiles.
pub const RADIUS: f32 = 0.2;
/// Half-width of the camera plane: `tan(33°)`, a 66° field of view.
pub const PLANE: f32 = 0.649_407_6;
/// Wall steps a ray marches at most (enough to cross the map diagonally).
pub const MARCH: u32 = 40;

/// State slots after the header.
pub const X: usize = HEADER;
/// State slot for the agent's vertical position in tile units.
pub const Y: usize = HEADER + 1;
/// State slot for the agent's heading angle in radians.
pub const HEADING: usize = HEADER + 2;
/// Keys: 1 once the key is held. Recall: the steps the cue still shows for.
pub const FLAG: usize = HEADER + 3;
/// Recall: the cue (0 red, naming goal A; 1 blue, naming goal B).
pub const CUE: usize = HEADER + 4;
/// Width of a maze state row.
pub const STATE_DIM: usize = HEADER + 5;

/// Parameter-row slots shared by the three variants.
pub(crate) const P_STEP_COST: usize = 0;
pub(crate) const P_FORWARD: usize = 1;
pub(crate) const P_TURN: usize = 2;
/// Keys: the key reward. Recall: the wrong-goal penalty.
pub(crate) const P_BONUS: usize = 3;

pub(crate) const FORWARD: f32 = 0.0;
pub(crate) const LEFT: f32 = 1.0;

/// Hash salts of the maze's draws.
pub(crate) const SALT_WALLS: u32 = 0x6d61_7a65;
pub(crate) const SALT_PLACE: u32 = 0x706c_6163;

/// Which maze row a state belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    /// Reach the glowing beacon.
    Beacon,
    /// Collect the key before reaching the exit.
    Keys,
    /// Remember the cue and reach its matching goal.
    Recall,
}

/// The wall a cell opens: 0 none (the top-right cell), 1 east, 2 north.
#[must_use]
pub fn opening(key: u32, cx: i32, cy: i32) -> u32 {
    let top = cy == CELLS - 1;
    let right = cx == CELLS - 1;
    if top && right {
        0
    } else if top {
        1
    } else if right {
        2
    } else {
        1 + (device_tasks::hash3(key, SALT_WALLS, (cx + CELLS * cy) as u32) & 1)
    }
}

/// Whether tile `(tx, ty)` is a wall (everything off the map is).
#[must_use]
pub fn wall(key: u32, tx: i32, ty: i32) -> bool {
    if tx <= 0 || ty <= 0 || tx >= TILES - 1 || ty >= TILES - 1 {
        return true;
    }
    match (tx % 2 == 1, ty % 2 == 1) {
        (true, true) => false,
        (false, false) => true,
        // The wall east of cell ((tx - 2) / 2, (ty - 1) / 2).
        (false, true) => opening(key, tx / 2 - 1, ty / 2) != 1,
        // The wall north of cell ((tx - 1) / 2, (ty - 2) / 2).
        (true, false) => opening(key, tx / 2, ty / 2 - 1) != 2,
    }
}

/// Whether `cell` lies on the way from `from` to the maze's root (the top-right cell): the cells
/// a path from `from` passes on its way north and east.
fn on_root_path(key: u32, from: (i32, i32), cell: (i32, i32)) -> bool {
    let (mut x, mut y) = from;
    // At most 14 moves reach the root from any cell.
    for _ in 0..2 * CELLS - 1 {
        if (x, y) == cell {
            return true;
        }
        match opening(key, x, y) {
            1 => x += 1,
            2 => y += 1,
            _ => {}
        }
    }
    false
}

/// A special cell in the quadrant whose lower-left cell is `(qx, qy)` (4 × 4 cells): the first
/// cell, from the one draw `index` names, that is not on the start's way to the root.
///
/// The maze is a tree, so the only path from the start to a cell in another quadrant climbs the
/// start's root path to where it meets that cell's. The root path of a cell in one goal
/// quadrant never enters the other (it only moves north and east), so keeping each special cell
/// off the start's root path means no path from the start to one special cell passes the other.
/// The root path crosses a quadrant in at most 7 of its 16 cells, so a candidate always exists.
fn place(key: u32, index: u32, qx: i32, qy: i32, start: (i32, i32)) -> (i32, i32) {
    let base = device_tasks::hash3(key, SALT_PLACE, index) & 15;
    for offset in 0..16 {
        let at = (base + offset) & 15;
        let cell = (qx + (at & 3).cast_signed(), qy + (at >> 2).cast_signed());
        if !on_root_path(key, start, cell) {
            return cell;
        }
    }
    unreachable!("a root path crosses at most 7 cells of a quadrant")
}

/// The start cell and the variant's special cells: the beacon; the key and the exit; or goal A
/// and goal B. Neither special cell lies on the way from the start to the other.
#[must_use]
pub fn layout(key: u32) -> [(i32, i32); 3] {
    let h = device_tasks::hash3(key, SALT_PLACE, 0);
    let start = ((h & 3).cast_signed(), ((h >> 2) & 3).cast_signed());
    [
        start,
        place(key, 1, 4, 0, start),
        place(key, 2, 0, 4, start),
    ]
}

/// The special cells of a variant with their colours, in priority order.
fn specials(variant: Variant, state: &[f32]) -> [((i32, i32), [f32; 3]); 2] {
    let [_, a, b] = layout(device_tasks::key_of(state));
    match variant {
        Variant::Beacon => [(a, [0.2, 0.9, 0.3]), (a, [0.2, 0.9, 0.3])],
        Variant::Keys => {
            let held = state[FLAG] > 0.5;
            let exit = if held {
                [0.2, 0.9, 0.3]
            } else {
                [0.9, 0.2, 0.2]
            };
            let key = if held { exit } else { [0.95, 0.85, 0.1] };
            [(b, exit), (if held { b } else { a }, key)]
        }
        Variant::Recall => [(a, [0.95, 0.95, 0.95]), (b, [0.95, 0.95, 0.95])],
    }
}

/// The centre tile of cell `(cx, cy)`.
pub(crate) const fn tile(cell: (i32, i32)) -> (i32, i32) {
    (2 * cell.0 + 1, 2 * cell.1 + 1)
}

/// Write the start of the episode keyed `key`.
pub fn spawn(variant: Variant, key: u32, state: &mut [f32]) {
    device_tasks::start_row(key, state);
    let [start, _, _] = layout(key);
    let (tx, ty) = tile(start);
    state[X] = tx as f32 + 0.5;
    state[Y] = ty as f32 + 0.5;
    state[HEADING] = device_tasks::unit(device_tasks::hash3(key, SALT_PLACE, 3)) * TAU - PI;
    if variant == Variant::Recall {
        state[FLAG] = CUE_STEPS;
        state[CUE] = (device_tasks::hash3(key, SALT_PLACE, 4) & 1) as f32;
    }
}

/// Whether a disc of [`RADIUS`] at `(x, y)` touches a wall.
fn blocked(key: u32, x: f32, y: f32) -> bool {
    let (x0, x1) = ((x - RADIUS).floor() as i32, (x + RADIUS).floor() as i32);
    let (y0, y1) = ((y - RADIUS).floor() as i32, (y + RADIUS).floor() as i32);
    wall(key, x0, y0) || wall(key, x1, y0) || wall(key, x0, y1) || wall(key, x1, y1)
}

/// The cell holding `(x, y)`, if it is a cell's centre tile.
fn at_cell(x: f32, y: f32, cell: (i32, i32)) -> bool {
    let (tx, ty) = tile(cell);
    x.floor() as i32 == tx && y.floor() as i32 == ty
}

/// One decision of a maze variant.
pub fn advance(
    variant: Variant,
    params: &[f32],
    state: &[f32],
    action: &[f32],
    next: &mut [f32],
) -> f32 {
    let key = device_tasks::key_of(state);
    let choice = action[0];
    let mut heading = state[HEADING];
    let (mut x, mut y) = (state[X], state[Y]);
    if choice == FORWARD {
        let speed = params[P_FORWARD];
        let nx = x + heading.cos() * speed;
        if !blocked(key, nx, y) {
            x = nx;
        }
        let ny = y + heading.sin() * speed;
        if !blocked(key, x, ny) {
            y = ny;
        }
    } else {
        let turn = if choice == LEFT {
            params[P_TURN]
        } else {
            -params[P_TURN]
        };
        heading += turn;
        if heading > PI {
            heading -= TAU;
        } else if heading < -PI {
            heading += TAU;
        }
    }
    next[X] = x;
    next[Y] = y;
    next[HEADING] = heading;
    next[STEP] = state[STEP] + 1.0;
    let mut reward = -params[P_STEP_COST];
    let [_, a, b] = layout(key);
    match variant {
        Variant::Beacon => {
            if at_cell(x, y, a) {
                next[TERMINAL] = 1.0;
                reward += 1.0;
            }
        }
        Variant::Keys => {
            if state[FLAG] <= 0.5 && at_cell(x, y, a) {
                next[FLAG] = 1.0;
                reward += params[P_BONUS];
            } else if state[FLAG] > 0.5 && at_cell(x, y, b) {
                next[TERMINAL] = 1.0;
                reward += 1.0;
            }
        }
        Variant::Recall => {
            next[FLAG] = device_tasks::clamp(state[FLAG] - 1.0, 0.0, CUE_STEPS);
            let named = if state[CUE] < 0.5 { a } else { b };
            let other = if state[CUE] < 0.5 { b } else { a };
            if at_cell(x, y, named) {
                next[TERMINAL] = 1.0;
                reward += 1.0;
            } else if at_cell(x, y, other) {
                next[TERMINAL] = 1.0;
                reward -= params[P_BONUS];
            }
        }
    }
    reward
}

/// The direction of column `column`'s ray. Column 0 looks left of the heading (towards
/// `heading + 90°`, where a left turn goes), so the image is not mirrored.
#[must_use]
pub fn ray(heading: f32, column: usize) -> (f32, f32) {
    let (dx, dy) = (heading.cos(), heading.sin());
    let camera = 2.0 * (column as f32 + 0.5) / VIEW as f32 - 1.0;
    (dx + dy * PLANE * camera, dy - dx * PLANE * camera)
}

/// The wall intersection of one maze-view ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayHit {
    /// Column of the wall tile.
    pub tile_column: i32,
    /// Row of the wall tile.
    pub tile_row: i32,
    /// Distance perpendicular to the camera plane, clamped away from zero.
    pub perpendicular_distance: f32,
    /// Whether the ray hit a north/south face.
    pub north_south_face: bool,
}

/// The wall tile column `column`'s ray hits, its perpendicular distance and whether it hit a
/// north/south face.
#[must_use]
pub fn cast(key: u32, x: f32, y: f32, heading: f32, column: usize) -> RayHit {
    let (rx, ry) = ray(heading, column);
    let delta_x = if rx == 0.0 { 1.0e30 } else { (1.0 / rx).abs() };
    let delta_y = if ry == 0.0 { 1.0e30 } else { (1.0 / ry).abs() };
    let (mut mx, mut my) = (x.floor() as i32, y.floor() as i32);
    let (step_x, mut side_x) = if rx < 0.0 {
        (-1, (x - mx as f32) * delta_x)
    } else {
        (1, (mx as f32 + 1.0 - x) * delta_x)
    };
    let (step_y, mut side_y) = if ry < 0.0 {
        (-1, (y - my as f32) * delta_y)
    } else {
        (1, (my as f32 + 1.0 - y) * delta_y)
    };
    let mut horizontal = false;
    for _ in 0..MARCH {
        if side_x < side_y {
            side_x += delta_x;
            mx += step_x;
            horizontal = false;
        } else {
            side_y += delta_y;
            my += step_y;
            horizontal = true;
        }
        if wall(key, mx, my) {
            break;
        }
    }
    let distance = if horizontal {
        side_y - delta_y
    } else {
        side_x - delta_x
    };
    RayHit {
        tile_column: mx,
        tile_row: my,
        perpendicular_distance: distance.max(1.0e-3),
        north_south_face: horizontal,
    }
}

/// Render the raycast view of `state` into `out` (`[3, 32, 32]`, values in `[0, 1]`).
pub fn observe(variant: Variant, state: &[f32], out: &mut [f32]) {
    let key = device_tasks::key_of(state);
    let marks = specials(variant, state);
    // The recall cue fills the top `CUE_ROWS` rows whatever the view shows.
    let cue = if variant == Variant::Recall && state[FLAG] > 0.5 {
        if state[CUE] < 0.5 {
            Some([0.8, 0.1, 0.1])
        } else {
            Some([0.1, 0.2, 0.85])
        }
    } else {
        None
    };
    let ceiling = [0.15, 0.15, 0.2];
    let floor = [0.3, 0.25, 0.2];
    let plane = VIEW * VIEW;
    for column in 0..VIEW {
        let RayHit {
            tile_column: mx,
            tile_row: my,
            perpendicular_distance: distance,
            north_south_face: horizontal,
        } = cast(key, state[X], state[Y], state[HEADING], column);
        let mut colour = [0.55, 0.55, 0.6];
        for (cell, mark) in marks.iter().rev() {
            let (tx, ty) = tile(*cell);
            if (mx - tx).abs() + (my - ty).abs() == 1 {
                colour = *mark;
            }
        }
        let shade = (if horizontal { 0.75 } else { 1.0 }) / (1.0 + 0.12 * distance);
        let height = VIEW as f32 / distance;
        let top = 0.5 * VIEW as f32 - 0.5 * height;
        let bottom = 0.5 * VIEW as f32 + 0.5 * height;
        for row in 0..VIEW {
            let centre = row as f32 + 0.5;
            let pixel = if let (Some(cue), true) = (cue, row < CUE_ROWS) {
                cue
            } else if centre >= top && centre < bottom {
                [colour[0] * shade, colour[1] * shade, colour[2] * shade]
            } else if centre < 0.5 * VIEW as f32 {
                ceiling
            } else {
                floor
            };
            for (channel, value) in pixel.iter().enumerate() {
                out[channel * plane + row * VIEW + column] = device_tasks::clamp(*value, 0.0, 1.0);
            }
        }
    }
}

fn info(variant: Variant, state: &[f32], info: &mut Info) {
    info.insert("tile_x", InfoValue::I64(state[X].floor() as i64));
    info.insert("tile_y", InfoValue::I64(state[Y].floor() as i64));
    match variant {
        Variant::Beacon => {}
        Variant::Keys => {
            info.insert("has_key", InfoValue::Bool(state[FLAG] > 0.5));
        }
        Variant::Recall => {
            info.insert("cue", InfoValue::I64(state[CUE] as i64));
            info.insert("cue_steps_left", InfoValue::I64(state[FLAG] as i64));
        }
    }
}

fn text(name: &str, state: &[f32]) -> String {
    format!(
        "{name}  step {}  at ({:.2}, {:.2}) heading {:.0} deg",
        state[STEP],
        state[X],
        state[Y],
        state[HEADING].to_degrees()
    )
}

macro_rules! maze_row {
    (
        $(#[$meta:meta])* $task:ident, $variant:expr, $id:expr, $name:literal, $params:ident,
        $env:ident, $config:ident, $state:ident, $reward:expr, $ns:expr
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq)]
        pub struct $task;

        device_row!($task, $env, $config, $state);

        impl DeviceTask for $task {
            type Params = $params;
            type Actions = DiscreteActions<3>;
            const STATE_DIM: usize = STATE_DIM;
            const ID: &'static str = $id;
            const NAME: &'static str = $name;
            const OBSERVATION_SHAPE: &'static [usize] = &[3, VIEW, VIEW];
            const OBSERVATION_LEN: usize = 3 * VIEW * VIEW;
            const OBSERVATION_BOUNDS: (f32, f32) = (0.0, 1.0);
            const MAX_EPISODE_STEPS: u64 = 500;
            // Release-build cloud-host scalar timing (one environment, random actions, best of
            // 3 × 2000 steps), 2026-11-04; not a reference-host record. Sizes splits only.
            const LANE_STEP_NS: u64 = $ns;
            const REWARD_RANGE: (Option<f64>, Option<f64>) = $reward;
            const FRAME_RATE: u32 = 15;
            const RENDER_SIZE: (usize, usize) = (512, 512);

            fn spawn(key: u32, state: &mut [f32]) {
                spawn($variant, key, state);
            }

            fn advance(params: &[f32], state: &[f32], action: &[f32], next: &mut [f32]) -> f32 {
                advance($variant, params, state, action, next)
            }

            fn observe(state: &[f32], out: &mut [f32]) {
                observe($variant, state, out);
            }

            fn info(state: &[f32], out: &mut Info) {
                info($variant, state, out);
            }

            fn text(state: &[f32]) -> String {
                text($name, state)
            }

            fn invalid(state: &[f32]) -> Option<&'static str> {
                let on_map = |value: f32| (0.0..=TILES as f32).contains(&value);
                (!on_map(state[X]) || !on_map(state[Y]))
                    .then_some("the agent's position must lie on the map")
            }

            fn scene_from_observation(_params: &$params, observation: &[f32]) -> Option<Scene> {
                device_tasks::rgb_scene(observation, VIEW, VIEW)
            }
        }
    };
}

task_params! {
    /// Beacon-maze movement and reward parameters.
    MazeBeaconParams {
        /// Cost of every step.
        step_cost: f64 = (F64, 0.01, (0.0, 0.1), (0.005, 0.02), Dynamic, "cost of every step"),
        /// Distance a forward move covers, in tiles.
        forward_speed: f64 = (F64, 0.3, (0.05, 0.5), (0.25, 0.35), Dynamic, "distance a forward move covers, in tiles"),
        /// Angle a turn covers, in radians.
        turn_angle: f64 = (F64, 0.261_799_4, (0.05, 1.6), (0.2, 0.35), Dynamic, "angle a turn covers, in radians"),
    }
}

task_params! {
    /// Key-maze movement and reward parameters.
    MazeKeysParams {
        /// Cost of every step.
        step_cost: f64 = (F64, 0.01, (0.0, 0.1), (0.005, 0.02), Dynamic, "cost of every step"),
        /// Distance a forward move covers, in tiles.
        forward_speed: f64 = (F64, 0.3, (0.05, 0.5), (0.25, 0.35), Dynamic, "distance a forward move covers, in tiles"),
        /// Angle a turn covers, in radians.
        turn_angle: f64 = (F64, 0.261_799_4, (0.05, 1.6), (0.2, 0.35), Dynamic, "angle a turn covers, in radians"),
        /// Reward for picking up the key.
        key_reward: f64 = (F64, 0.5, (0.0, 1.0), (0.25, 0.75), Dynamic, "reward for picking up the key"),
    }
}

task_params! {
    /// Recall-maze movement and reward parameters.
    MazeRecallParams {
        /// Cost of every step.
        step_cost: f64 = (F64, 0.01, (0.0, 0.1), (0.005, 0.02), Dynamic, "cost of every step"),
        /// Distance a forward move covers, in tiles.
        forward_speed: f64 = (F64, 0.3, (0.05, 0.5), (0.25, 0.35), Dynamic, "distance a forward move covers, in tiles"),
        /// Angle a turn covers, in radians.
        turn_angle: f64 = (F64, 0.261_799_4, (0.05, 1.6), (0.2, 0.35), Dynamic, "angle a turn covers, in radians"),
        /// Penalty for reaching the goal the cue did not name.
        wrong_penalty: f64 = (F64, 1.0, (0.0, 2.0), (0.5, 1.0), Dynamic, "penalty for reaching the goal the cue did not name"),
    }
}

maze_row!(
    /// Marker type of the beacon maze.
    MazeBeacon,
    Variant::Beacon,
    MAZE_ID,
    "MazeBeacon",
    MazeBeaconParams,
    MazeBeaconEnv,
    MazeBeaconConfig,
    MazeBeaconState,
    (Some(-0.1), Some(1.0)),
    3_200
);
maze_row!(
    /// Marker type of the key-and-exit maze.
    MazeKeys,
    Variant::Keys,
    MAZE_ID,
    "MazeKeys",
    MazeKeysParams,
    MazeKeysEnv,
    MazeKeysConfig,
    MazeKeysState,
    (Some(-0.1), Some(1.0)),
    3_200
);
maze_row!(
    /// Marker type of the cue-recall maze.
    MazeRecall,
    Variant::Recall,
    MAZE_ID,
    "MazeRecall",
    MazeRecallParams,
    MazeRecallEnv,
    MazeRecallConfig,
    MazeRecallState,
    (Some(-2.1), Some(1.0)),
    3_400
);

/// Draw the scene of a MazeBeacon observation, or `None` for a malformed one.
#[must_use]
pub fn beacon_scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    MazeBeaconEnv::scene_from_observation(observation, params)
}

/// Draw the scene of a MazeKeys observation, or `None` for a malformed one.
#[must_use]
pub fn keys_scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    MazeKeysEnv::scene_from_observation(observation, params)
}

/// Draw the scene of a MazeRecall observation, or `None` for a malformed one.
#[must_use]
pub fn recall_scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    MazeRecallEnv::scene_from_observation(observation, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The view's left edge looks the way a left turn goes: towards `heading + 90°`.
    #[test]
    fn the_left_columns_look_where_a_left_turn_goes() {
        for heading in [0.0_f32, 1.0, -2.5, 3.0] {
            let (dx, dy) = (heading.cos(), heading.sin());
            let cross = |(rx, ry): (f32, f32)| dx * ry - dy * rx;
            assert!(cross(ray(heading, 0)) > 0.0);
            assert!(cross(ray(heading, VIEW - 1)) < 0.0);
        }
    }

    /// Breadth-first reachability over the open tiles: a perfect maze connects every cell.
    #[test]
    fn every_maze_connects_every_cell_by_exactly_one_path() {
        for key in [0_u32, 1, 7, 0xdead_beef, u32::MAX] {
            let open = (0..TILES)
                .flat_map(|x| (0..TILES).map(move |y| (x, y)))
                .filter(|&(x, y)| !wall(key, x, y))
                .count();
            // A tree on 64 cells has 63 corridors: every open tile is a cell or one corridor.
            assert_eq!(open, 64 + 63, "key {key}");
            let mut seen = vec![false; (TILES * TILES) as usize];
            let mut queue = vec![(1, 1)];
            seen[(TILES + 1) as usize] = true;
            while let Some((x, y)) = queue.pop() {
                for (nx, ny) in [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)] {
                    let index = (ny * TILES + nx) as usize;
                    if !wall(key, nx, ny) && !seen[index] {
                        seen[index] = true;
                        queue.push((nx, ny));
                    }
                }
            }
            assert_eq!(seen.iter().filter(|seen| **seen).count(), open, "key {key}");
        }
    }

    #[test]
    fn a_straight_ray_meets_the_wall_at_its_tile_distance() {
        // Facing east from a cell centre: the centre column's ray is the heading itself.
        let key = 3;
        let (x, y) = (1.5_f32, 1.5_f32);
        let RayHit {
            tile_column: mx,
            tile_row: my,
            perpendicular_distance: distance,
            north_south_face: horizontal,
        } = cast(key, x, y, 0.0, VIEW / 2);
        assert!(!horizontal);
        assert_eq!(my, 1);
        let first_wall = (2..TILES).find(|&tx| wall(key, tx, 1)).expect("a wall");
        assert_eq!(mx, first_wall);
        // Column 16's camera offset is 1/32, so the ray's x component is exactly 1.
        assert!(
            (distance - (first_wall as f32 - x)).abs() < 1e-5,
            "{distance}"
        );
    }
}
