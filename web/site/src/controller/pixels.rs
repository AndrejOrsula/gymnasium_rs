//! Navigation from RGB observations; no environment state, episode key or hidden map is read.

use std::collections::BTreeMap;
use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

use super::Memory;

/// A maze controller's bounded visual exploration history, cleared at each episode reset.
#[derive(Clone, Debug, Default)]
pub struct MazeMemory {
    tried: BTreeMap<(i16, i16), u8>,
    path: Vec<(i16, i16)>,
    cell: (i16, i16),
    position: [f32; 2],
    facing: usize,
    turns: u8,
    turn: f32,
    moving: bool,
    corrected: bool,
    aligned: bool,
}

fn memory(memory: &mut Memory) -> &mut MazeMemory {
    if !matches!(memory, Memory::Maze(_)) {
        *memory = Memory::Maze(MazeMemory::default());
    }
    let Memory::Maze(state) = memory else {
        unreachable!("initialized above")
    };
    state
}

pub(super) fn follow_maze(state: &mut Memory) {
    // A manual/random intervention invalidates commanded odometry. Re-anchor the visual map
    // at the next takeover, rather than pretending the old cell coordinates still apply.
    *state = Memory::Empty;
}

/// Tangent of half the maze camera's horizontal field of view: camera-plane `x` in `[-1, 1]`
/// maps to this many units of lateral offset per unit of depth.
const CAMERA_HALF_FOV_TAN: f32 = 0.649_407_6;

/// One image column's wall estimate.
#[derive(Clone, Copy, Debug)]
struct WallHit {
    /// Range to the wall along the column's ray, in tiles.
    distance: f32,
    /// Whether the brighter of the two wall-face shadings (`1.0`, not `0.75`) fits the column.
    bright_face: bool,
}

// Wall height resolves which face shading (north/south or east/west) produced the fog colour.
// This recovers a range from the observation even when a near wall fills the whole image.
fn ray(obs: &[f32], column: usize) -> WallHit {
    let wall = (0..16)
        .filter(|row| {
            let at = row * 32 + column;
            (obs[at] - 0.15).abs() > 0.001 || (obs[1024 + at] - 0.15).abs() > 0.001
        })
        .count();
    let at = 16 * 32 + column;
    let green = obs[1024 + at];
    let shade = if green > 2.0 * obs[at] {
        green / 0.9
    } else {
        green / 0.55
    };
    [1.0, 0.75]
        .into_iter()
        .filter_map(|face| {
            let distance = (face / shade.max(0.001) - 1.0) / 0.12;
            if distance <= 0.0 {
                return None;
            }
            let predicted = (0..16)
                .filter(|row| *row as f32 + 0.5 >= 16.0 - 16.0 / distance)
                .count();
            Some((distance, face > 0.9, predicted.abs_diff(wall)))
        })
        .min_by_key(|(_, _, error)| *error)
        .map_or(
            WallHit {
                distance: 0.1,
                bright_face: true,
            },
            |(distance, bright_face, _)| WallHit {
                distance,
                bright_face,
            },
        )
}

// On one wall plane inverse range is affine in camera position. Its slope gives grid heading,
// modulo a half-turn. Navigation only needs the error to the closest grid axis.
fn heading_error(obs: &[f32]) -> f32 {
    for (left, right) in [(15, 16), (12, 19), (4, 10), (21, 27)] {
        let left_hit = ray(obs, left);
        let right_hit = ray(obs, right);
        if left_hit.bright_face != right_hit.bright_face {
            continue;
        }
        let (a, b) = (left_hit.distance, right_hit.distance);
        let camera = |column: usize| 2.0 * (column as f32 + 0.5) / 32.0 - 1.0;
        let slope = (b.recip() - a.recip()) / (camera(right) - camera(left));
        let intercept = a.recip() - slope * camera(left);
        let middle = if right - left == 1 {
            right + 1
        } else {
            usize::midpoint(left, right)
        };
        let check = ray(obs, middle);
        if check.bright_face != left_hit.bright_face
            || (check.distance.recip() - (intercept + slope * camera(middle))).abs()
                > 0.003 * a.recip()
        {
            continue;
        }
        let angle = if left_hit.bright_face {
            (slope / (intercept * CAMERA_HALF_FOV_TAN)).atan()
        } else {
            (-intercept * CAMERA_HALF_FOV_TAN / slope).atan()
        };
        if angle.is_finite() {
            return (angle + FRAC_PI_4).rem_euclid(FRAC_PI_2) - FRAC_PI_4;
        }
    }
    0.0
}

fn front_range(obs: &[f32]) -> f32 {
    let error = heading_error(obs);
    let column = ((error.tan() / CAMERA_HALF_FOV_TAN + 1.0) * 16.0 - 0.5)
        .round()
        .clamp(0.0, 31.0) as usize;
    ray(obs, column).distance / error.cos()
}

fn rotate(state: &mut MazeMemory, direction: usize) {
    let quarters = (direction + 4 - state.facing) % 4;
    state.turn = if quarters == 3 { 2.0 } else { 1.0 };
    state.turns = if quarters == 3 {
        6
    } else {
        (quarters * 6) as u8
    };
    state.facing = direction;
}

const DIRECTIONS: [(i16, i16); 4] = [(1, 0), (0, 1), (-1, 0), (0, -1)];

fn walk(state: &mut MazeMemory, obs: &[f32]) -> Option<f32> {
    if state.moving {
        let (dx, dy) = DIRECTIONS[state.facing];
        let remaining = (2.0 * f32::from(state.cell.0) - state.position[0]) * f32::from(dx)
            + (2.0 * f32::from(state.cell.1) - state.position[1]) * f32::from(dy);
        if remaining > 0.12 {
            let error = heading_error(obs);
            // One correction near the middle of a cell limits lateral drift. The nominal
            // movement calibration is for the default task, like the other demo heuristics.
            let correction_remaining = 1.1;
            if remaining <= correction_remaining && !state.corrected && error.abs() > 0.01 {
                state.corrected = true;
                return Some(if error > 0.0 { 2.0 } else { 1.0 });
            }
            let advance = 0.3 * error.cos();
            state.position[0] += advance * f32::from(dx);
            state.position[1] += advance * f32::from(dy);
            return Some(0.0);
        }
        state.moving = false;
    }
    None
}

fn preferred_turn(obs: &[f32]) -> usize {
    let (sum, count) = (0..32)
        .filter(|column| {
            let at = 16 * 32 + column;
            obs[1024 + at] > 2.0 * obs[at]
        })
        .fold((0, 0), |(sum, count), column| (sum + column, count + 1));
    if count == 0 {
        return 0;
    }
    let centre = sum / count;
    if centre < 11 {
        1
    } else if centre > 20 {
        3
    } else {
        0
    }
}

pub(super) fn maze(obs: &[f32], history: &mut Memory, clearance: f32) -> f32 {
    let state = memory(history);
    if state.tried.len() >= 512 {
        *state = MazeMemory::default();
    }
    if !state.aligned {
        let error = heading_error(obs);
        if error.abs() > 0.132 {
            return if error > 0.0 { 2.0 } else { 1.0 };
        }
        state.aligned = true;
        state.tried.insert(state.cell, 0);
    }
    if state.turns > 0 {
        state.turns -= 1;
        return state.turn;
    }
    if let Some(action) = walk(state, obs) {
        return action;
    }
    // A perfect maze is a tree. Try unvisited neighbours, then return to the parent.
    // The image supplies every blocked/open decision; the coordinates are local odometry.
    let preferred = preferred_turn(obs);
    for offset in [preferred, 0, 3, 1, 2] {
        let direction = (state.facing + offset) % 4;
        let bit = 1 << direction;
        if state.tried[&state.cell] & bit != 0 {
            continue;
        }
        let (dx, dy) = DIRECTIONS[direction];
        let next = (state.cell.0 + dx, state.cell.1 + dy);
        if state.tried.contains_key(&next) {
            *state.tried.entry(state.cell).or_default() |= bit;
            continue;
        }
        if direction != state.facing {
            rotate(state, direction);
            state.turns -= 1;
            return state.turn;
        }
        *state.tried.entry(state.cell).or_default() |= bit;
        if front_range(obs) > clearance + 0.5 {
            state.path.push(state.cell);
            state.cell = next;
            state.tried.insert(next, 0);
            state.moving = true;
            state.corrected = false;
            return maze(obs, history, clearance);
        }
    }
    if let Some(parent) = state.path.pop() {
        let direction = DIRECTIONS
            .iter()
            .position(|&(dx, dy)| (state.cell.0 + dx, state.cell.1 + dy) == parent)
            .unwrap_or(0);
        state.cell = parent;
        state.moving = true;
        state.corrected = false;
        rotate(state, direction);
        if state.turns > 0 {
            state.turns -= 1;
            return state.turn;
        }
        return maze(obs, history, clearance);
    }
    // Parameter changes or interrupted movement can invalidate odometry; restart exploration.
    *state = MazeMemory::default();
    1.0
}

pub(super) fn wildfire(obs: &[f32], safety: usize) -> f32 {
    let Some(crew) = (0..1024).find(|index| obs[2048 + index] > 0.9 && obs[*index] < 0.3) else {
        return 0.0;
    };
    let fires: Vec<usize> = (0..1024)
        .filter(|index| obs[*index] > 0.9 && obs[2048 + index] < 0.1)
        .collect();
    let mut best_score = 0.0_f32;
    let mut best_action = 0;
    // Image rows run downwards; the native action's north direction runs upwards.
    for (action, dx, dy) in [(1, 0, -1), (2, 1, 0), (3, 0, 1), (4, -1, 0)] {
        let (Some(x), Some(y)) = (
            (crew % 32).checked_add_signed(dx),
            (crew / 32).checked_add_signed(dy),
        ) else {
            continue;
        };
        if x >= 32 || y >= 32 {
            continue;
        }
        let index = y * 32 + x;
        let distance = fires
            .iter()
            .map(|fire| x.abs_diff(fire % 32).max(y.abs_diff(fire / 32)))
            .min()
            .unwrap_or(32);
        if distance < safety {
            continue;
        }
        let fuel = obs[1024 + index];
        if obs[index] >= 0.15 || fuel < 0.2 {
            continue;
        }
        let score = 2.0 + fuel - 0.01 * distance as f32;
        if score > best_score {
            best_score = score;
            best_action = action;
        }
    }
    // The crew's current cell was cleared on the previous step and cannot ignite.
    best_action as f32
}
