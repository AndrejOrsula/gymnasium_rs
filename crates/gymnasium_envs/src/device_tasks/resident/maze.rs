//! The resident mazes: kernel transcriptions of [`crate::device_tasks::maze`]. The variant
//! (`0` beacon, `1` keys, `2` recall) is a constant of each row's wrappers.

use core::f32::consts::{PI, TAU};

use cubecl::prelude::*;

use crate::device_tasks::maze::{
    CELLS, CUE, CUE_ROWS, CUE_STEPS, FLAG, HEADING, MARCH, P_BONUS, P_FORWARD, P_STEP_COST, P_TURN,
    PLANE, RADIUS, SALT_PLACE, SALT_WALLS, STATE_DIM, TILES, VIEW, X, Y,
};
use crate::device_tasks::{DeviceTask, MazeBeacon, MazeKeys, MazeRecall, resident};

const WIDTH: usize = STATE_DIM;
// The three variants share the observation and the episode limit.
const OBS: usize = <MazeBeacon as DeviceTask>::OBSERVATION_LEN;
const CAP: u32 = <MazeBeacon as DeviceTask>::MAX_EPISODE_STEPS as u32;

const BEACON: u32 = 0;
const KEYS: u32 = 1;
const RECALL: u32 = 2;

/// The host [`crate::device_tasks::maze::opening`].
#[cube]
fn opening(key: u32, cx: i32, cy: i32) -> u32 {
    let mut open =
        1u32 + (resident::hash3(key, SALT_WALLS, u32::cast_from(cx + CELLS * cy)) & 1u32);
    if cx == CELLS - 1 {
        open = 2u32;
    }
    if cy == CELLS - 1 {
        open = 1u32;
        if cx == CELLS - 1 {
            open = 0u32;
        }
    }
    open
}

/// The host [`crate::device_tasks::maze::wall`], as 1 for a wall.
#[cube]
fn wall(key: u32, tx: i32, ty: i32) -> u32 {
    let mut solid = 1u32;
    if tx > 0 && ty > 0 && tx < TILES - 1 && ty < TILES - 1 {
        let odd_x = tx % 2 == 1;
        let odd_y = ty % 2 == 1;
        if odd_x {
            if odd_y {
                solid = 0u32;
            } else {
                solid = select(opening(key, tx / 2, ty / 2 - 1) == 2u32, 0u32, 1u32);
            }
        } else if odd_y {
            solid = select(opening(key, tx / 2 - 1, ty / 2) == 1u32, 0u32, 1u32);
        }
    }
    solid
}

/// A start-cell coordinate of the host `layout`: `(hash >> shift) & 3`.
#[cube]
fn place(key: u32, index: u32, shift: u32) -> i32 {
    i32::cast_from((resident::hash3(key, SALT_PLACE, index) >> shift) & 3u32)
}

/// The host `on_root_path`, as 1 when cell `(cx, cy)` is on the way from `(sx, sy)` to the root.
#[cube]
fn on_root_path(key: u32, sx: i32, sy: i32, cx: i32, cy: i32) -> u32 {
    let mut x = sx;
    let mut y = sy;
    let mut hit = 0u32;
    for _ in 0..15u32 {
        if x == cx && y == cy {
            hit = 1u32;
        }
        let open = opening(key, x, y);
        if open == 1u32 {
            x += 1i32;
        } else if open == 2u32 {
            y += 1i32;
        }
    }
    hit
}

/// The host `place` of a special cell, packed as `cx + CELLS * cy`.
#[cube]
fn special(key: u32, index: u32, qx: i32, qy: i32, sx: i32, sy: i32) -> i32 {
    let base = resident::hash3(key, SALT_PLACE, index) & 15u32;
    let mut cell = 0i32;
    let mut found = 0u32;
    for offset in 0..16u32 {
        if found == 0u32 {
            let at = (base + offset) & 15u32;
            let cx = qx + i32::cast_from(at & 3u32);
            let cy = qy + i32::cast_from(at >> 2u32);
            if on_root_path(key, sx, sy, cx, cy) == 0u32 {
                cell = cx + CELLS * cy;
                found = 1u32;
            }
        }
    }
    cell
}

#[cube]
fn blocked(key: u32, x: f32, y: f32) -> u32 {
    let x0 = i32::cast_from((x - RADIUS).floor());
    let x1 = i32::cast_from((x + RADIUS).floor());
    let y0 = i32::cast_from((y - RADIUS).floor());
    let y1 = i32::cast_from((y + RADIUS).floor());
    let hits = wall(key, x0, y0) + wall(key, x1, y0) + wall(key, x0, y1) + wall(key, x1, y1);
    select(hits > 0u32, 1u32, 0u32)
}

/// Whether `(x, y)` lies in the centre tile of cell `(cx, cy)`, as 1.
#[cube]
fn at_cell(x: f32, y: f32, cx: i32, cy: i32) -> u32 {
    let mut inside = 0u32;
    if i32::cast_from(x.floor()) == 2 * cx + 1 && i32::cast_from(y.floor()) == 2 * cy + 1 {
        inside = 1u32;
    }
    inside
}

#[cube]
fn spawn_variant(variant: u32, key: u32, state: &mut [f32], base: usize) {
    resident::start_row(key, state, base, WIDTH);
    let sx = place(key, 0u32, 0u32);
    let sy = place(key, 0u32, 2u32);
    state[base + X] = f32::cast_from(2 * sx + 1) + 0.5f32;
    state[base + Y] = f32::cast_from(2 * sy + 1) + 0.5f32;
    state[base + HEADING] = resident::unit(resident::hash3(key, SALT_PLACE, 3u32)) * TAU - PI;
    if variant == RECALL {
        state[base + FLAG] = CUE_STEPS;
        state[base + CUE] = f32::cast_from(resident::hash3(key, SALT_PLACE, 4u32) & 1u32);
    }
}

#[cube]
fn advance_variant(
    variant: u32,
    params: &[f32],
    p: usize,
    state: &[f32],
    choice: u32,
    next: &mut [f32],
    base: usize,
) -> f32 {
    let key = resident::key_at(state, base);
    let mut heading = state[base + HEADING];
    let mut x = state[base + X];
    let mut y = state[base + Y];
    if choice == 0u32 {
        let speed = params[p + P_FORWARD];
        let nx = x + heading.cos() * speed;
        if blocked(key, nx, y) == 0u32 {
            x = nx;
        }
        let ny = y + heading.sin() * speed;
        if blocked(key, x, ny) == 0u32 {
            y = ny;
        }
    } else {
        let turn = params[p + P_TURN];
        heading += select(choice == 1u32, turn, 0.0f32 - turn);
        if heading > PI {
            heading -= TAU;
        } else if heading < -PI {
            heading += TAU;
        }
    }
    next[base + X] = x;
    next[base + Y] = y;
    next[base + HEADING] = heading;
    next[base + 3] = state[base + 3] + 1.0f32;
    let mut reward = 0.0f32 - params[p + P_STEP_COST];
    let sx = place(key, 0u32, 0u32);
    let sy = place(key, 0u32, 2u32);
    let a = special(key, 1u32, 4i32, 0i32, sx, sy);
    let b = special(key, 2u32, 0i32, 4i32, sx, sy);
    let ax = a % CELLS;
    let ay = a / CELLS;
    let bx = b % CELLS;
    let by = b / CELLS;
    let at_a = at_cell(x, y, ax, ay);
    let at_b = at_cell(x, y, bx, by);
    if variant == BEACON {
        if at_a == 1u32 {
            next[base] = 1.0f32;
            reward += 1.0f32;
        }
    } else if variant == KEYS {
        let held = state[base + FLAG] > 0.5f32;
        if held {
            if at_b == 1u32 {
                next[base] = 1.0f32;
                reward += 1.0f32;
            }
        } else if at_a == 1u32 {
            next[base + FLAG] = 1.0f32;
            reward += params[p + P_BONUS];
        }
    } else {
        next[base + FLAG] = resident::clampf(state[base + FLAG] - 1.0f32, 0.0f32, CUE_STEPS);
        let named_is_a = state[base + CUE] < 0.5f32;
        let at_named = select(named_is_a, at_a, at_b);
        let at_other = select(named_is_a, at_b, at_a);
        if at_named == 1u32 {
            next[base] = 1.0f32;
            reward += 1.0f32;
        } else if at_other == 1u32 {
            next[base] = 1.0f32;
            reward -= params[p + P_BONUS];
        }
    }
    reward
}

/// The host [`crate::device_tasks::maze::observe`]: one DDA ray per column.
#[cube]
fn observe_variant(variant: u32, state: &[f32], base: usize, out: &mut [f32], o: usize) {
    let key = resident::key_at(state, base);
    let x = state[base + X];
    let y = state[base + Y];
    let heading = state[base + HEADING];
    let dx = heading.cos();
    let dy = heading.sin();
    let sx = place(key, 0u32, 0u32);
    let sy = place(key, 0u32, 2u32);
    let a = special(key, 1u32, 4i32, 0i32, sx, sy);
    let b = special(key, 2u32, 0i32, 4i32, sx, sy);
    let ax = a % CELLS;
    let ay = a / CELLS;
    let bx = b % CELLS;
    let by = b / CELLS;
    let held = state[base + FLAG] > 0.5f32;
    let cued = variant == RECALL && state[base + FLAG] > 0.5f32;
    let cue_red = state[base + CUE] < 0.5f32;
    let plane = VIEW * VIEW;
    for column in 0..VIEW {
        let camera = 2.0f32 * (f32::cast_from(column) + 0.5f32) / f32::cast_from(VIEW) - 1.0f32;
        let rx = dx + dy * PLANE * camera;
        let ry = dy - dx * PLANE * camera;
        let delta_x = select(rx == 0.0f32, 1.0e30f32, (1.0f32 / rx).abs());
        let delta_y = select(ry == 0.0f32, 1.0e30f32, (1.0f32 / ry).abs());
        let mut mx = i32::cast_from(x.floor());
        let mut my = i32::cast_from(y.floor());
        let step_x = select(rx < 0.0f32, -1i32, 1i32);
        let step_y = select(ry < 0.0f32, -1i32, 1i32);
        let mut side_x = select(
            rx < 0.0f32,
            (x - f32::cast_from(mx)) * delta_x,
            (f32::cast_from(mx) + 1.0f32 - x) * delta_x,
        );
        let mut side_y = select(
            ry < 0.0f32,
            (y - f32::cast_from(my)) * delta_y,
            (f32::cast_from(my) + 1.0f32 - y) * delta_y,
        );
        let mut horizontal = 0u32;
        let mut hit = 0u32;
        for _ in 0..MARCH {
            if hit == 0u32 {
                if side_x < side_y {
                    side_x += delta_x;
                    mx += step_x;
                    horizontal = 0u32;
                } else {
                    side_y += delta_y;
                    my += step_y;
                    horizontal = 1u32;
                }
                hit = wall(key, mx, my);
            }
        }
        let raw = select(horizontal == 1u32, side_y - delta_y, side_x - delta_x);
        let distance = select(raw > 1.0e-3f32, raw, 1.0e-3f32);
        // The wall colour: grey, or a special cell's colour when the wall borders it. The
        // first special wins, as the host's reversed scan leaves it.
        let mut r = 0.55f32;
        let mut g = 0.55f32;
        let mut b = 0.6f32;
        let a_tx = 2 * ax + 1;
        let a_ty = 2 * ay + 1;
        let b_tx = 2 * bx + 1;
        let b_ty = 2 * by + 1;
        let near_a = (mx - a_tx).abs() + (my - a_ty).abs() == 1;
        let near_b = (mx - b_tx).abs() + (my - b_ty).abs() == 1;
        if variant == BEACON {
            if near_a {
                r = 0.2f32;
                g = 0.9f32;
                b = 0.3f32;
            }
        } else if variant == KEYS {
            // Second special: the key (yellow) at A, or the exit's colour at B once held.
            let near_key = select(held, near_b, near_a);
            if near_key {
                r = select(held, 0.2f32, 0.95f32);
                g = select(held, 0.9f32, 0.85f32);
                b = select(held, 0.3f32, 0.1f32);
            }
            // First special: the exit at B, red while locked and green once open.
            if near_b {
                r = select(held, 0.2f32, 0.9f32);
                g = select(held, 0.9f32, 0.2f32);
                b = select(held, 0.3f32, 0.2f32);
            }
        } else if near_a || near_b {
            r = 0.95f32;
            g = 0.95f32;
            b = 0.95f32;
        }
        let shade = select(horizontal == 1u32, 0.75f32, 1.0f32) / (1.0f32 + 0.12f32 * distance);
        let height = f32::cast_from(VIEW) / distance;
        let top = 0.5f32 * f32::cast_from(VIEW) - 0.5f32 * height;
        let bottom = 0.5f32 * f32::cast_from(VIEW) + 0.5f32 * height;
        for row in 0..VIEW {
            let centre = f32::cast_from(row) + 0.5f32;
            let mut pr = 0.3f32;
            let mut pg = 0.25f32;
            let mut pb = 0.2f32;
            if cued && row < CUE_ROWS {
                pr = select(cue_red, 0.8f32, 0.1f32);
                pg = select(cue_red, 0.1f32, 0.2f32);
                pb = select(cue_red, 0.1f32, 0.85f32);
            } else if centre >= top && centre < bottom {
                pr = r * shade;
                pg = g * shade;
                pb = b * shade;
            } else if centre < 0.5f32 * f32::cast_from(VIEW) {
                pr = 0.15f32;
                pg = 0.15f32;
                pb = 0.2f32;
            }
            let at = o + row * VIEW + column;
            out[at] = resident::clampf(pr, 0.0f32, 1.0f32);
            out[at + plane] = resident::clampf(pg, 0.0f32, 1.0f32);
            out[at + 2 * plane] = resident::clampf(pb, 0.0f32, 1.0f32);
        }
    }
}

#[cube]
fn spawn_beacon(key: u32, state: &mut [f32], base: usize) {
    spawn_variant(BEACON, key, state, base);
}

#[cube]
fn advance_beacon(
    params: &[f32],
    p: usize,
    state: &[f32],
    choice: u32,
    next: &mut [f32],
    base: usize,
) -> f32 {
    advance_variant(BEACON, params, p, state, choice, next, base)
}

#[cube]
fn observe_beacon(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    observe_variant(BEACON, state, base, out, o);
}

#[cube]
fn spawn_keys(key: u32, state: &mut [f32], base: usize) {
    spawn_variant(KEYS, key, state, base);
}

#[cube]
fn advance_keys(
    params: &[f32],
    p: usize,
    state: &[f32],
    choice: u32,
    next: &mut [f32],
    base: usize,
) -> f32 {
    advance_variant(KEYS, params, p, state, choice, next, base)
}

#[cube]
fn observe_keys(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    observe_variant(KEYS, state, base, out, o);
}

#[cube]
fn spawn_recall(key: u32, state: &mut [f32], base: usize) {
    spawn_variant(RECALL, key, state, base);
}

#[cube]
fn advance_recall(
    params: &[f32],
    p: usize,
    state: &[f32],
    choice: u32,
    next: &mut [f32],
    base: usize,
) -> f32 {
    advance_variant(RECALL, params, p, state, choice, next, base)
}

#[cube]
fn observe_recall(state: &[f32], base: usize, out: &mut [f32], o: usize) {
    observe_variant(RECALL, state, base, out, o);
}

super::resident_task!(
    /// The beacon maze, resident on a CubeCL device (see the [module documentation](super)).
    ResidentMazeBeacon,
    WgpuResidentMazeBeacon,
    CpuResidentMazeBeacon,
    MazeBeacon,
    "MazeBeacon",
    kernels(maze_beacon_step, maze_beacon_classify, maze_beacon_pack),
    cube(spawn_beacon, advance_beacon, observe_beacon),
    discrete(3, VIEW, VIEW, 3)
);

super::resident_task!(
    /// The key-and-exit maze, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentMazeKeys,
    WgpuResidentMazeKeys,
    CpuResidentMazeKeys,
    MazeKeys,
    "MazeKeys",
    kernels(maze_keys_step, maze_keys_classify, maze_keys_pack),
    cube(spawn_keys, advance_keys, observe_keys),
    discrete(3, VIEW, VIEW, 3)
);

super::resident_task!(
    /// The cue-recall maze, resident on a CubeCL device (see the
    /// [module documentation](super)).
    ResidentMazeRecall,
    WgpuResidentMazeRecall,
    CpuResidentMazeRecall,
    MazeRecall,
    "MazeRecall",
    kernels(maze_recall_step, maze_recall_classify, maze_recall_pack),
    cube(spawn_recall, advance_recall, observe_recall),
    discrete(3, VIEW, VIEW, 3)
);
