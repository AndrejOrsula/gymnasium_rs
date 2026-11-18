//! Reversi on an 8 x 8 board against a built-in searching opponent.
//!
//! The classic disc-flipping game: a move places a disc so that it brackets one or more straight
//! lines of the opponent's discs between it and another of the mover's discs, and every
//! bracketed disc flips. A player with no such move passes; the game ends when neither player
//! can move, and the player with more discs wins. Black opens from the four centre discs.
//!
//! Action `8 * row + column` (row `0` at the top) places a disc; action `64` passes and is legal
//! exactly when no placement is. Each position is two `u64` bitboards (bit `8 * row + column`):
//! move generation and flips run as Kogge-Stone-style shift-and-mask fills over the eight
//! directions, so a whole move list costs a few dozen word operations. The opponent's search
//! scores positions by a square-weight table (corners high, the squares next to them
//! low), folded into seven masks and popcounts, plus mobility.
//!
//! Observation `Box([193])` in `[0, 1]`: the agent's plane and the opponent's plane (64 cells
//! each), then the 65-action mask.

use std::array;

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{WIN_SCORE, cell_names, choose_move};
use crate::masked;
use crate::masked::{MaskedConfig, MaskedEnv, MaskedTask};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the Reversi row.
pub const REVERSI_ID: &str = "rs/board_games/reversi";

const NAME: &str = "Reversi";
const SIDE: usize = 8;
const CELLS: usize = SIDE * SIDE;
/// The pass action.
pub const PASS: usize = CELLS;
/// Every cell except column 0 (the target of an eastward shift must not wrap into it).
const NOT_WEST_EDGE: u64 = 0xfefe_fefe_fefe_fefe;
/// Every cell except column 7.
const NOT_EAST_EDGE: u64 = 0x7f7f_7f7f_7f7f_7f7f;
/// The four centre cells every game starts on.
const CENTRE: u64 = (1 << 27) | (1 << 28) | (1 << 35) | (1 << 36);
/// Search order: corners, then edges, then the rest, the order alpha-beta cuts best on.
const ORDER: [usize; CELLS] = {
    let mut order = [0; CELLS];
    let mut filled = 0;
    let mut rank = 0;
    while rank < 4 {
        let mut cell = 0;
        while cell < CELLS {
            let (row, column) = (cell / SIDE, cell % SIDE);
            let edge = (row == 0 || row == SIDE - 1) as usize
                + (column == 0 || column == SIDE - 1) as usize;
            let cell_rank = match edge {
                2 => 0,
                1 => 1,
                _ => {
                    if row == 1 || row == SIDE - 2 || column == 1 || column == SIDE - 2 {
                        3
                    } else {
                        2
                    }
                }
            };
            if cell_rank == rank {
                order[filled] = cell;
                filled += 1;
            }
            cell += 1;
        }
        rank += 1;
    }
    order
};
/// Square weights: corners high, the cells beside them low, edges mildly high.
#[rustfmt::skip]
const TABLE: [i32; CELLS] = [
    100, -20,  10,   5,   5,  10, -20, 100,
    -20, -50,  -2,  -2,  -2,  -2, -50, -20,
     10,  -2,  -1,  -1,  -1,  -1,  -2,  10,
      5,  -2,  -1,  -1,  -1,  -1,  -2,   5,
      5,  -2,  -1,  -1,  -1,  -1,  -2,   5,
     10,  -2,  -1,  -1,  -1,  -1,  -2,  10,
    -20, -50,  -2,  -2,  -2,  -2, -50, -20,
    100, -20,  10,   5,   5,  10, -20, 100,
];

/// The cells [`TABLE`] gives `weight`.
const fn weight_mask(weight: i32) -> u64 {
    let mut mask = 0;
    let mut cell = 0;
    while cell < CELLS {
        if TABLE[cell] == weight {
            mask |= 1 << cell;
        }
        cell += 1;
    }
    mask
}

/// [`TABLE`] folded into one mask per distinct weight, so evaluation is seven popcount pairs.
const WEIGHTS: [(i32, u64); 7] = [
    (100, weight_mask(100)),
    (-20, weight_mask(-20)),
    (-50, weight_mask(-50)),
    (10, weight_mask(10)),
    (5, weight_mask(5)),
    (-2, weight_mask(-2)),
    (-1, weight_mask(-1)),
];

task_params! {
    /// Reversi opponent and reward parameters.
    ReversiParams {
        /// Plies the opponent searches; `0` plays uniformly random legal moves.
        opponent_depth: u32 = (I64, 1, (0.0, 4.0), (0.0, 3.0), Dynamic, "plies the opponent searches; 0 plays uniformly at random"),
        /// Probability the opponent plays a uniformly random legal move instead of searching.
        opponent_noise: f64 = (F64, 0.0, (0.0, 1.0), (0.0, 0.5), Dynamic, "probability the opponent plays a random legal move instead of searching"),
        /// Probability the agent plays black (moves first) in an episode.
        agent_first_probability: f64 = (F64, 0.5, (0.0, 1.0), (0.0, 1.0), Dynamic, "probability the agent plays black and opens the game"),
        /// Reward of a step whose illegal move forfeits the game.
        illegal_reward: f64 = (F64, -1.0, (-1.0, 0.0), (-1.0, 0.0), Dynamic, "reward of a forfeiting illegal move"),
    }
}

/// A Reversi position with the agent to move: one bitboard per player (bit `8 * row + column`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReversiState {
    /// The agent's discs.
    pub agent: u64,
    /// The opponent's discs.
    pub opponent: u64,
}

impl ReversiState {
    /// The opening position with the agent playing black (to move).
    #[must_use]
    pub const fn opening() -> Self {
        Self {
            agent: (1 << 28) | (1 << 35),
            opponent: (1 << 27) | (1 << 36),
        }
    }

    /// The cells, row-major from the top-left: `0` empty, `1` agent, `2` opponent.
    #[must_use]
    pub fn cells(&self) -> [u8; CELLS] {
        array::from_fn(|cell| {
            u8::from(self.agent >> cell & 1 == 1) + 2 * u8::from(self.opponent >> cell & 1 == 1)
        })
    }

    /// The position whose cells are `cells`, without checking it.
    #[must_use]
    pub fn from_cells(cells: &[u8; CELLS]) -> Self {
        let mut state = Self {
            agent: 0,
            opponent: 0,
        };
        for (cell, value) in cells.iter().enumerate() {
            match value {
                1 => state.agent |= 1 << cell,
                2 => state.opponent |= 1 << cell,
                _ => {}
            }
        }
        state
    }

    /// The agent's placements.
    #[must_use]
    pub fn agent_moves(&self) -> u64 {
        moves(self.agent, self.opponent)
    }

    /// Whether neither player can move.
    #[must_use]
    pub fn is_over(&self) -> bool {
        moves(self.agent, self.opponent) == 0 && moves(self.opponent, self.agent) == 0
    }

    fn check(&self, allow_over: bool) -> Result<(), &'static str> {
        if self.agent & self.opponent != 0 {
            return Err("cells must be 0, 1 or 2");
        }
        if (self.agent | self.opponent) & CENTRE != CENTRE {
            return Err("the four centre cells must be occupied");
        }
        if !allow_over && self.is_over() {
            return Err("the game is already over");
        }
        Ok(())
    }
}

/// `bits` shifted one cell in direction `direction` (`0..8`: E, W, S, N, SE, SW, NE, NW), with
/// cells that would wrap across the board's side dropped.
const fn shift(bits: u64, direction: usize) -> u64 {
    match direction {
        0 => (bits << 1) & NOT_WEST_EDGE,
        1 => (bits >> 1) & NOT_EAST_EDGE,
        2 => bits << 8,
        3 => bits >> 8,
        4 => (bits << 9) & NOT_WEST_EDGE,
        5 => (bits << 7) & NOT_EAST_EDGE,
        6 => (bits >> 7) & NOT_WEST_EDGE,
        _ => (bits >> 9) & NOT_EAST_EDGE,
    }
}

/// Every placement legal for `own` against `other`: an empty cell at the end of a run of the
/// other side's discs that starts next to one of `own`'s.
const fn moves(own: u64, other: u64) -> u64 {
    let empty = !(own | other);
    let mut legal = 0;
    let mut direction = 0;
    while direction < 8 {
        let mut run = shift(own, direction) & other;
        let mut step = 0;
        while step < 5 {
            run |= shift(run, direction) & other;
            step += 1;
        }
        legal |= shift(run, direction) & empty;
        direction += 1;
    }
    legal
}

/// The discs of `other` that a disc placed by `own` at `placed` (one bit) flips.
const fn flips(own: u64, other: u64, placed: u64) -> u64 {
    let mut flipped = 0;
    let mut direction = 0;
    while direction < 8 {
        let mut line = 0;
        let mut cursor = shift(placed, direction);
        while cursor & other != 0 {
            line |= cursor;
            cursor = shift(cursor, direction);
        }
        if cursor & own != 0 {
            flipped |= line;
        }
        direction += 1;
    }
    flipped
}

/// `(own, other)` after `own` places at `cell`.
const fn play(own: u64, other: u64, cell: usize) -> (u64, u64) {
    let placed = 1 << cell;
    let flipped = flips(own, other, placed);
    (own | placed | flipped, other & !flipped)
}

fn evaluate(own: u64, other: u64) -> i32 {
    let mut score = 0;
    for (weight, cells) in WEIGHTS {
        score += weight
            * ((own & cells).count_ones().cast_signed()
                - (other & cells).count_ones().cast_signed());
    }
    let mobility =
        moves(own, other).count_ones().cast_signed() - moves(other, own).count_ones().cast_signed();
    score + 5 * mobility
}

/// Negamax value for `own`, the side to move.
fn negamax(own: u64, other: u64, depth: u32, mut alpha: i32, beta: i32, passed: bool) -> i32 {
    let legal = moves(own, other);
    if legal == 0 {
        if passed {
            // Neither side can move: the game is decided by the disc count.
            let margin = own.count_ones().cast_signed() - other.count_ones().cast_signed();
            return margin.signum() * WIN_SCORE + margin;
        }
        return -negamax(other, own, depth, -beta, -alpha, true);
    }
    if depth == 0 {
        return evaluate(own, other);
    }
    let mut best = -WIN_SCORE * 2;
    for cell in ORDER {
        if legal >> cell & 1 == 0 {
            continue;
        }
        let (own_after, other_after) = play(own, other, cell);
        let value = -negamax(other_after, own_after, depth - 1, -beta, -alpha, false);
        best = best.max(value);
        alpha = alpha.max(value);
        if alpha >= beta {
            break;
        }
    }
    best
}

/// The opponent's placement for the position where `own` (the opponent) is to move and has a
/// legal placement.
fn opponent_move(params: &ReversiParams, own: u64, other: u64, rng: &mut StdRng) -> usize {
    let depth = params.opponent_depth;
    choose_move::choose_move(
        moves(own, other),
        depth,
        params.opponent_noise,
        &ORDER,
        rng,
        |cell, alpha| {
            let (own_after, other_after) = play(own, other, cell);
            -negamax(
                other_after,
                own_after,
                depth - 1,
                -WIN_SCORE * 4,
                -alpha,
                false,
            )
        },
    )
}

/// The Reversi task marker; see [`ReversiEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Reversi;

/// Reversi against a built-in opponent: `Discrete(65)` (64 cells, then pass), `Box([193])`
/// observation whose last 65 values are the action mask, reward in `[-1, 1]`.
pub type ReversiEnv = MaskedEnv<Reversi>;
/// Construction options for [`ReversiEnv`].
pub type ReversiConfig = MaskedConfig<Reversi>;

impl ResetState for ReversiState {
    type Params = ReversiParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = cell_names!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33
        34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63
    );

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != CELLS {
            return None;
        }
        let mut cells = [0; CELLS];
        for (cell, value) in cells.iter_mut().zip(values) {
            *cell = choose_move::decode_cell(*value).unwrap_or(3);
        }
        let mut state = Self::from_cells(&cells);
        if cells.contains(&3) {
            // An invalid cell value decodes as an overlap, which `validate` names.
            state.agent = u64::MAX;
            state.opponent = u64::MAX;
        }
        Some(state)
    }

    fn validate(&self, _params: &ReversiParams) -> GymnasiumResult<()> {
        self.check(false).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

impl MaskedTask for Reversi {
    type Params = ReversiParams;
    type State = ReversiState;

    const ID: &'static str = REVERSI_ID;
    const NAME: &'static str = NAME;
    const NUM_ACTIONS: usize = CELLS + 1;
    const FEATURE_LEN: usize = 2 * CELLS;
    const OBSERVATION_SHAPE: &'static [usize] = &[3 * CELLS + 1];
    const MAX_EPISODE_STEPS: u64 = 100;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 2_400;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 4;
    const RENDER_SIZE: (usize, usize) = (480, 480);

    fn illegal_reward(params: &ReversiParams, _state: &Self::State) -> f64 {
        params.illegal_reward
    }

    /// One uniform draw decides the agent's colour; when it is white, black's opening follows.
    fn sample(params: &ReversiParams, rng: &mut StdRng) -> ReversiState {
        use rand::RngExt;

        let black = ReversiState::opening();
        if rng.random_range(0.0..1.0) < params.agent_first_probability {
            return black;
        }
        let cell = opponent_move(params, black.agent, black.opponent, rng);
        let (opponent, agent) = play(black.agent, black.opponent, cell);
        ReversiState { agent, opponent }
    }

    fn legal_actions(_params: &ReversiParams, state: &ReversiState) -> u128 {
        let placements = state.agent_moves();
        if placements != 0 {
            u128::from(placements)
        } else if moves(state.opponent, state.agent) != 0 {
            1 << PASS
        } else {
            0
        }
    }

    fn advance(
        params: &ReversiParams,
        state: &ReversiState,
        action: usize,
        rng: &mut StdRng,
    ) -> (ReversiState, f64) {
        let (agent, opponent) = if action == PASS {
            (state.agent, state.opponent)
        } else {
            play(state.agent, state.opponent, action)
        };
        let mut next = ReversiState { agent, opponent };
        if moves(next.opponent, next.agent) != 0 {
            let cell = opponent_move(params, next.opponent, next.agent, rng);
            let (opponent, agent) = play(next.opponent, next.agent, cell);
            next = ReversiState { agent, opponent };
        }
        let reward = if next.is_over() {
            let margin = i64::from(next.agent.count_ones()) - i64::from(next.opponent.count_ones());
            margin.signum() as f64
        } else {
            0.0
        };
        (next, reward)
    }

    fn write_features(_params: &ReversiParams, state: &ReversiState, out: &mut [f32]) {
        let (agent, opponent) = out.split_at_mut(CELLS);
        for cell in 0..CELLS {
            agent[cell] = f32::from(u8::from(state.agent >> cell & 1 == 1));
            opponent[cell] = f32::from(u8::from(state.opponent >> cell & 1 == 1));
        }
    }

    fn info(_params: &ReversiParams, state: &ReversiState, info: &mut Info) {
        info.insert(
            "agent_discs",
            InfoValue::I64(i64::from(state.agent.count_ones())),
        );
        info.insert(
            "opponent_discs",
            InfoValue::I64(i64::from(state.opponent.count_ones())),
        );
        if state.is_over() {
            let margin =
                i64::from(state.agent.count_ones()) - i64::from(state.opponent.count_ones());
            info.insert("outcome", InfoValue::I64(margin.signum()));
        }
    }

    fn text(_params: &ReversiParams, state: &ReversiState) -> String {
        let mut text = format!(
            "{NAME} (X agent {}, O opponent {})\n",
            state.agent.count_ones(),
            state.opponent.count_ones()
        );
        let legal = state.agent_moves();
        for (row, cells) in state.cells().chunks(SIDE).enumerate() {
            for (column, cell) in cells.iter().enumerate() {
                text.push(match cell {
                    1 => 'X',
                    2 => 'O',
                    _ if legal >> (row * SIDE + column) & 1 == 1 => '*',
                    _ => '.',
                });
            }
            text.push('\n');
        }
        text
    }

    fn scene(_params: &ReversiParams, state: &ReversiState) -> Scene {
        // The board fills 95% of the frame, leaving the background visible around it.
        let cell = 1.9 / SIDE as f32;
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [30, 120, 70, 255],
        }];
        for line in 1..SIDE {
            let offset = -0.95 + line as f32 * cell;
            let grid = [15, 70, 40, 255];
            primitives.push(Primitive::Line {
                x1: offset,
                y1: -0.95,
                x2: offset,
                y2: 0.95,
                width: 0.01,
                color: grid,
            });
            primitives.push(Primitive::Line {
                x1: -0.95,
                y1: offset,
                x2: 0.95,
                y2: offset,
                width: 0.01,
                color: grid,
            });
        }
        let legal = state.agent_moves();
        for (index, value) in state.cells().iter().enumerate() {
            let (row, column) = (index / SIDE, index % SIDE);
            let (x, y) = (
                -0.95 + (column as f32 + 0.5) * cell,
                0.95 - (row as f32 + 0.5) * cell,
            );
            let disc = match value {
                1 => Some(([25, 25, 30, 255], 0.4)),
                2 => Some(([235, 235, 225, 255], 0.4)),
                _ if legal >> index & 1 == 1 => Some(([235, 90, 55, 200], 0.1)),
                _ => None,
            };
            if let Some((color, radius)) = disc {
                primitives.push(Primitive::Circle {
                    x,
                    y,
                    radius: radius * cell,
                    color,
                });
            }
        }
        Scene {
            primitives,
            aspect_ratio: 1.0,
        }
    }

    fn state_from_features(_params: &ReversiParams, features: &[f32]) -> Option<ReversiState> {
        let mut cells = [0; CELLS];
        for (index, cell) in cells.iter_mut().enumerate() {
            *cell = match (features[index], features[CELLS + index]) {
                (0.0, 0.0) => 0,
                (1.0, 0.0) => 1,
                (0.0, 1.0) => 2,
                _ => return None,
            };
        }
        let state = ReversiState::from_cells(&cells);
        state.check(true).ok().map(|()| state)
    }
}

/// Stateless scene entry point: the position an observation encodes, or `None` for a malformed
/// observation.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    ReversiEnv::scene_from_observation(observation, params)
}

/// Register [`ReversiEnv`] under [`REVERSI_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    masked::register_task::<Reversi>(registry)
}

#[cfg(test)]
mod tests {
    use std::mem;

    use super::*;

    /// Moves and flips by walking each direction cell by cell, independent of the shift masks.
    fn naive_flips(own: u64, other: u64, cell: usize) -> u64 {
        let (row, column) = (
            i32::try_from(cell / SIDE).unwrap(),
            i32::try_from(cell % SIDE).unwrap(),
        );
        let mut flipped = 0;
        for (dr, dc) in [
            (0, 1),
            (0, -1),
            (1, 0),
            (-1, 0),
            (1, 1),
            (1, -1),
            (-1, 1),
            (-1, -1),
        ] {
            let mut line = 0;
            let (mut r, mut c) = (row + dr, column + dc);
            while (0..8).contains(&r) && (0..8).contains(&c) {
                let bit = 1_u64 << (r * 8 + c);
                if other & bit != 0 {
                    line |= bit;
                } else {
                    if own & bit != 0 {
                        flipped |= line;
                    }
                    break;
                }
                r += dr;
                c += dc;
            }
        }
        flipped
    }

    fn naive_moves(own: u64, other: u64) -> u64 {
        (0..CELLS)
            .filter(|cell| (own | other) >> cell & 1 == 0 && naive_flips(own, other, *cell) != 0)
            .fold(0, |legal, cell| legal | 1 << cell)
    }

    #[test]
    fn the_opening_has_the_four_classic_moves() {
        let opening = ReversiState::opening();
        // d3, c4, f5, e6 for black.
        let expected = (1 << 19) | (1 << 26) | (1 << 37) | (1 << 44);
        assert_eq!(opening.agent_moves(), expected);
    }

    #[test]
    fn shift_fills_match_a_cell_walk_over_random_games() {
        use rand::SeedableRng;

        let mut rng = StdRng::seed_from_u64(7);
        for _ in 0..200 {
            let (mut own, mut other) = (
                ReversiState::opening().agent,
                ReversiState::opening().opponent,
            );
            for _ in 0..60 {
                let legal = moves(own, other);
                assert_eq!(legal, naive_moves(own, other));
                if legal == 0 {
                    if moves(other, own) == 0 {
                        break;
                    }
                    mem::swap(&mut own, &mut other);
                    continue;
                }
                let cell = masked::uniform_bit(legal, &mut rng);
                assert_eq!(flips(own, other, 1 << cell), naive_flips(own, other, cell));
                let (own_after, other_after) = play(own, other, cell);
                assert_eq!(
                    (own_after | other_after).count_ones(),
                    (own | other).count_ones() + 1
                );
                own = other_after;
                other = own_after;
            }
        }
    }

    #[test]
    fn the_weight_masks_partition_the_board() {
        let mut covered = 0;
        for (_, cells) in WEIGHTS {
            assert_eq!(covered & cells, 0);
            covered |= cells;
        }
        assert_eq!(covered, u64::MAX);
        let mut seen = 0_u64;
        for cell in ORDER {
            seen |= 1 << cell;
        }
        assert_eq!(seen, u64::MAX);
    }

    #[test]
    fn a_searching_opponent_takes_an_available_corner() {
        use rand::SeedableRng;

        // The opponent (own) can take corner a1 (cell 0) by flipping b2's disc along the diagonal.
        let own = 1 << 18;
        let other = (1 << 9) | CENTRE & !(1 << 18);
        let mut rng = StdRng::seed_from_u64(3);
        let params = ReversiParams::default();
        assert_ne!(moves(own, other) & 1, 0);
        assert_eq!(opponent_move(&params, own, other, &mut rng), 0);
    }
}
