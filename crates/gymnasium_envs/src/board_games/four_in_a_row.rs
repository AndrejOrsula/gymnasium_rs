//! Four-in-a-row on a vertical 6 x 7 board against a built-in searching opponent.
//!
//! Players drop stones into one of seven columns; a stone falls to the lowest empty cell. Four
//! of one player's stones in a line (vertical, horizontal or diagonal) win; a full board with no
//! line is a draw. Action `c` drops the agent's stone into column `c` (`0` is the left column);
//! it is legal while that column has an empty cell and the game is not decided.
//!
//! The position is two `u64` bitboards, one bit per cell in column-major order with a sentinel
//! bit above each column (bit `7 * column + height`), so dropping a stone is one addition, a win
//! test is four shift-and pairs, and the opponent's evaluation counts open threats (empty cells
//! that would complete a line) with a dozen shifts instead of scanning the 69 lines.
//!
//! Observation `Box([91])` in `[0, 1]`: the agent's plane and the opponent's plane (42 cells
//! each, row-major from the top-left), then the 7-column action mask.

use std::array;

use gymnasium_core::{
    GymnasiumError, GymnasiumResult, Info, InfoValue, Primitive, Registry, Scene,
};
use rand::rngs::StdRng;

use super::{WIN_SCORE, cell_names, choose_move};
use crate::masked;
use crate::masked::{MaskedConfig, MaskedEnv, MaskedTask};
use crate::task_params::{ResetState, task_params};

/// Registration ID of the four-in-a-row row.
pub const FOUR_IN_A_ROW_ID: &str = "rs/board_games/four_in_a_row";

const NAME: &str = "FourInARow";
const ROWS: usize = 6;
const COLUMNS: usize = 7;
const CELLS: usize = ROWS * COLUMNS;
/// Bits per column: the playable cells plus the always-empty sentinel above them.
const STRIDE: usize = ROWS + 1;
/// The bottom cell of every column.
const BOTTOM: u64 = {
    let mut mask = 0;
    let mut column = 0;
    while column < COLUMNS {
        mask |= 1 << (column * STRIDE);
        column += 1;
    }
    mask
};
/// Every playable cell.
const BOARD: u64 = BOTTOM * ((1 << ROWS) - 1);
/// Columns searched centre-out, which lets alpha-beta cut early.
const ORDER: [usize; COLUMNS] = [3, 2, 4, 1, 5, 0, 6];

task_params! {
    /// Four-in-a-row opponent and reward parameters.
    FourInARowParams {
        /// Plies the opponent searches; `0` plays uniformly random legal moves.
        opponent_depth: u32 = (I64, 2, (0.0, 6.0), (0.0, 4.0), Dynamic, "plies the opponent searches; 0 plays uniformly at random"),
        /// Probability the opponent plays a uniformly random legal move instead of searching.
        opponent_noise: f64 = (F64, 0.0, (0.0, 1.0), (0.0, 0.5), Dynamic, "probability the opponent plays a random legal move instead of searching"),
        /// Probability the agent drops the first stone of an episode.
        agent_first_probability: f64 = (F64, 0.5, (0.0, 1.0), (0.0, 1.0), Dynamic, "probability the agent opens the game"),
        /// Reward of a step whose illegal move forfeits the game.
        illegal_reward: f64 = (F64, -1.0, (-1.0, 0.0), (-1.0, 0.0), Dynamic, "reward of a forfeiting illegal move"),
    }
}

/// A four-in-a-row position with the agent to move: one bitboard per player (bit
/// `7 * column + height`, height `0` at the bottom).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FourInARowState {
    /// The agent's stones.
    pub agent: u64,
    /// The opponent's stones.
    pub opponent: u64,
}

impl FourInARowState {
    /// The empty board.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            agent: 0,
            opponent: 0,
        }
    }

    /// The position whose cells (row-major from the top-left, `0` empty, `1` agent, `2`
    /// opponent) are `cells`, without checking it.
    #[must_use]
    pub fn from_cells(cells: &[u8; CELLS]) -> Self {
        let mut state = Self::empty();
        for (index, cell) in cells.iter().enumerate() {
            let bit = cell_bit(index);
            match cell {
                1 => state.agent |= bit,
                2 => state.opponent |= bit,
                _ => {}
            }
        }
        state
    }

    /// The cells, row-major from the top-left: `0` empty, `1` agent, `2` opponent.
    #[must_use]
    pub fn cells(&self) -> [u8; CELLS] {
        array::from_fn(|index| {
            let bit = cell_bit(index);
            u8::from(self.agent & bit != 0) + 2 * u8::from(self.opponent & bit != 0)
        })
    }

    /// Whether the agent has four in a line.
    #[must_use]
    pub fn agent_won(&self) -> bool {
        has_four(self.agent)
    }

    /// Whether the opponent has four in a line.
    #[must_use]
    pub fn opponent_won(&self) -> bool {
        has_four(self.opponent)
    }

    /// Whether the game is decided or drawn.
    #[must_use]
    pub fn is_over(&self) -> bool {
        self.agent_won() || self.opponent_won() || (self.agent | self.opponent) == BOARD
    }

    /// Check that the position is reachable with the agent to move: no floating stone, stone
    /// counts that alternate from either opener, and at most one decided line owner. With
    /// `allow_over == false` the game must also still be open.
    fn check(&self, allow_over: bool) -> Result<(), &'static str> {
        let occupied = self.agent | self.opponent;
        if self.agent & self.opponent != 0 || occupied & !BOARD != 0 {
            return Err("cells must be 0, 1 or 2");
        }
        // Each column's stones form one run up from the bottom.
        for column in 0..COLUMNS {
            let stack = (occupied >> (column * STRIDE)) & ((1 << ROWS) - 1);
            if stack & (stack + 1) != 0 {
                return Err("a stone floats above an empty cell");
            }
        }
        let (agent, opponent) = (self.agent.count_ones(), self.opponent.count_ones());
        // A finished game may also end on the agent's winning stone: one more agent stone.
        let agent_just_won = allow_over && agent == opponent + 1 && self.agent_won();
        if agent != opponent && agent + 1 != opponent && !agent_just_won {
            return Err(
                "the agent must be to move: equal stone counts, or one more opponent stone",
            );
        }
        if self.agent_won() && self.opponent_won() {
            return Err("both players have four in a line");
        }
        if !allow_over && self.is_over() {
            return Err("the game is already over");
        }
        Ok(())
    }
}

/// The bit of row-major cell `index` (row `0` at the top).
const fn cell_bit(index: usize) -> u64 {
    let (row, column) = (index / COLUMNS, index % COLUMNS);
    1 << (column * STRIDE + (ROWS - 1 - row))
}

/// Whether `stones` hold four in a line: vertical (shift 1), horizontal (7) and both diagonals
/// (6 and 8). The sentinel bits stay empty, so no line wraps between columns.
const fn has_four(stones: u64) -> bool {
    let shifts = [1, STRIDE, STRIDE - 1, STRIDE + 1];
    let mut index = 0;
    while index < shifts.len() {
        let shift = shifts[index];
        let pairs = stones & (stones >> shift);
        if pairs & (pairs >> (2 * shift)) != 0 {
            return true;
        }
        index += 1;
    }
    false
}

/// Empty cells that would complete a line for `stones` (whether or not they are playable yet).
const fn threats(stones: u64, occupied: u64) -> u64 {
    // Vertical: three stacked stones threaten the cell above them.
    let mut spots = (stones << 1) & (stones << 2) & (stones << 3);
    let shifts = [STRIDE, STRIDE - 1, STRIDE + 1];
    let mut index = 0;
    while index < shifts.len() {
        let shift = shifts[index];
        let pair = (stones << shift) & (stones << (2 * shift));
        spots |= pair & (stones << (3 * shift));
        spots |= pair & (stones >> shift);
        let pair = (stones >> shift) & (stones >> (2 * shift));
        spots |= pair & (stones << shift);
        spots |= pair & (stones >> (3 * shift));
        index += 1;
    }
    spots & BOARD & !occupied
}

/// Columns with an empty cell.
const fn open_columns(occupied: u64) -> u64 {
    let mut columns = 0;
    let mut column = 0;
    while column < COLUMNS {
        if occupied & (1 << (column * STRIDE + ROWS - 1)) == 0 {
            columns |= 1 << column;
        }
        column += 1;
    }
    columns
}

/// The cell a stone dropped into `column` lands on.
const fn landing(occupied: u64, column: usize) -> u64 {
    let column_mask = ((1 << ROWS) - 1) << (column * STRIDE);
    (occupied + (1 << (column * STRIDE))) & column_mask & !occupied
}

/// Heuristic value for the side to move (`own`): open threats count four times the stones in
/// the centre column, so it prefers lines it can still finish.
fn evaluate(own: u64, other: u64) -> i32 {
    const CENTRE: u64 = ((1 << ROWS) - 1) << (3 * STRIDE);
    let occupied = own | other;
    let threat_balance = threats(own, occupied).count_ones().cast_signed()
        - threats(other, occupied).count_ones().cast_signed();
    let centre_balance =
        (own & CENTRE).count_ones().cast_signed() - (other & CENTRE).count_ones().cast_signed();
    4 * threat_balance + centre_balance
}

/// Negamax value of the position for `own`, the side to move, after `other` just moved.
fn negamax(own: u64, other: u64, depth: u32, mut alpha: i32, beta: i32) -> i32 {
    if has_four(other) {
        // A sooner loss (more depth left) is worse.
        return -(WIN_SCORE + depth.cast_signed());
    }
    let occupied = own | other;
    if occupied == BOARD {
        return 0;
    }
    if depth == 0 {
        return evaluate(own, other);
    }
    let open = open_columns(occupied);
    let mut best = -WIN_SCORE * 2;
    for column in ORDER {
        if open >> column & 1 == 0 {
            continue;
        }
        let value = -negamax(
            other,
            own | landing(occupied, column),
            depth - 1,
            -beta,
            -alpha,
        );
        best = best.max(value);
        alpha = alpha.max(value);
        if alpha >= beta {
            break;
        }
    }
    best
}

/// The opponent's column for the position where `own` (the opponent) is to move.
fn opponent_move(params: &FourInARowParams, own: u64, other: u64, rng: &mut StdRng) -> usize {
    let occupied = own | other;
    let depth = params.opponent_depth;
    choose_move::choose_move(
        open_columns(occupied),
        depth,
        params.opponent_noise,
        &ORDER,
        rng,
        |column, alpha| {
            -negamax(
                other,
                own | landing(occupied, column),
                depth - 1,
                -WIN_SCORE * 4,
                -alpha,
            )
        },
    )
}

/// The four-in-a-row task marker; see [`FourInARowEnv`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FourInARow;

/// Four-in-a-row against a built-in opponent: `Discrete(7)` columns, `Box([91])` observation
/// whose last 7 values are the action mask, reward in `[-1, 1]`.
pub type FourInARowEnv = MaskedEnv<FourInARow>;
/// Construction options for [`FourInARowEnv`].
pub type FourInARowConfig = MaskedConfig<FourInARow>;

impl ResetState for FourInARowState {
    type Params = FourInARowParams;
    const ENV_NAME: &'static str = NAME;
    const FIELD_NAMES: &'static [&'static str] = cell_names!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33
        34 35 36 37 38 39 40 41
    );

    fn from_fields(values: &[f64]) -> Option<Self> {
        if values.len() != CELLS {
            return None;
        }
        let mut cells = [0; CELLS];
        for (cell, value) in cells.iter_mut().zip(values) {
            // An invalid cell value decodes as an impossible overlap, which `validate` names.
            *cell = choose_move::decode_cell(*value).unwrap_or(3);
        }
        let mut state = Self::from_cells(&cells);
        if cells.contains(&3) {
            state.agent = BOARD;
            state.opponent = BOARD;
        }
        Some(state)
    }

    fn validate(&self, _params: &FourInARowParams) -> GymnasiumResult<()> {
        self.check(false).map_err(|reason| {
            GymnasiumError::InvalidConfigError(format!("{NAME} initial_state: {reason}"))
        })
    }
}

impl MaskedTask for FourInARow {
    type Params = FourInARowParams;
    type State = FourInARowState;

    const ID: &'static str = FOUR_IN_A_ROW_ID;
    const NAME: &'static str = NAME;
    const NUM_ACTIONS: usize = COLUMNS;
    const FEATURE_LEN: usize = 2 * CELLS;
    const OBSERVATION_SHAPE: &'static [usize] = &[2 * CELLS + COLUMNS];
    const MAX_EPISODE_STEPS: u64 = 50;
    // Release-build cloud-host host-batch timing (8 lanes, one thread, legal random actions),
    // 2026-11-04, where CartPole ran 72 ns against its 19 ns; not a reference-host record. Sizes
    // splits only.
    const LANE_STEP_NS: u64 = 1_100;
    const REWARD_RANGE: (Option<f64>, Option<f64>) = (Some(-1.0), Some(1.0));
    const FRAME_RATE: u32 = 4;
    const RENDER_SIZE: (usize, usize) = (490, 420);

    fn illegal_reward(params: &FourInARowParams, _state: &Self::State) -> f64 {
        params.illegal_reward
    }

    /// One uniform draw decides the opener; when it is the opponent, its first move follows.
    fn sample(params: &FourInARowParams, rng: &mut StdRng) -> FourInARowState {
        use rand::RngExt;

        let mut state = FourInARowState::empty();
        if rng.random_range(0.0..1.0) >= params.agent_first_probability {
            let column = opponent_move(params, 0, 0, rng);
            state.opponent = landing(0, column);
        }
        state
    }

    fn legal_actions(_params: &FourInARowParams, state: &FourInARowState) -> u128 {
        if state.is_over() {
            0
        } else {
            u128::from(open_columns(state.agent | state.opponent))
        }
    }

    fn advance(
        params: &FourInARowParams,
        state: &FourInARowState,
        column: usize,
        rng: &mut StdRng,
    ) -> (FourInARowState, f64) {
        let mut next = *state;
        next.agent |= landing(state.agent | state.opponent, column);
        if next.agent_won() {
            return (next, 1.0);
        }
        if next.agent | next.opponent == BOARD {
            return (next, 0.0);
        }
        let reply = opponent_move(params, next.opponent, next.agent, rng);
        next.opponent |= landing(next.agent | next.opponent, reply);
        (next, if next.opponent_won() { -1.0 } else { 0.0 })
    }

    fn write_features(_params: &FourInARowParams, state: &FourInARowState, out: &mut [f32]) {
        let (agent, opponent) = out.split_at_mut(CELLS);
        for index in 0..CELLS {
            let bit = cell_bit(index);
            agent[index] = f32::from(u8::from(state.agent & bit != 0));
            opponent[index] = f32::from(u8::from(state.opponent & bit != 0));
        }
    }

    fn info(_params: &FourInARowParams, state: &FourInARowState, info: &mut Info) {
        if state.is_over() {
            let outcome = i64::from(state.agent_won()) - i64::from(state.opponent_won());
            info.insert("outcome", InfoValue::I64(outcome));
        }
    }

    fn text(_params: &FourInARowParams, state: &FourInARowState) -> String {
        let mut text = format!("{NAME} (X agent, O opponent)\n");
        for row in state.cells().chunks(COLUMNS) {
            text.extend(row.iter().map(|cell| match cell {
                1 => 'X',
                2 => 'O',
                _ => '.',
            }));
            text.push('\n');
        }
        text.push_str("0123456\n");
        text
    }

    fn scene(_params: &FourInARowParams, state: &FourInARowState) -> Scene {
        let aspect = COLUMNS as f32 / ROWS as f32;
        // The board fills 95% of the frame, leaving the background visible around it.
        let cell_width = 1.9 / COLUMNS as f32;
        let cell_height = 1.9 / ROWS as f32;
        let mut primitives = vec![Primitive::Rect {
            x: 0.0,
            y: 0.0,
            width: 1.9,
            height: 1.9,
            color: [40, 80, 170, 255],
        }];
        for (index, cell) in state.cells().iter().enumerate() {
            let (row, column) = (index / COLUMNS, index % COLUMNS);
            primitives.push(Primitive::Circle {
                x: -0.95 + (column as f32 + 0.5) * cell_width,
                y: 0.95 - (row as f32 + 0.5) * cell_height,
                radius: 0.4 * cell_height,
                color: match cell {
                    1 => [235, 90, 55, 255],
                    2 => [245, 205, 60, 255],
                    _ => [20, 30, 60, 255],
                },
            });
        }
        Scene {
            primitives,
            aspect_ratio: aspect,
        }
    }

    fn state_from_features(
        _params: &FourInARowParams,
        features: &[f32],
    ) -> Option<FourInARowState> {
        let mut cells = [0; CELLS];
        for (index, cell) in cells.iter_mut().enumerate() {
            *cell = match (features[index], features[CELLS + index]) {
                (0.0, 0.0) => 0,
                (1.0, 0.0) => 1,
                (0.0, 1.0) => 2,
                _ => return None,
            };
        }
        let state = FourInARowState::from_cells(&cells);
        state.check(true).ok().map(|()| state)
    }
}

/// Stateless scene entry point: the position an observation encodes, or `None` for a malformed
/// or unreachable observation.
#[must_use]
pub fn scene_from_observation(observation: &[f32], params: Option<&[f64]>) -> Option<Scene> {
    FourInARowEnv::scene_from_observation(observation, params)
}

/// Register [`FourInARowEnv`] under [`FOUR_IN_A_ROW_ID`].
///
/// # Errors
///
/// Returns [`GymnasiumError::RegistrationError`] if the ID is already registered.
pub fn register(registry: &mut Registry) -> GymnasiumResult<()> {
    masked::register_task::<FourInARow>(registry)
}

#[cfg(test)]
mod tests {
    use rand::SeedableRng;

    use super::*;

    fn state(rows: [&str; ROWS]) -> FourInARowState {
        let mut cells = [0; CELLS];
        for (row, line) in rows.iter().enumerate() {
            for (column, symbol) in line.chars().enumerate() {
                cells[row * COLUMNS + column] = match symbol {
                    'X' => 1,
                    'O' => 2,
                    _ => 0,
                };
            }
        }
        FourInARowState::from_cells(&cells)
    }

    #[test]
    fn cells_round_trip_and_landing_stacks() {
        let position = state([
            ".......", ".......", ".......", "...O...", "...X...", "..XOO..",
        ]);
        assert_eq!(FourInARowState::from_cells(&position.cells()), position);
        let occupied = position.agent | position.opponent;
        assert_eq!(landing(occupied, 3), cell_bit(2 * COLUMNS + 3));
        assert_eq!(landing(occupied, 0), cell_bit(5 * COLUMNS));
        assert!(position.check(false).is_ok());
    }

    #[test]
    fn lines_in_every_direction_win_and_no_line_wraps() {
        let vertical = state([
            ".......", ".......", "X......", "X......", "X......", "X......",
        ]);
        let horizontal = state([
            ".......", ".......", ".......", ".......", ".......", "...XXXX",
        ]);
        let rising = state([
            ".......", ".......", "...X...", "..X....", ".X.....", "X......",
        ]);
        let falling = state([
            ".......", ".......", "X......", ".X.....", "..X....", "...X...",
        ]);
        for position in [vertical, horizontal, rising, falling] {
            assert!(position.agent_won(), "{position:?}");
        }
        // Three at the top of one column and one at the bottom of the next is not a line.
        let wrapped = state([
            "X......", "X......", "X......", ".......", ".......", ".X.....",
        ]);
        assert!(!has_four(wrapped.agent));
    }

    #[test]
    fn floating_stones_and_impossible_counts_are_refused() {
        let floating = state([
            ".......", ".......", ".......", ".......", "X......", ".......",
        ]);
        assert!(floating.check(true).is_err());
        let counts = state([
            ".......", ".......", ".......", ".......", ".......", "XX.....",
        ]);
        assert!(counts.check(true).is_err());
    }

    /// An agent that opened and won holds one stone more: the finished position is drawable
    /// (`scene_from_observation` accepts finished games), but reset cannot start from it.
    #[test]
    fn a_win_on_the_agents_extra_stone_is_a_finished_position() {
        let won = state([
            ".......", ".......", ".......", ".......", "OOO....", "XXXX...",
        ]);
        assert!(won.agent_won());
        assert!(won.check(true).is_ok());
        assert!(won.check(false).is_err());
        let params = FourInARowParams::default();
        let mut features = vec![0.0; 2 * CELLS];
        FourInARow::write_features(&params, &won, &mut features);
        assert_eq!(
            FourInARow::state_from_features(&params, &features),
            Some(won)
        );
    }

    #[test]
    fn the_searcher_takes_a_win_and_blocks_a_threat() {
        let params = FourInARowParams::default();
        let mut rng = StdRng::seed_from_u64(1);
        // The opponent (O) to move with three in the bottom row: it completes the line.
        let winning = state([
            ".......", ".......", ".......", ".......", "XX.....", "XXOOO..",
        ]);
        let column = opponent_move(&params, winning.opponent, winning.agent, &mut rng);
        assert_eq!(column, 5);
        // The agent threatens column 3; a depth-2 opponent blocks it.
        let threat = state([
            ".......", ".......", ".......", "...X...", "...X..O", "...X..O",
        ]);
        let column = opponent_move(&params, threat.opponent, threat.agent, &mut rng);
        assert_eq!(column, 3);
    }

    #[test]
    fn threats_find_the_completing_cells() {
        let open_three = state([
            ".......", ".......", ".......", ".......", ".......", ".XXX...",
        ]);
        let spots = threats(open_three.agent, open_three.agent);
        assert_eq!(spots, cell_bit(5 * COLUMNS) | cell_bit(5 * COLUMNS + 4));
    }
}
