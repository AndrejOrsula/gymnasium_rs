//! Tabletop games on bitboards with action masking: two-player board games against a built-in
//! opponent, and a tumbling block tower played solo or against one.
//!
//! Each row is a single-agent [`crate::masked::MaskedEnv`]: the agent moves, then the built-in
//! opponent replies inside the same step, so every observation is a position with the agent to
//! move. The opponent searches `opponent_depth` plies with alpha-beta negamax over the same
//! bitboards the rules use (`0` plays uniformly at random), breaks ties between equally scored
//! moves uniformly at random, and with probability `opponent_noise` plays a uniformly random
//! legal move instead, so one parameter set spans a curriculum from random play to a tactical
//! searcher. `agent_first_probability` draws who opens at each reset.
//!
//! The observation is two `0`/`1` planes (the agent's stones, then the opponent's, row-major from
//! the top-left corner) followed by the action mask. A win pays `+1`, a loss `-1` and a draw `0`
//! on the step that ends the game; every other step pays `0`, and an illegal move forfeits with
//! `illegal_reward`.
//!
//! These conventions are the two-player board games'. The block tower ([`block_tower`]) keeps
//! the masking and the forfeit but has its own observation, rewards (`+1` per standing move when
//! solo) and opponent, documented in its module.

pub mod block_tower;
pub mod four_in_a_row;
pub mod reversi;

pub use block_tower::{
    BLOCK_TOWER_ID, BlockTower, BlockTowerConfig, BlockTowerEnv, BlockTowerParams, BlockTowerState,
    TOWER_BLOCKS, TOWER_LEVELS, TOWER_SLOTS, TowerOutcome,
};
pub use four_in_a_row::{
    FOUR_IN_A_ROW_ID, FourInARow, FourInARowConfig, FourInARowEnv, FourInARowParams,
    FourInARowState,
};
pub use reversi::{REVERSI_ID, Reversi, ReversiConfig, ReversiEnv, ReversiParams, ReversiState};

use rand::rngs::StdRng;

/// One reset-option field per board cell, `cell_<index>` in row-major order from the top-left.
macro_rules! cell_names {
    ($($index:literal)*) => {
        &[$(concat!("cell_", $index)),*]
    };
}
pub(crate) use cell_names;

/// A cell value of a reset-option board: `0` empty, `1` the agent's stone, `2` the opponent's.
pub(crate) fn decode_cell(value: f64) -> Option<u8> {
    match value {
        0.0 => Some(0),
        1.0 => Some(1),
        2.0 => Some(2),
        _ => None,
    }
}

/// Score bound beyond every heuristic evaluation; decided games score past it.
pub(crate) const WIN_SCORE: i32 = 1 << 20;

/// The opponent's move: uniformly random with probability `noise` (or always at depth `0`),
/// otherwise uniformly among the moves the search scores best.
///
/// `legal` is the non-empty bit set of the opponent's legal moves and `score` the negamax value
/// of playing one, from the opponent's side, searched with a window whose lower bound is
/// `alpha`. Draws: one `f64` when `noise > 0` and `depth > 0`, then one index draw.
pub(crate) fn choose_move(
    legal: u64,
    depth: u32,
    noise: f64,
    order: &[usize],
    rng: &mut StdRng,
    mut score: impl FnMut(usize, i32) -> i32,
) -> usize {
    use rand::RngExt;

    debug_assert_ne!(legal, 0);
    if depth == 0 || (noise > 0.0 && rng.random_range(0.0..1.0) < noise) {
        return crate::masked::uniform_bit(legal, rng);
    }
    let mut best = i32::MIN;
    let mut ties = 0_u64;
    for &mv in order {
        if legal >> mv & 1 == 0 {
            continue;
        }
        // A fail-hard window whose floor is one below the best so far scores every move that
        // ties or beats it exactly, so the tie set is exact.
        let value = score(mv, best.saturating_sub(1).max(-WIN_SCORE * 4));
        if value > best {
            best = value;
            ties = 1 << mv;
        } else if value == best {
            ties |= 1 << mv;
        }
    }
    crate::masked::uniform_bit(ties, rng)
}
