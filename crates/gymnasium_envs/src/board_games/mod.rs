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

/// One reset-option field per board cell, `cell_<index>` in row-major order from the top-left.
macro_rules! cell_names {
    ($($index:literal)*) => {
        &[$(concat!("cell_", $index)),*]
    };
}
pub(crate) use cell_names;

mod choose_move;
pub(crate) use choose_move::{WIN_SCORE, choose_move, decode_cell};
