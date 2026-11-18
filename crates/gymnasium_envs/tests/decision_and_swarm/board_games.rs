//! The board games against naive rule engines: plain cell grids walked line by line, sharing no
//! code or representation with the rows' bitboards. Every published transition of many seeded
//! games must be the agent's move followed by one legal opponent reply (or a pass), the mask must
//! be the engine's legal set, and the reward must be the engine's verdict. The built-in opponent
//! must also play measurably better as its search deepens.

use gymnasium_core::Env;
use gymnasium_envs::{
    FourInARowConfig, FourInARowEnv, FourInARowParams, ReversiConfig, ReversiEnv, ReversiParams,
};
use std::array;
use std::cmp::Ordering;

use super::Mix;

const ROWS: usize = 6;
const COLUMNS: usize = 7;

/// A four-in-a-row grid, row 0 at the top: `0` empty, `1` agent, `2` opponent.
type Grid = [[u8; COLUMNS]; ROWS];

fn grid_of(observation: &[f32]) -> Grid {
    let mut grid = [[0; COLUMNS]; ROWS];
    for (row, cells) in grid.iter_mut().enumerate() {
        for (column, cell) in cells.iter_mut().enumerate() {
            let index = row * COLUMNS + column;
            *cell = match (observation[index], observation[42 + index]) {
                (0.0, 0.0) => 0,
                (1.0, 0.0) => 1,
                (0.0, 1.0) => 2,
                other => panic!("cell {index} encodes {other:?}"),
            };
        }
    }
    grid
}

fn wins(grid: &Grid, player: u8) -> bool {
    let at = |row: i32, column: i32| {
        usize::try_from(row)
            .ok()
            .zip(usize::try_from(column).ok())
            .is_some_and(|(row, column)| {
                row < ROWS && column < COLUMNS && grid[row][column] == player
            })
    };
    for row in 0..6 {
        for column in 0..7 {
            for (dr, dc) in [(0, 1), (1, 0), (1, 1), (1, -1)] {
                if (0..4).all(|k| at(row + k * dr, column + k * dc)) {
                    return true;
                }
            }
        }
    }
    false
}

fn full(grid: &Grid) -> bool {
    grid[0].iter().all(|cell| *cell != 0)
}

fn over(grid: &Grid) -> bool {
    wins(grid, 1) || wins(grid, 2) || full(grid)
}

fn legal_columns(grid: &Grid) -> Vec<bool> {
    (0..COLUMNS)
        .map(|column| !over(grid) && grid[0][column] == 0)
        .collect()
}

fn drop(grid: &Grid, column: usize, player: u8) -> Grid {
    let mut next = *grid;
    let row = (0..ROWS)
        .rev()
        .find(|row| next[*row][column] == 0)
        .expect("legal column");
    next[row][column] = player;
    next
}

#[test]
fn every_four_in_a_row_transition_is_a_legal_move_and_reply_with_the_engines_verdict() {
    for seed in 0..60_u64 {
        let params = FourInARowParams {
            opponent_depth: (seed % 4) as u32,
            opponent_noise: if seed % 5 == 0 { 0.5 } else { 0.0 },
            ..FourInARowParams::default()
        };
        let mut env = FourInARowEnv::new(
            FourInARowConfig::default()
                .with_seed(seed)
                .with_params(params),
        )
        .expect("environment");
        let reset = env.reset().expect("reset");
        let mut grid = grid_of(&super::values(&reset.observation));
        let stones: usize = grid.iter().flatten().filter(|cell| **cell != 0).count();
        assert!(stones <= 1, "seed {seed}: at most the opponent's opening");
        assert_eq!(super::mask_of(&reset.info), legal_columns(&grid));
        let mut mix = Mix(seed);
        loop {
            let column = mix.legal(&legal_columns(&grid));
            let step = env
                .step(FourInARowEnv::action(column).expect("action"))
                .expect("step");
            let next = grid_of(&super::values(&step.observation));
            let moved = drop(&grid, column, 1);
            let expected_reward = if wins(&moved, 1) {
                assert_eq!(next, moved, "seed {seed}: no reply after a win");
                1.0
            } else if full(&moved) {
                assert_eq!(next, moved, "seed {seed}: no reply on a full board");
                0.0
            } else {
                let replies: Vec<Grid> = (0..COLUMNS)
                    .filter(|reply| moved[0][*reply] == 0)
                    .map(|reply| drop(&moved, reply, 2))
                    .collect();
                assert!(replies.contains(&next), "seed {seed}: not a legal reply");
                if wins(&next, 2) { -1.0 } else { 0.0 }
            };
            assert_eq!(f64::from(step.reward), expected_reward, "seed {seed}");
            assert_eq!(step.terminated, over(&next), "seed {seed}");
            assert_eq!(
                super::mask_of(&step.info),
                legal_columns(&next),
                "seed {seed}"
            );
            if step.terminated {
                assert_eq!(super::float_of(&step.info, "outcome"), expected_reward);
                break;
            }
            grid = next;
        }
    }
}

/// The agent's share of `games` decided games: `+1` win, `-1` loss, `0` draw.
fn four_in_a_row_score(
    depth: u32,
    games: u64,
    mut policy: impl FnMut(&Grid, &mut Mix) -> usize,
) -> f64 {
    let mut total = 0.0;
    for seed in 0..games {
        let params = FourInARowParams {
            opponent_depth: depth,
            ..FourInARowParams::default()
        };
        let mut env = FourInARowEnv::new(
            FourInARowConfig::default()
                .with_seed(1_000 + seed)
                .with_params(params),
        )
        .expect("environment");
        let mut grid = grid_of(&super::values(&env.reset().expect("reset").observation));
        let mut mix = Mix(seed);
        loop {
            let step = env
                .step(FourInARowEnv::action(policy(&grid, &mut mix)).expect("action"))
                .expect("step");
            grid = grid_of(&super::values(&step.observation));
            if step.terminated {
                total += f64::from(step.reward);
                break;
            }
        }
    }
    total / games as f64
}

/// Win now, else block the opponent's immediate win, else play a random legal column.
fn one_ply(grid: &Grid, mix: &mut Mix) -> usize {
    let legal = legal_columns(grid);
    for player in [1, 2] {
        if let Some(column) =
            (0..COLUMNS).find(|column| legal[*column] && wins(&drop(grid, *column, player), player))
        {
            return column;
        }
    }
    mix.legal(&legal)
}

#[test]
fn the_four_in_a_row_opponent_strengthens_with_depth() {
    let random = |grid: &Grid, mix: &mut Mix| mix.legal(&legal_columns(grid));
    // A tactical agent beats the random opponent; the deep searcher beats a random agent.
    assert!(four_in_a_row_score(0, 40, one_ply) > 0.6);
    assert!(four_in_a_row_score(4, 20, random) < -0.8);
    // The same tactical agent does far worse once the opponent searches.
    assert!(four_in_a_row_score(4, 20, one_ply) < four_in_a_row_score(0, 20, one_ply) - 0.5);
}

const SIDE: usize = 8;

/// A Reversi board, row-major from the top-left: `0` empty, `1` agent, `2` opponent.
type Board = [u8; SIDE * SIDE];

fn board_of(observation: &[f32]) -> Board {
    array::from_fn(|cell| match (observation[cell], observation[64 + cell]) {
        (0.0, 0.0) => 0,
        (1.0, 0.0) => 1,
        (0.0, 1.0) => 2,
        other => panic!("cell {cell} encodes {other:?}"),
    })
}

/// The cells a disc of `player` at `cell` flips, walking each direction one cell at a time.
fn flipped(board: &Board, cell: usize, player: u8) -> Vec<usize> {
    if board[cell] != 0 {
        return Vec::new();
    }
    let other = 3 - player;
    let index = |value: usize| i32::try_from(value).expect("a board coordinate");
    let (row, column) = (index(cell / SIDE), index(cell % SIDE));
    let mut flips = Vec::new();
    for (dr, dc) in [
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    ] {
        let mut line = Vec::new();
        let (mut r, mut c) = (row + dr, column + dc);
        while (0..8).contains(&r) && (0..8).contains(&c) {
            let at = usize::try_from(r * 8 + c).expect("on the board");
            if board[at] == other {
                line.push(at);
            } else {
                if board[at] == player && !line.is_empty() {
                    flips.extend(line);
                }
                break;
            }
            r += dr;
            c += dc;
        }
    }
    flips
}

fn placements(board: &Board, player: u8) -> Vec<usize> {
    (0..SIDE * SIDE)
        .filter(|cell| !flipped(board, *cell, player).is_empty())
        .collect()
}

fn place(board: &Board, cell: usize, player: u8) -> Board {
    let mut next = *board;
    for flip in flipped(board, cell, player) {
        next[flip] = player;
    }
    next[cell] = player;
    next
}

fn reversi_mask(board: &Board) -> Vec<bool> {
    let mut mask = vec![false; 65];
    let agent = placements(board, 1);
    if agent.is_empty() {
        mask[64] = !placements(board, 2).is_empty();
    }
    for cell in agent {
        mask[cell] = true;
    }
    mask
}

#[test]
fn every_reversi_transition_is_a_legal_move_and_reply_with_the_engines_verdict() {
    for seed in 0..24_u64 {
        let params = ReversiParams {
            opponent_depth: (seed % 3) as u32,
            opponent_noise: if seed % 4 == 0 { 0.5 } else { 0.0 },
            ..ReversiParams::default()
        };
        let mut env = ReversiEnv::new(ReversiConfig::default().with_seed(seed).with_params(params))
            .expect("environment");
        let reset = env.reset().expect("reset");
        let mut board = board_of(&super::values(&reset.observation));
        assert_eq!(
            super::mask_of(&reset.info),
            reversi_mask(&board),
            "seed {seed} reset"
        );
        let mut mix = Mix(seed);
        loop {
            let mask = reversi_mask(&board);
            let action = mix.legal(&mask);
            let step = env
                .step(ReversiEnv::action(action).expect("action"))
                .expect("step");
            let next = board_of(&super::values(&step.observation));
            let moved = if action == 64 {
                board
            } else {
                place(&board, action, 1)
            };
            let replies = placements(&moved, 2);
            if replies.is_empty() {
                assert_eq!(next, moved, "seed {seed}: the opponent passes");
            } else {
                assert!(
                    replies.iter().any(|reply| place(&moved, *reply, 2) == next),
                    "seed {seed}: not a legal reply"
                );
            }
            let ended = placements(&next, 1).is_empty() && placements(&next, 2).is_empty();
            assert_eq!(step.terminated, ended, "seed {seed}");
            assert_eq!(
                super::mask_of(&step.info),
                reversi_mask(&next),
                "seed {seed}"
            );
            let count = |player: u8| {
                next.iter()
                    .map(|cell| usize::from(*cell == player))
                    .sum::<usize>()
            };
            let expected = if ended {
                match count(1).cmp(&count(2)) {
                    Ordering::Greater => 1.0,
                    Ordering::Less => -1.0,
                    Ordering::Equal => 0.0,
                }
            } else {
                0.0
            };
            assert_eq!(step.reward, expected, "seed {seed}");
            if ended {
                break;
            }
            board = next;
        }
    }
}

#[test]
fn the_reversi_opponent_beats_random_play_once_it_searches() {
    let score = |depth: u32| {
        let mut total = 0.0;
        for seed in 0..16_u64 {
            let params = ReversiParams {
                opponent_depth: depth,
                ..ReversiParams::default()
            };
            let mut env = ReversiEnv::new(
                ReversiConfig::default()
                    .with_seed(500 + seed)
                    .with_params(params),
            )
            .expect("environment");
            let mut board = board_of(&super::values(&env.reset().expect("reset").observation));
            let mut mix = Mix(seed);
            loop {
                let step = env
                    .step(ReversiEnv::action(mix.legal(&reversi_mask(&board))).expect("action"))
                    .expect("step");
                board = board_of(&super::values(&step.observation));
                if step.terminated {
                    total += f64::from(step.reward);
                    break;
                }
            }
        }
        total / 16.0
    };
    let random_opponent = score(0);
    let searching_opponent = score(2);
    assert!(searching_opponent < -0.5, "{searching_opponent}");
    assert!(
        searching_opponent < random_opponent - 0.3,
        "{random_opponent}"
    );
}
