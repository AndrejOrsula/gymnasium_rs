//! Integration tests for decision and swarm environment behavior.
#![cfg(feature = "ndarray")]

// Integration suite for the masked discrete decision rows (FourInARow, Reversi, BlockTower, Tsp,
// Knapsack) and the multi-agent swarm rows (Flocking, TargetTracking). Each row is checked
// against an oracle built independently of its implementation: cell-by-cell rule engines for the
// board games (no bitboards), a brute-force statics oracle for the block tower, dynamic
// programming and closed-form tours for the combinatorial rows, and symmetry and conservation
// laws for the swarms.
//
// Seam map:
// - `contracts`     — strict env checker, parameter contract and reset-stream stability
// - `masking`       — the published mask (observation tail and info), forfeits, absorption
// - `board_games`   — naive rule engines replay every published transition; opponent strength
// - `block_tower`   — brute-force hull margins of every published tower, restacking rules, play
// - `combinatorial` — closed-form and DP optima reached through the public step, baselines
// - `swarm`         — free flight, permutation and translation symmetry, reward recomputation,
//                     threaded host batches against serial vectors

mod block_tower;
mod board_games;
mod combinatorial;
mod contracts;
mod masking;
mod swarm;

use gymnasium_core::{Info, InfoValue};
use gymnasium_envs::Observation;

/// The observation's values in logical order.
pub(crate) fn values(observation: &Observation) -> Vec<f32> {
    observation.iter().copied().collect()
}

/// The `0`/`1` list an info key holds.
pub(crate) fn mask_of(info: &Info) -> Vec<bool> {
    match info.get("action_mask") {
        Some(InfoValue::List(items)) => items
            .iter()
            .map(|item| match item {
                InfoValue::I64(0) => false,
                InfoValue::I64(1) => true,
                other => panic!("mask entry {other:?}"),
            })
            .collect(),
        other => panic!("action_mask missing: {other:?}"),
    }
}

/// A float an info key holds.
pub(crate) fn float_of(info: &Info, key: &str) -> f64 {
    match info.get(key) {
        Some(InfoValue::F64(value)) => *value,
        Some(InfoValue::U64(value)) => *value as f64,
        Some(InfoValue::I64(value)) => *value as f64,
        other => panic!("{key} missing: {other:?}"),
    }
}

/// SplitMix64: a dependency-free choice stream.
pub(crate) struct Mix(pub(crate) u64);

impl Mix {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// A uniform index below `n`.
    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A uniform value in `[-1, 1)`.
    pub(crate) fn signed(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 23) as f32 - 1.0
    }

    /// A uniform member of the legal actions of `mask`.
    pub(crate) fn legal(&mut self, mask: &[bool]) -> usize {
        let legal: Vec<usize> = (0..mask.len()).filter(|a| mask[*a]).collect();
        legal[self.below(legal.len())]
    }
}
