//! Integration tests for the native arcade environments.
#![cfg(feature = "ndarray")]

// Integration suite for the two-player arcade rows (Volleyball, AirHockey, PaddleBall). Each row
// is checked through its public step against an oracle built independently of its
// implementation: a line-by-line transcription of `slimevolleygym`'s Python game loop for the
// volleyball court, closed-form glide, bounce and serve rules for the air-hockey table, and
// ray-traced flights for the paddle-ball court.
//
// Seam map:
// - `contracts`   — strict env checker, parameter contract and reset-stream stability
// - `volleyball`  — every published transition replayed by the transcribed Python game loop
// - `air_hockey`  — friction glide, wall and goal rules, possession fouls, mallet confinement
// - `paddle_ball` — lossless walls, angled and faster returns, misses, serves and match end

mod air_hockey;
mod contracts;
mod paddle_ball;
mod volleyball;

use gymnasium_core::{Info, InfoValue};
use gymnasium_envs::Observation;

/// The observation's values in logical order.
pub(crate) fn values(observation: &Observation) -> Vec<f32> {
    observation.iter().copied().collect()
}

/// An integer info value.
pub(crate) fn int(info: &Info, key: &str) -> i64 {
    match info.get(key) {
        Some(InfoValue::I64(value)) => *value,
        other => panic!("info[{key}] is not an integer: {other:?}"),
    }
}

/// A boolean info value.
pub(crate) fn flag(info: &Info, key: &str) -> bool {
    match info.get(key) {
        Some(InfoValue::Bool(value)) => *value,
        other => panic!("info[{key}] is not a bool: {other:?}"),
    }
}

/// A float-list info value.
pub(crate) fn floats(info: &Info, key: &str) -> Vec<f64> {
    match info.get(key) {
        Some(InfoValue::List(items)) => items
            .iter()
            .map(|item| match item {
                InfoValue::F64(value) => *value,
                other => panic!("info[{key}] holds {other:?}"),
            })
            .collect(),
        other => panic!("info[{key}] is not a list: {other:?}"),
    }
}

/// A small deterministic mixer for test actions.
pub(crate) struct Mix(pub(crate) u64);

impl Mix {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 33
    }

    pub(crate) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// A value in `[-1.5, 1.5)`, so some commands need clipping.
    pub(crate) fn signed(&mut self) -> f32 {
        (self.next() % 3_000) as f32 / 1_000.0 - 1.5
    }
}
