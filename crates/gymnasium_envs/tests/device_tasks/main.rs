//! Integration tests for device-task environment behavior.
#![cfg(feature = "ndarray")]

// Integration suite for the device-task rows (mazes, fields, shepherd, hidden lander). Each row
// is checked through its public step: the core checkers' contracts, then behaviour that an
// independent oracle predicts — a breadth-first maze solver that must collect every reward,
// burn-out and crew rules for the fire, deposits that move the sculpting score in the expected
// direction, a straight-line search that finds the reflector, scripted herding and a PD lander.
//
// Seam map:
// - `contracts` — strict env checker, parameter contract and reset-stream stability, all rows
// - `maze`      — BFS solver reaches every goal; the cue decides the recall reward
// - `fields`    — fluid, wildfire, pattern sculpting, cell garden and echo-location rules
// - `agents`    — shepherd and hidden lander: scripted controllers beat idle play

mod agents;
mod contracts;
mod fields;
mod maze;

use gymnasium_envs::Observation;

/// The observation's values in logical order.
pub(crate) fn values(observation: &Observation) -> Vec<f32> {
    observation.iter().copied().collect()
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
