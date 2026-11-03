#![cfg(feature = "rapier")]

// Integration suite for the Rapier locomotion rows: the Gymnasium tasks (HalfCheetah, Hopper,
// Walker2d, and with `rapier3d` Ant and Humanoid) and the DeepMind Control Suite tasks (cheetah-run, walker-walk/run,
// finger-spin).
//
// Seam map:
// - `chain`     — the analytic-chain rows (InvertedPendulum, InvertedDoublePendulum, Swimmer, and
//                 the Control Suite pendulum, acrobot, reacher and point mass) under feedback
// - `contracts` — strict env checker, parameter contract, reset-stream stability, parameter
//                 endpoints, pinned-state round trips, determinism and stateless scene replay,
//                 for every row
// - `gym`       — Gymnasium reward decomposition, health and termination rules, forward motion
// - `spatial`   — Ant and Humanoid rewards, health, action bounds and quaternion contracts
// - `suite`     — Control Suite reward assembly recomputed from observations, spinner dynamics

mod chain;
mod contracts;
mod gym;
#[cfg(feature = "rapier3d")]
mod spatial;
mod suite;
