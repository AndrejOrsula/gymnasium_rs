//! Reusable host reward functions for environment authors.
//!
//! A [`RewardTerm`] combines a signed weight, a [`RewardShape`] and an optional
//! [`RewardInput`] transform. Configuration is validated once; evaluation is pure and does not
//! change an environment, RNG or running normalizer. Shapes operate on scalar metrics supplied
//! by the task: distances, action magnitudes, tracking errors or success indicators. Geometry,
//! termination, physical time and curriculum decisions remain the task/caller's responsibility.
//!
//! ```
//! use gymnasium_core::reward::{RewardInput, RewardShape, RewardTerm};
//!
//! // Full credit within 0.1 of the target; Gaussian falloff outside that band.
//! let tracking = RewardTerm::new(2.0, RewardShape::Gaussian { scale: 0.5 })?
//!     .with_input(RewardInput::Distance { target: 1.0, tolerance: 0.1 })?;
//! assert_eq!(tracking.evaluate(1.0)?, 2.0);
//!
//! // An absolute-value penalty; its cap applies after weighting.
//! let effort = RewardTerm::new(-0.01, RewardShape::Quadratic { limit: 1.0 })?;
//! let reward = tracking.evaluate(1.0)? + effort.evaluate(2.0)?;
//! assert_eq!(reward, 1.96);
//! assert_eq!(effort.range().min, Some(-1.0));
//!
//! let mut batch = [0.0; 3];
//! tracking.evaluate_batch(&[1.0, 2.0, 3.0], &mut batch)?;
//! assert!(batch[0] > batch[1] && batch[1] > batch[2]);
//! # Ok::<(), gymnasium_core::GymnasiumError>(())
//! ```
//!
//! The weighted-kernel and explicit-bound design is informed by SRB's reward terms. This module
//! uses host `f64` arithmetic; it is not a Torch/CubeCL kernel, an autodiff interface or an implicit
//! tensor readback path. Use [`RewardTerm::evaluate_batch`] for host slices. Existing environments
//! retain their own reward formulas unless their author explicitly opts into these helpers.
//!
//! Use [`RewardComposer`] to name and combine terms with explicit episode timing and static
//! normalization. Detailed outcomes can be attached to [`crate::Info`] only when requested.

mod composition;
pub use composition::{
    MAX_REWARD_COMPONENTS, MAX_REWARD_NAME_BYTES, REWARD_BREAKDOWN_KEY, RewardComponent,
    RewardComposer, RewardContribution, RewardNormalization, RewardOutcome, RewardTiming,
};

mod primitives;
pub use primitives::{Comparison, Direction, RewardInput, RewardShape, RewardTerm};
