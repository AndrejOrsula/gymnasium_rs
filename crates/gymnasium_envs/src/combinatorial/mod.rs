//! Combinatorial-optimization construction problems with action masking.
//!
//! Each row is a [`crate::masked::MaskedEnv`] that draws a fresh problem instance at every reset
//! (or uses a pinned one) and builds a solution one decision at a time: the action mask marks the
//! decisions that keep the partial solution feasible, and the episode's return is the solution's
//! objective. Instances live in fixed-size `f32` arrays and partial solutions in bit sets, so a
//! reset allocates nothing and a host batch keeps thousands of instances in contiguous lanes.

pub mod knapsack;
pub mod tsp;

pub use knapsack::{
    KNAPSACK_ID, KNAPSACK_ITEMS, Knapsack, KnapsackConfig, KnapsackEnv, KnapsackParams,
    KnapsackState,
};
pub use tsp::{TSP_CITIES, TSP_ID, Tsp, TspConfig, TspEnv, TspParams, TspState};
