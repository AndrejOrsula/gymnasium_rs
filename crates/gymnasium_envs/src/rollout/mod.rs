//! Rollout capture for Rust-native environments.
//!
//! Seam map:
//!
//! - `config`: the scalar and vector rollout configs and the catalog configs they build.
//! - `recorded`: materialized rollouts and the per-step summaries observers receive.
//! - `chunking`: the streamed chunk policy and the streamed report.
//! - `family`: the public `Recordable*` traits one implementation drives for both action
//!   families.
//! - `driver`: the single scalar and vector step loop (seeded draws, reset/step/record order,
//!   summary construction) and the `RolloutSink` each door plugs into it.
//! - `materialized` / `streaming`: the public recorder doors; each owns its span, prelude check
//!   order, recorder options, error wrapping, and cleanup.
//! - `progress`: streamed buffer accounting and chunk publication.
//! - `metadata`: dataset provenance shared by every door.

mod chunking;
mod config;
mod driver;
mod family;
mod materialized;
mod metadata;
mod progress;
mod recorded;
mod streaming;

pub use chunking::{NativeRolloutChunking, NativeStreamedRolloutReport};
pub use config::{NativeRolloutConfig, NativeVectorRolloutConfig};
pub use family::{RecordableScalarEnv, RecordableVectorEnv};
pub use recorded::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep,
};

use crate::catalog::NativeEnvCatalog;

/// Captures scalar and vector rollouts for Rust-native environments.
#[derive(Debug)]
pub struct NativeRolloutRecorder<'catalog> {
    catalog: &'catalog NativeEnvCatalog,
}

impl<'catalog> NativeRolloutRecorder<'catalog> {
    /// Create a recorder backed by the supplied native environment catalog.
    #[must_use]
    pub const fn new(catalog: &'catalog NativeEnvCatalog) -> Self {
        Self { catalog }
    }

    /// Return the catalog used to construct rollout environments.
    #[must_use]
    pub const fn catalog(&self) -> &NativeEnvCatalog {
        self.catalog
    }
}
