//! Materialized and streamed rollout capture for Rust-native environments.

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
