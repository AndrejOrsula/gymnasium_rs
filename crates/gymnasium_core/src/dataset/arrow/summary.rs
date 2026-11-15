//! Public summaries of validated Arrow IPC files.

use arrow_schema::DataType;
use std::collections::HashMap;

/// Metadata and row counts for a validated Arrow IPC trajectory file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowIpcSummary {
    pub(super) metadata: HashMap<String, String>,
    pub(super) columns: Vec<ArrowColumnSummary>,
    pub(super) num_batches: usize,
    pub(super) num_rows: usize,
    pub(super) num_reset_rows: usize,
    pub(super) num_transition_rows: usize,
}

impl ArrowIpcSummary {
    /// Returns the validated file metadata.
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    /// Returns the canonical columns and their physical Arrow types.
    #[must_use]
    pub fn columns(&self) -> &[ArrowColumnSummary] {
        &self.columns
    }

    /// Returns the number of record batches in the file.
    #[must_use]
    pub fn num_batches(&self) -> usize {
        self.num_batches
    }

    /// Returns the total number of rows across record batches.
    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Returns the number of episode reset rows.
    #[must_use]
    pub fn num_reset_rows(&self) -> usize {
        self.num_reset_rows
    }

    /// Returns the number of transition rows.
    #[must_use]
    pub fn num_transition_rows(&self) -> usize {
        self.num_transition_rows
    }
}

/// Name, physical Arrow type, and nullability of one canonical column.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowColumnSummary {
    pub(super) name: String,
    pub(super) data_type: DataType,
    pub(super) nullable: bool,
}

impl ArrowColumnSummary {
    /// Returns the canonical column name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the column's physical Arrow type.
    #[must_use]
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    /// Returns whether the column permits null values.
    #[must_use]
    pub fn nullable(&self) -> bool {
        self.nullable
    }
}
