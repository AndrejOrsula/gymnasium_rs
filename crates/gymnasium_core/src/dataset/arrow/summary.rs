//! Public summaries of validated Arrow IPC files.

use arrow_schema::DataType;
use std::collections::HashMap;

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
    #[must_use]
    pub fn metadata(&self) -> &HashMap<String, String> {
        &self.metadata
    }

    #[must_use]
    pub fn columns(&self) -> &[ArrowColumnSummary] {
        &self.columns
    }

    #[must_use]
    pub fn num_batches(&self) -> usize {
        self.num_batches
    }

    #[must_use]
    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    #[must_use]
    pub fn num_reset_rows(&self) -> usize {
        self.num_reset_rows
    }

    #[must_use]
    pub fn num_transition_rows(&self) -> usize {
        self.num_transition_rows
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrowColumnSummary {
    pub(super) name: String,
    pub(super) data_type: DataType,
    pub(super) nullable: bool,
}

impl ArrowColumnSummary {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn data_type(&self) -> &DataType {
        &self.data_type
    }

    #[must_use]
    pub fn nullable(&self) -> bool {
        self.nullable
    }
}
