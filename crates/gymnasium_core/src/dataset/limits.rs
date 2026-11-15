//! Resource budgets shared by dataset readers and adapters.
//!
//! The private helpers below build the one typed limit error both formats
//! report, so a budget's `limit` and `observed` values are widened the same
//! way everywhere; each format supplies only its [`DatasetLimitLocation`].

use crate::{DatasetLimit, DatasetLimitLocation, GymnasiumError, GymnasiumResult};

/// Widens a count for a limit error; a count past `u64::MAX` saturates.
pub(crate) fn to_u64_saturating(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// The typed error for a budget that rejected an input.
pub(crate) fn exceeded(
    resource: DatasetLimit,
    limit: u64,
    observed: u64,
    location: DatasetLimitLocation,
) -> GymnasiumError {
    GymnasiumError::DatasetLimitExceeded {
        resource,
        limit,
        observed,
        location,
    }
}

/// Admits one more unit into `counter` under `limit`.
///
/// An overflowing count reports `u64::MAX` as observed; a count past the limit
/// reports the refused count. The counter only advances on success.
pub(crate) fn bump(
    counter: &mut usize,
    limit: usize,
    resource: DatasetLimit,
    location: DatasetLimitLocation,
) -> GymnasiumResult<()> {
    let next = counter
        .checked_add(1)
        .ok_or_else(|| exceeded(resource, to_u64_saturating(limit), u64::MAX, location))?;
    if next > limit {
        return Err(exceeded(
            resource,
            to_u64_saturating(limit),
            to_u64_saturating(next),
            location,
        ));
    }
    *counter = next;
    Ok(())
}

/// Resource limits applied while reading a dataset.
///
/// The defaults are deliberately finite. Callers handling a trusted source can
/// opt into a wider budget explicitly, while readers using their historical
/// constructors continue to receive these safe defaults. A zero limit permits
/// only input that consumes or contains none of the limited resource.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
#[expect(
    clippy::struct_field_names,
    reason = "every field is a `max_*` bound named like its documented limit"
)]
pub struct DatasetLimits {
    /// Maximum physical size of one JSONL record, including its newline when
    /// present.
    max_record_bytes: usize,
    /// Maximum number of physical bytes consumed from one dataset stream.
    max_total_bytes: u64,
    /// Maximum number of non-blank records in one dataset stream.
    max_records: usize,
    /// Maximum number of Arrow record batches in one dataset file or stream.
    max_batches: usize,
    /// Maximum number of Arrow rows in one dataset file or stream.
    max_rows: usize,
    /// Maximum number of episode records in one dataset stream.
    max_episodes: usize,
    /// Maximum number of transitions in one episode record.
    max_transitions_per_episode: usize,
    /// Maximum nesting depth of JSON arrays and objects in one record.
    max_json_depth: usize,
    /// Maximum aggregate number of JSON array elements and object members in
    /// one record.
    max_json_elements: usize,
    /// Maximum number of elements in one tensor's `values` array.
    max_tensor_elements: usize,
    /// Maximum UTF-8 byte length of one JSON string after escape decoding.
    max_string_bytes: usize,
}

impl DatasetLimits {
    /// Default maximum physical JSONL record size, including a trailing newline when present.
    pub const DEFAULT_MAX_RECORD_BYTES: usize = 8 * 1024 * 1024;
    /// Default maximum number of physical bytes consumed from one dataset stream.
    pub const DEFAULT_MAX_TOTAL_BYTES: u64 = 256 * 1024 * 1024;
    /// Default maximum number of non-blank records in one dataset stream.
    pub const DEFAULT_MAX_RECORDS: usize = 1_000_000;
    /// Default maximum number of Arrow record batches in one file or stream.
    pub const DEFAULT_MAX_BATCHES: usize = 100_000;
    /// Default maximum number of Arrow rows in one file or stream.
    pub const DEFAULT_MAX_ROWS: usize = 10_000_000;
    /// Default maximum number of episode records in one dataset stream.
    pub const DEFAULT_MAX_EPISODES: usize = 100_000;
    /// Default maximum number of transitions in one episode record.
    pub const DEFAULT_MAX_TRANSITIONS_PER_EPISODE: usize = 4_096;
    /// Default maximum nesting depth of JSON arrays and objects in one record.
    pub const DEFAULT_MAX_JSON_DEPTH: usize = 64;
    /// Default aggregate maximum of JSON array elements and object members in one record.
    pub const DEFAULT_MAX_JSON_ELEMENTS: usize = 1_000_000;
    /// Default maximum number of elements in one tensor's `values` array.
    pub const DEFAULT_MAX_TENSOR_ELEMENTS: usize = 1_000_000;
    /// Default maximum UTF-8 byte length of one JSON string after escape decoding.
    pub const DEFAULT_MAX_STRING_BYTES: usize = 1024 * 1024;

    /// Returns the finite default budget for dataset readers.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_record_bytes: Self::DEFAULT_MAX_RECORD_BYTES,
            max_total_bytes: Self::DEFAULT_MAX_TOTAL_BYTES,
            max_records: Self::DEFAULT_MAX_RECORDS,
            max_batches: Self::DEFAULT_MAX_BATCHES,
            max_rows: Self::DEFAULT_MAX_ROWS,
            max_episodes: Self::DEFAULT_MAX_EPISODES,
            max_transitions_per_episode: Self::DEFAULT_MAX_TRANSITIONS_PER_EPISODE,
            max_json_depth: Self::DEFAULT_MAX_JSON_DEPTH,
            max_json_elements: Self::DEFAULT_MAX_JSON_ELEMENTS,
            max_tensor_elements: Self::DEFAULT_MAX_TENSOR_ELEMENTS,
            max_string_bytes: Self::DEFAULT_MAX_STRING_BYTES,
        }
    }

    /// Sets the maximum physical size of one JSONL record, including its newline when present.
    #[must_use]
    pub const fn with_max_record_bytes(mut self, limit: usize) -> Self {
        self.max_record_bytes = limit;
        self
    }

    /// Sets the maximum physical size of one JSONL line, including its newline when present.
    #[must_use]
    pub const fn with_max_line_bytes(self, limit: usize) -> Self {
        self.with_max_record_bytes(limit)
    }

    /// Sets the maximum physical bytes consumed from one dataset stream.
    #[must_use]
    pub const fn with_max_total_bytes(mut self, limit: u64) -> Self {
        self.max_total_bytes = limit;
        self
    }

    /// Sets the maximum number of non-blank records accepted from one dataset stream.
    #[must_use]
    pub const fn with_max_records(mut self, limit: usize) -> Self {
        self.max_records = limit;
        self
    }

    /// Sets the maximum number of Arrow record batches accepted from one file
    /// or stream.
    #[must_use]
    pub const fn with_max_batches(mut self, limit: usize) -> Self {
        self.max_batches = limit;
        self
    }

    /// Sets the maximum number of Arrow rows accepted from one file or stream.
    #[must_use]
    pub const fn with_max_rows(mut self, limit: usize) -> Self {
        self.max_rows = limit;
        self
    }

    /// Sets the maximum number of episode records accepted from one dataset stream.
    #[must_use]
    pub const fn with_max_episodes(mut self, limit: usize) -> Self {
        self.max_episodes = limit;
        self
    }

    /// Sets the maximum number of transitions accepted in one episode record.
    #[must_use]
    pub const fn with_max_transitions_per_episode(mut self, limit: usize) -> Self {
        self.max_transitions_per_episode = limit;
        self
    }

    /// Sets the maximum nesting depth of JSON arrays and objects in one record.
    #[must_use]
    pub const fn with_max_json_depth(mut self, limit: usize) -> Self {
        self.max_json_depth = limit;
        self
    }

    /// Sets the aggregate maximum of JSON array elements and object members in one record.
    #[must_use]
    pub const fn with_max_json_elements(mut self, limit: usize) -> Self {
        self.max_json_elements = limit;
        self
    }

    /// Sets the maximum number of elements accepted in one tensor's `values` array.
    #[must_use]
    pub const fn with_max_tensor_elements(mut self, limit: usize) -> Self {
        self.max_tensor_elements = limit;
        self
    }

    /// Sets the maximum UTF-8 byte length of one JSON string after escape decoding.
    #[must_use]
    pub const fn with_max_string_bytes(mut self, limit: usize) -> Self {
        self.max_string_bytes = limit;
        self
    }

    /// Returns the maximum physical JSONL line size, including its newline.
    #[must_use]
    pub const fn max_line_bytes(&self) -> usize {
        self.max_record_bytes
    }

    /// Returns the maximum physical size of one JSONL record.
    #[must_use]
    pub const fn max_record_bytes(&self) -> usize {
        self.max_record_bytes
    }

    /// Returns the maximum physical bytes read from one dataset stream.
    #[must_use]
    pub const fn max_total_bytes(&self) -> u64 {
        self.max_total_bytes
    }

    /// Returns the maximum non-blank records read from one dataset stream.
    #[must_use]
    pub const fn max_records(&self) -> usize {
        self.max_records
    }

    /// Returns the maximum Arrow record batches read from one file or stream.
    #[must_use]
    pub const fn max_batches(&self) -> usize {
        self.max_batches
    }

    /// Returns the maximum Arrow rows read from one file or stream.
    #[must_use]
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// Returns the maximum episode records read from one dataset stream.
    #[must_use]
    pub const fn max_episodes(&self) -> usize {
        self.max_episodes
    }

    /// Returns the maximum transitions accepted in one episode record.
    #[must_use]
    pub const fn max_transitions_per_episode(&self) -> usize {
        self.max_transitions_per_episode
    }

    /// Returns the maximum nesting depth of JSON arrays and objects in one record.
    #[must_use]
    pub const fn max_json_depth(&self) -> usize {
        self.max_json_depth
    }

    /// Returns the aggregate maximum of JSON array elements and object members in one record.
    #[must_use]
    pub const fn max_json_elements(&self) -> usize {
        self.max_json_elements
    }

    /// Returns the maximum elements accepted in one tensor's `values` array.
    #[must_use]
    pub const fn max_tensor_elements(&self) -> usize {
        self.max_tensor_elements
    }

    /// Returns the maximum UTF-8 byte length of a decoded JSON string.
    #[must_use]
    pub const fn max_string_bytes(&self) -> usize {
        self.max_string_bytes
    }
}

impl Default for DatasetLimits {
    fn default() -> Self {
        Self::new()
    }
}

impl From<&Self> for DatasetLimits {
    fn from(limits: &Self) -> Self {
        *limits
    }
}

#[cfg(test)]
mod tests {
    use super::DatasetLimits;

    #[test]
    fn default_dataset_limits_are_finite_and_match_the_budget() {
        let limits = DatasetLimits::default();
        assert_eq!(limits.max_record_bytes(), 8 * 1024 * 1024);
        assert_eq!(limits.max_total_bytes(), 256 * 1024 * 1024);
        assert_eq!(limits.max_records(), 1_000_000);
        assert_eq!(limits.max_batches(), 100_000);
        assert_eq!(limits.max_rows(), 10_000_000);
        assert_eq!(limits.max_episodes(), 100_000);
        assert_eq!(limits.max_transitions_per_episode(), 4_096);
        assert_eq!(limits.max_json_depth(), 64);
        assert_eq!(limits.max_json_elements(), 1_000_000);
        assert_eq!(limits.max_tensor_elements(), 1_000_000);
        assert_eq!(limits.max_string_bytes(), 1024 * 1024);
    }
}
