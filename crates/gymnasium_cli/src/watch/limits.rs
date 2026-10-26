//! Admission budgets shared by every watch reader, and the bounded physical line reader that
//! applies the row and total-byte budgets before a byte can reach a parser.

use std::fmt::{Display, Formatter};
use std::io::BufRead;

use gymnasium::DatasetLimits;

use crate::CliError;

#[derive(Clone, Copy, Debug)]
#[expect(clippy::struct_field_names, reason = "every field is a `max_*` limit")]
pub(super) struct MetricsLimits {
    pub(super) max_record_bytes: usize,
    pub(super) max_total_bytes: u64,
    pub(super) max_records: usize,
    pub(super) max_series: usize,
    pub(super) max_values_per_row: usize,
    pub(super) max_points_per_series: usize,
    pub(super) max_total_points: usize,
    pub(super) max_json_depth: usize,
    pub(super) max_json_elements: usize,
    pub(super) max_string_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WatchLimits {
    pub(super) trajectory: DatasetLimits,
    pub(super) metrics: MetricsLimits,
    pub(super) max_cache_bytes: usize,
    pub(super) max_indexed_frames: usize,
    pub(super) max_total_bytes: u64,
}

impl WatchLimits {
    #[must_use]
    pub(super) fn from_args(args: &crate::args::WatchLimitArgs) -> Self {
        let trajectory = DatasetLimits::default()
            .with_max_record_bytes(args.max_record_bytes)
            .with_max_total_bytes(args.max_total_bytes)
            .with_max_records(args.max_records)
            .with_max_batches(args.max_batches)
            .with_max_rows(args.max_rows)
            .with_max_episodes(args.max_episodes)
            .with_max_transitions_per_episode(args.max_transitions_per_episode)
            .with_max_json_depth(args.max_json_depth)
            .with_max_json_elements(args.max_json_elements)
            .with_max_tensor_elements(args.max_tensor_elements)
            .with_max_string_bytes(args.max_string_bytes);
        Self {
            trajectory,
            metrics: MetricsLimits {
                max_record_bytes: args.max_record_bytes,
                max_total_bytes: args.max_total_bytes,
                max_records: args.max_records,
                max_series: args.max_series,
                max_values_per_row: args.max_values_per_row,
                max_points_per_series: args.max_points_per_series,
                max_total_points: args.max_total_points,
                max_json_depth: args.max_json_depth,
                max_json_elements: args.max_json_elements,
                max_string_bytes: args.max_string_bytes,
            },
            max_cache_bytes: args.max_cache_bytes,
            max_indexed_frames: args.max_indexed_frames,
            max_total_bytes: args.max_total_bytes,
        }
    }
}

impl Default for WatchLimits {
    fn default() -> Self {
        Self::from_args(&crate::args::WatchLimitArgs::default())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum WatchLimit {
    CacheBytes,
    IndexedEpisodes,
    IndexedFrames,
    MetricRecords,
    MetricPointsPerSeries,
    MetricTotalPoints,
    MetricJsonDepth,
    MetricJsonElements,
    MetricStringBytes,
    TotalBytes,
}

impl Display for WatchLimit {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::CacheBytes => "cache bytes",
            Self::IndexedEpisodes => "indexed episode count",
            Self::IndexedFrames => "indexed frame count",
            Self::MetricRecords => "metrics record count",
            Self::MetricPointsPerSeries => "metrics points per series",
            Self::MetricTotalPoints => "metrics total point count",
            Self::MetricJsonDepth => "metrics JSON depth",
            Self::MetricJsonElements => "metrics JSON element count",
            Self::MetricStringBytes => "metrics JSON string bytes",
            Self::TotalBytes => "total bytes",
        })
    }
}

#[must_use]
pub(super) fn watch_limit_error(
    resource: WatchLimit,
    limit: usize,
    observed: usize,
    line_number: Option<usize>,
) -> CliError {
    let location = line_number.map_or_else(String::new, |line| format!(" at line {line}"));
    CliError::unsupported(format!(
        "watch {resource} limit exceeded: observed {observed}, limit {limit}{location}"
    ))
}

#[must_use]
pub(super) fn total_bytes_error(limit: u64, observed: u64) -> CliError {
    CliError::unsupported(format!(
        "watch {} limit exceeded: observed {observed}, limit {limit}",
        WatchLimit::TotalBytes
    ))
}

/// Returns the physical row budget after admitting the remaining input budget.
///
/// The boolean identifies a total-byte admission, so callers can preserve the
/// stable resource name when a row exceeds both budgets. The reader receives
/// the smaller bound and therefore never copies the byte that proves the
/// total-byte rejection into its staging buffer.
#[must_use]
pub(super) fn line_limit_with_total(row_limit: usize, total_remaining: u64) -> (usize, bool) {
    let row_limit_u64 = u64::try_from(row_limit).unwrap_or(u64::MAX);
    let total_limited = total_remaining < row_limit_u64;
    let total_limit = usize::try_from(total_remaining).unwrap_or(usize::MAX);
    (row_limit.min(total_limit), total_limited)
}

pub(super) enum BoundedLineRead {
    Eof,
    Complete { byte_len: usize },
    TooLong { observed: usize },
}

pub(super) fn read_bounded_line<B: BufRead>(
    reader: &mut B,
    line: &mut Vec<u8>,
    limit: usize,
) -> std::io::Result<BoundedLineRead> {
    line.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(if line.is_empty() {
                BoundedLineRead::Eof
            } else {
                BoundedLineRead::Complete {
                    byte_len: line.len(),
                }
            });
        }

        let newline = available.iter().position(|byte| *byte == b'\n');
        let content_len = newline.unwrap_or(available.len());
        let physical_len = content_len
            .checked_add(usize::from(newline.is_some()))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "JSONL row length overflow")
            })?;
        if physical_len > limit.saturating_sub(line.len()) {
            return Ok(BoundedLineRead::TooLong {
                observed: line.len().saturating_add(physical_len),
            });
        }
        line.extend_from_slice(&available[..content_len]);
        reader.consume(physical_len);
        if newline.is_some() {
            let byte_len = line.len().checked_add(1).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "JSONL row length overflow")
            })?;
            return Ok(BoundedLineRead::Complete { byte_len });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn watch_metrics_total_budget_narrows_the_next_physical_read() {
        let (line_limit, total_limited) = line_limit_with_total(1024 * 1024, 7);
        assert_eq!(line_limit, 7);
        assert!(total_limited);

        let mut reader = Cursor::new("xxxxxxxxxxxxxxxxxxxxxxxx\n");
        let mut line = Vec::new();
        let result = read_bounded_line(&mut reader, &mut line, line_limit)
            .expect("bounded reader must read the test line");
        assert!(matches!(result, BoundedLineRead::TooLong { observed } if observed > 7));
        assert!(line.len() <= 7, "staging exceeded remaining total budget");
    }
}
