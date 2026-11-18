//! Deterministic watch-format detection: the Arrow magic prefix first, then the first nonblank
//! JSONL record classified by its top-level fields.

use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;
use std::str;

use serde_json::Value;

use super::limits::{self, BoundedLineRead, WatchLimits};
use super::metrics;
use crate::{CliError, CliResult, WatchFormat};

const FORMAT_GUIDANCE: &str = "use --format trajectory|metrics|arrow to select it explicitly";

#[cfg(test)]
fn resolve_format(path: &Path, explicit: Option<WatchFormat>) -> CliResult<WatchFormat> {
    resolve_format_with_limits(path, explicit, WatchLimits::default())
}

pub(super) fn resolve_format_with_limits(
    path: &Path,
    explicit: Option<WatchFormat>,
    limits: WatchLimits,
) -> CliResult<WatchFormat> {
    explicit.map_or_else(|| detect_format_with_limits(path, limits), Ok)
}

#[cfg(test)]
fn detect_format(path: &Path) -> CliResult<WatchFormat> {
    detect_format_with_limits(path, WatchLimits::default())
}

fn detect_format_with_limits(path: &Path, limits: WatchLimits) -> CliResult<WatchFormat> {
    check_file_total_bytes(path, limits.max_total_bytes)?;
    let mut prefix = Vec::with_capacity(6);
    File::open(path)?.take(6).read_to_end(&mut prefix)?;
    if prefix == b"ARROW1" {
        return Ok(WatchFormat::Arrow);
    }

    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = Vec::new();
    let mut line_number = 0_usize;
    loop {
        match limits::read_bounded_line(&mut reader, &mut line, limits.metrics.max_record_bytes)? {
            BoundedLineRead::Eof => {
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line 1 (EOF): input contains no nonblank record; {FORMAT_GUIDANCE}"
                )));
            }
            BoundedLineRead::Complete { .. } => {
                line_number = line_number.saturating_add(1);
            }
            BoundedLineRead::TooLong { .. } => {
                line_number = line_number.saturating_add(1);
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line {line_number}: record exceeds the \
                     {}-byte automatic-detection limit; {FORMAT_GUIDANCE}",
                    limits.metrics.max_record_bytes
                )));
            }
        }
        let line = str::from_utf8(&line).map_err(|error| {
            CliError::context(
                format!(
                    "cannot detect watch format at line {line_number}: record is not UTF-8: \
                     {error}; {FORMAT_GUIDANCE}"
                ),
                error,
            )
        })?;
        if !line.trim().is_empty() {
            metrics::scan_metrics_json(line.as_bytes(), &limits.metrics, line_number)?;
            return classify_json_record(line, line_number);
        }
    }
}

fn check_file_total_bytes(path: &Path, limit: u64) -> CliResult<()> {
    let observed = File::open(path)?.metadata()?.len();
    if observed > limit {
        return Err(limits::total_bytes_error(limit, observed));
    }
    Ok(())
}

fn classify_json_record(line: &str, line_number: usize) -> CliResult<WatchFormat> {
    let record: Value = serde_json::from_str(line).map_err(|error| {
        CliError::context(
            format!(
                "cannot detect watch format at line {line_number}: invalid JSON object: {error}; {FORMAT_GUIDANCE}"
            ),
            error,
        )
    })?;
    let Some(object) = record.as_object() else {
        return Err(CliError::unsupported(format!(
            "unknown watch format at line {line_number}: expected a JSON object; {FORMAT_GUIDANCE}"
        )));
    };

    let trajectory = object
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "metadata" | "episode"))
        && object.contains_key("payload");
    let metrics = ["step", "phase", "name", "values"]
        .iter()
        .all(|field| object.contains_key(*field));

    match (trajectory, metrics) {
        (true, false) => Ok(WatchFormat::Trajectory),
        (false, true) => Ok(WatchFormat::Metrics),
        (true, true) => Err(CliError::unsupported(format!(
            "ambiguous watch format at line {line_number}: record matches trajectory and metrics schemas; {FORMAT_GUIDANCE}"
        ))),
        (false, false) => Err(CliError::unsupported(format!(
            "unknown watch format at line {line_number}: record matches neither trajectory nor metrics schema; {FORMAT_GUIDANCE}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::path::PathBuf;
    use std::{env, fs, process, time};

    use time::SystemTime;

    use super::*;
    use crate::args::DEFAULT_WATCH_RECORD_BYTES;
    use crate::watch::test_support::{METRICS_FIXTURE, TRAJECTORY_FIXTURE};

    /// Default upper bound on one physical JSONL row read by automatic detection or the metrics
    /// parser. Cardinality alone cannot bound memory when labels are attacker-controlled strings.
    const WATCH_JSONL_ROW_BYTE_LIMIT: usize = DEFAULT_WATCH_RECORD_BYTES;
    const AMBIGUOUS_FIXTURE: &str = include_str!("../../tests/fixtures/watch_ambiguous.jsonl");
    const UNKNOWN_FIXTURE: &str = include_str!("../../tests/fixtures/watch_unknown.jsonl");

    #[test]
    fn watch_detection_classifies_complete_records_and_reports_exact_lines() {
        let trajectory = TRAJECTORY_FIXTURE
            .lines()
            .next()
            .expect("trajectory fixture must contain a first record");
        let metrics = METRICS_FIXTURE
            .lines()
            .next()
            .expect("metrics fixture must contain a first record");
        assert_eq!(
            classify_json_record(trajectory, 4).expect("trajectory fixture must classify"),
            WatchFormat::Trajectory
        );
        assert_eq!(
            classify_json_record(metrics, 7).expect("metrics fixture must classify"),
            WatchFormat::Metrics
        );

        let ambiguous = classify_json_record(AMBIGUOUS_FIXTURE, 3)
            .expect_err("ambiguous format fixture must be rejected");
        assert!(
            ambiguous
                .to_string()
                .contains("ambiguous watch format at line 3"),
            "{ambiguous}"
        );
        assert!(ambiguous.to_string().contains(FORMAT_GUIDANCE));

        let unknown = classify_json_record(UNKNOWN_FIXTURE, 5)
            .expect_err("unknown format fixture must be rejected");
        assert!(
            unknown
                .to_string()
                .contains("unknown watch format at line 5"),
            "{unknown}"
        );
        assert!(unknown.to_string().contains(FORMAT_GUIDANCE));
    }

    #[test]
    fn watch_detection_keeps_the_json_error_as_source() {
        let cause = serde_json::from_str::<Value>("{")
            .expect_err("malformed JSON fixture must be rejected")
            .to_string();
        let error =
            classify_json_record("{", 3).expect_err("malformed JSON format must be rejected");

        assert_eq!(
            error.to_string(),
            format!(
                "cannot detect watch format at line 3: invalid JSON object: {cause}; {FORMAT_GUIDANCE}"
            )
        );
        let source = Error::source(&error).expect("the JSON error is the cause");
        assert!(source.is::<serde_json::Error>());
        assert_eq!(source.to_string(), cause);
    }

    #[test]
    fn watch_detection_uses_magic_not_extension_and_honors_override() {
        let path = temp_path("watch-misleading", "arrow");
        fs::write(&path, METRICS_FIXTURE).expect("metrics fixture must be written");

        assert_eq!(
            detect_format(&path).expect("metrics fixture format must be detected"),
            WatchFormat::Metrics
        );
        assert_eq!(
            resolve_format(&path, Some(WatchFormat::Trajectory))
                .expect("explicit trajectory format must resolve"),
            WatchFormat::Trajectory
        );

        fs::write(&path, b"ARROW1synthetic").expect("Arrow magic fixture must be written");
        assert_eq!(
            detect_format(&path).expect("Arrow magic format must be detected"),
            WatchFormat::Arrow
        );
        fs::remove_file(path).expect("format detection fixture must be removed");
    }

    #[test]
    fn watch_detection_rejects_an_oversized_first_record_before_classification() {
        let path = temp_path("watch-oversized-detection", "jsonl");
        let oversized_name = "x".repeat(WATCH_JSONL_ROW_BYTE_LIMIT);
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"{oversized_name}\",\"values\":{{\"v\":1.0}}}}\n"
        );
        fs::write(&path, input).expect("oversized detection fixture must be written");

        let result = detect_format(&path);
        fs::remove_file(path).expect("oversized detection fixture must be removed");
        let error = result.expect_err("automatic detection must bound its first-record buffer");
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(error.to_string().contains("1048576-byte"), "{error}");
        assert!(error.to_string().contains(FORMAT_GUIDANCE), "{error}");
    }

    fn temp_path(prefix: &str, extension: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(time::UNIX_EPOCH)
            .expect("system clock must be after the Unix epoch")
            .as_nanos();
        env::temp_dir().join(format!("{prefix}-{}-{nanos}.{extension}", process::id()))
    }
}
