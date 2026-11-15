//! Metrics JSONL charts.
//!
//! Each physical row passes the bounded line reader and then a non-materializing structural JSON
//! scan before typed deserialization. The scanner stays CLI-local on purpose: sharing it through
//! the core crate would add a public parsing surface.

use std::collections::BTreeMap;
use std::io::BufRead;

use gymnasium_tui::rendering::{Buffer, Rect, Widget};
use gymnasium_tui::runner::RunnerState;
use gymnasium_tui::{PushOutcome, ScalarSeries, SeriesKey, TrendChart};

use super::limits::{self, BoundedLineRead, MetricsLimits, WatchLimit};
use super::rendering;
use crate::{CliError, CliResult, formatting};

#[derive(Debug, serde::Deserialize)]
struct OniroMetricRow {
    step: u64,
    phase: String,
    name: String,
    values: BoundedMetricValues,
}

#[derive(Debug, serde::Deserialize)]
#[serde(transparent)]
struct BoundedMetricValues(BTreeMap<String, f64>);

#[derive(Debug)]
pub(super) struct MetricsWatch {
    rows: usize,
    pub(super) series: Vec<ScalarSeries>,
}

impl MetricsWatch {
    #[cfg(test)]
    fn from_reader<B>(reader: B) -> CliResult<Self>
    where
        B: BufRead,
    {
        Self::from_reader_with_limits(reader, limits::WatchLimits::default().metrics)
    }

    pub(super) fn from_reader_with_limits<B>(
        mut reader: B,
        limits: MetricsLimits,
    ) -> CliResult<Self>
    where
        B: BufRead,
    {
        let mut series = BTreeMap::<SeriesKey, ScalarSeries>::new();
        let mut series_points = BTreeMap::<SeriesKey, usize>::new();
        let mut line = Vec::new();
        let mut line_number = 0_usize;
        let mut rows = 0_usize;
        let mut total_bytes = 0_u64;
        let mut total_points = 0_usize;

        loop {
            let total_remaining = limits.max_total_bytes.saturating_sub(total_bytes);
            let (line_limit, total_limited) =
                limits::line_limit_with_total(limits.max_record_bytes, total_remaining);
            let byte_len = match limits::read_bounded_line(&mut reader, &mut line, line_limit)? {
                BoundedLineRead::Eof => break,
                BoundedLineRead::Complete { byte_len } => {
                    line_number = line_number.saturating_add(1);
                    byte_len
                }
                BoundedLineRead::TooLong { observed } => {
                    line_number = line_number.saturating_add(1);
                    if total_limited {
                        let observed_total =
                            total_bytes.saturating_add(u64::try_from(observed).unwrap_or(u64::MAX));
                        return Err(limits::total_bytes_error(
                            limits.max_total_bytes,
                            observed_total,
                        ));
                    }
                    return Err(CliError::unsupported(format!(
                        "metrics JSONL row at line {line_number} exceeds the \
                         {}-byte ingress limit (observed {observed}); nothing was plotted",
                        limits.max_record_bytes
                    )));
                }
            };
            total_bytes = total_bytes
                .checked_add(u64::try_from(byte_len).unwrap_or(u64::MAX))
                .ok_or_else(|| limits::total_bytes_error(limits.max_total_bytes, u64::MAX))?;
            if total_bytes > limits.max_total_bytes {
                return Err(limits::total_bytes_error(
                    limits.max_total_bytes,
                    total_bytes,
                ));
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            if rows >= limits.max_records {
                return Err(limits::watch_limit_error(
                    WatchLimit::MetricRecords,
                    limits.max_records,
                    rows.saturating_add(1),
                    Some(line_number),
                ));
            }
            scan_metrics_json(&line, &limits, line_number)?;
            let row: OniroMetricRow = serde_json::from_slice(&line).map_err(|error| {
                CliError::context(
                    format!("failed to deserialize metrics record at line {line_number}: {error}"),
                    error,
                )
            })?;
            rows = rows.saturating_add(1);

            for (value_key, value) in row.values.0 {
                for (field, field_value) in [
                    ("phase", row.phase.as_str()),
                    ("name", row.name.as_str()),
                    ("value key", value_key.as_str()),
                ] {
                    if field_value.len() > limits.max_string_bytes {
                        return Err(CliError::unsupported(format!(
                            "metrics {field} at line {line_number} exceeds the {}-byte string limit (observed {}); nothing was plotted",
                            limits.max_string_bytes,
                            field_value.len(),
                        )));
                    }
                }
                let key =
                    SeriesKey::from_parts([row.phase.clone(), row.name.clone(), value_key.clone()]);
                if !series.contains_key(&key) && series.len() >= limits.max_series {
                    return Err(CliError::unsupported(format!(
                        "metrics JSONL exceeds the {}-series cardinality limit at line {line_number} (new series {}/{}/{}); nothing was plotted",
                        limits.max_series, row.phase, row.name, value_key
                    )));
                }
                let points = series_points.get(&key).copied().unwrap_or(0);
                if points >= limits.max_points_per_series {
                    return Err(limits::watch_limit_error(
                        WatchLimit::MetricPointsPerSeries,
                        limits.max_points_per_series,
                        points.saturating_add(1),
                        Some(line_number),
                    ));
                }
                if total_points >= limits.max_total_points {
                    return Err(limits::watch_limit_error(
                        WatchLimit::MetricTotalPoints,
                        limits.max_total_points,
                        total_points.saturating_add(1),
                        Some(line_number),
                    ));
                }
                // Chart legends render labels directly, so sanitize before
                // retaining this untrusted metadata in the series. The label is
                // built inside the closure because only a newly inserted series
                // consumes it.
                let scalar = series.entry(key.clone()).or_insert_with(|| {
                    let label = formatting::escape_terminal_text(&format!(
                        "{}/{}/{}",
                        row.phase, row.name, value_key
                    ));
                    ScalarSeries::new(key.clone(), label)
                });
                let outcome = scalar.push(row.step, value);
                if outcome != PushOutcome::Accepted {
                    return Err(CliError::unsupported(format!(
                        "invalid metrics sample at line {line_number} for {}/{}/{}: {outcome:?}",
                        row.phase, row.name, value_key
                    )));
                }
                series_points.insert(key, points.saturating_add(1));
                total_points = total_points.saturating_add(1);
            }
        }

        if rows == 0 {
            return Err(CliError::unsupported(
                "metrics JSONL contains no nonblank records",
            ));
        }
        if series.is_empty() {
            return Err(CliError::unsupported(
                "metrics JSONL contains no values to plot",
            ));
        }

        Ok(Self {
            rows,
            series: series.into_values().collect(),
        })
    }

    pub(super) fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        rendering::clear_area(area, buffer);
        if area.is_empty() {
            return;
        }
        let selected = state.focus().min(self.series.len().saturating_sub(1));
        rendering::write_line(
            buffer,
            area,
            0,
            &format!(
                "metrics rows={} series={} selected={}",
                self.rows,
                self.series.len(),
                self.series[selected].label()
            ),
        );
        let chart_area = rendering::content_below(area, 1);
        if !chart_area.is_empty() {
            TrendChart::new(self.series.iter()).render(chart_area, buffer);
        }
    }
}

/// Performs a non-materializing structural pass over one metrics record. The final typed
/// deserializer still owns schema validation; this pass exists to keep unknown fields and deeply
/// nested malformed values from reaching an unbounded recursive parser.
pub(super) fn scan_metrics_json(
    line: &[u8],
    limits: &MetricsLimits,
    line_number: usize,
) -> CliResult<()> {
    let mut scanner = MetricsJsonScanner {
        bytes: line,
        position: 0,
        elements: 0,
        limits,
        line_number,
    };
    scanner.skip_whitespace();
    scanner.value(0, false)?;
    scanner.skip_whitespace();
    if scanner.position != scanner.bytes.len() {
        return Err(CliError::unsupported(format!(
            "failed to scan metrics record at line {line_number}: trailing JSON data"
        )));
    }
    Ok(())
}

struct MetricsJsonScanner<'line> {
    bytes: &'line [u8],
    position: usize,
    elements: usize,
    limits: &'line MetricsLimits,
    line_number: usize,
}

impl MetricsJsonScanner<'_> {
    fn value(&mut self, parent_depth: usize, values_map: bool) -> CliResult<()> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return self.invalid("unexpected end of input");
        };
        match byte {
            b'{' => {
                let depth = parent_depth.checked_add(1).ok_or_else(|| {
                    limits::watch_limit_error(
                        WatchLimit::MetricJsonDepth,
                        self.limits.max_json_depth,
                        usize::MAX,
                        Some(self.line_number),
                    )
                })?;
                self.object(depth, values_map)
            }
            b'[' => {
                let depth = parent_depth.checked_add(1).ok_or_else(|| {
                    limits::watch_limit_error(
                        WatchLimit::MetricJsonDepth,
                        self.limits.max_json_depth,
                        usize::MAX,
                        Some(self.line_number),
                    )
                })?;
                self.array(depth)
            }
            b'"' => self.string().map(|_| ()),
            b't' => self.literal(b"true"),
            b'f' => self.literal(b"false"),
            b'n' => self.literal(b"null"),
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.invalid("unexpected JSON value"),
        }
    }

    fn object(&mut self, depth: usize, values_map: bool) -> CliResult<()> {
        self.check_depth(depth)?;
        self.position = self.position.saturating_add(1);
        self.skip_whitespace();
        if self.consume_if(b'}') {
            return Ok(());
        }

        let mut values = 0_usize;
        loop {
            self.skip_whitespace();
            if self.bytes.get(self.position) != Some(&b'"') {
                return self.invalid("object member key must be a string");
            }
            let key = self.string()?;
            self.bump_elements()?;
            if values_map {
                values = values.saturating_add(1);
                if values > self.limits.max_values_per_row {
                    return Err(CliError::unsupported(format!(
                        "metrics values map exceeds the {}-entry allocation limit at line {}; nothing was plotted",
                        self.limits.max_values_per_row, self.line_number
                    )));
                }
            }
            self.skip_whitespace();
            if !self.consume_if(b':') {
                return self.invalid("object member is missing a colon");
            }
            self.value(depth, depth == 1 && key == "values")?;
            self.skip_whitespace();
            if self.consume_if(b'}') {
                return Ok(());
            }
            if !self.consume_if(b',') {
                return self.invalid("object member is missing a comma");
            }
        }
    }

    fn array(&mut self, depth: usize) -> CliResult<()> {
        self.check_depth(depth)?;
        self.position = self.position.saturating_add(1);
        self.skip_whitespace();
        if self.consume_if(b']') {
            return Ok(());
        }
        loop {
            self.bump_elements()?;
            self.value(depth, false)?;
            self.skip_whitespace();
            if self.consume_if(b']') {
                return Ok(());
            }
            if !self.consume_if(b',') {
                return self.invalid("array value is missing a comma");
            }
        }
    }

    fn string(&mut self) -> CliResult<String> {
        let start = self.position;
        self.position = self.position.saturating_add(1);
        while let Some(byte) = self.bytes.get(self.position).copied() {
            match byte {
                b'"' => {
                    self.position = self.position.saturating_add(1);
                    let value = serde_json::from_slice::<String>(&self.bytes[start..self.position])
                        .map_err(|error| {
                            CliError::context(
                                format!(
                                    "failed to scan metrics string at line {}: {error}",
                                    self.line_number
                                ),
                                error,
                            )
                        })?;
                    if value.len() > self.limits.max_string_bytes {
                        return Err(limits::watch_limit_error(
                            WatchLimit::MetricStringBytes,
                            self.limits.max_string_bytes,
                            value.len(),
                            Some(self.line_number),
                        ));
                    }
                    return Ok(value);
                }
                b'\\' => {
                    self.position = self.position.saturating_add(1);
                    match self.bytes.get(self.position).copied() {
                        Some(b'u') => {
                            let end = self.position.saturating_add(5);
                            if end > self.bytes.len() {
                                return self.invalid("incomplete unicode string escape");
                            }
                            self.position = end;
                        }
                        Some(_) => {
                            self.position = self.position.saturating_add(1);
                        }
                        None => return self.invalid("unterminated string escape"),
                    }
                }
                0..=0x1f => return self.invalid("unescaped control in string"),
                _ => self.position = self.position.saturating_add(1),
            }
        }
        self.invalid("unterminated string")
    }

    fn literal(&mut self, literal: &[u8]) -> CliResult<()> {
        let end = self.position.saturating_add(literal.len());
        if self.bytes.get(self.position..end) == Some(literal) {
            self.position = end;
            Ok(())
        } else {
            self.invalid("invalid JSON literal")
        }
    }

    fn number(&mut self) -> CliResult<()> {
        let start = self.position;
        while let Some(byte) = self.bytes.get(self.position).copied() {
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                break;
            }
            self.position = self.position.saturating_add(1);
        }
        if self.position == start {
            self.invalid("empty JSON number")
        } else {
            Ok(())
        }
    }

    fn check_depth(&self, depth: usize) -> CliResult<()> {
        if depth > self.limits.max_json_depth {
            return Err(limits::watch_limit_error(
                WatchLimit::MetricJsonDepth,
                self.limits.max_json_depth,
                depth,
                Some(self.line_number),
            ));
        }
        Ok(())
    }

    fn bump_elements(&mut self) -> CliResult<()> {
        self.elements = self.elements.checked_add(1).ok_or_else(|| {
            limits::watch_limit_error(
                WatchLimit::MetricJsonElements,
                self.limits.max_json_elements,
                usize::MAX,
                Some(self.line_number),
            )
        })?;
        if self.elements > self.limits.max_json_elements {
            return Err(limits::watch_limit_error(
                WatchLimit::MetricJsonElements,
                self.limits.max_json_elements,
                self.elements,
                Some(self.line_number),
            ));
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(u8::is_ascii_whitespace)
        {
            self.position = self.position.saturating_add(1);
        }
    }

    fn consume_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position = self.position.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn invalid<T>(&self, reason: &str) -> CliResult<T> {
        Err(CliError::unsupported(format!(
            "failed to scan metrics record at line {}: {reason}",
            self.line_number
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::args::DEFAULT_WATCH_METRIC_SERIES;
    use crate::watch::limits::WatchLimits;
    use crate::watch::test_support::{METRICS_FIXTURE, assert_buffer_symbols_are_control_free};
    use gymnasium_tui::buffer_to_string;
    use std::io::Cursor;

    /// Default upper bound on distinct metric series (phase/name/value-key triples).
    const METRIC_SERIES_LIMIT: usize = DEFAULT_WATCH_METRIC_SERIES;

    #[test]
    fn watch_metrics_fixture_maps_every_value_to_structural_series_keys() {
        let metrics = MetricsWatch::from_reader(Cursor::new(METRICS_FIXTURE))
            .expect("metrics fixture must load into series");
        assert_eq!(metrics.rows, 3);
        assert_eq!(metrics.series.len(), 3);

        let by_key = metrics
            .series
            .iter()
            .map(|series| (series.key().parts().to_vec(), series))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            by_key[&vec!["train".into(), "loss".into(), "actor".into()]]
                .points()
                .len(),
            2
        );
        assert_eq!(
            by_key[&vec!["train".into(), "loss".into(), "critic".into()]]
                .latest()
                .expect("critic series must have a latest sample")
                .value,
            2.0
        );
        assert_eq!(
            by_key[&vec!["eval".into(), "return".into(), "mean".into()]]
                .latest()
                .expect("evaluation series must have a latest sample")
                .value,
            42.0
        );
        assert_ne!(
            SeriesKey::from_parts(["train/loss", "actor"]),
            SeriesKey::from_parts(["train", "loss/actor"])
        );
    }

    #[test]
    fn watch_metrics_render_escapes_untrusted_series_labels() {
        let phase = "train\u{1b}[31m";
        let name = "loss\nInjected";
        let value_key = "actor\u{85}";
        let input = format!(
            "{{\"step\":1,\"phase\":{},\"name\":{},\"values\":{{{}:1.0}}}}\n",
            serde_json::to_string(phase).expect("phase string must serialize as JSON"),
            serde_json::to_string(name).expect("metric name must serialize as JSON"),
            serde_json::to_string(value_key).expect("value key must serialize as JSON"),
        );
        let metrics = MetricsWatch::from_reader(Cursor::new(input))
            .expect("escaped-label metrics fixture must load");
        let expected_label = r"train\u{1b}[31m/loss\nInjected/actor\u{85}";
        assert_eq!(metrics.series[0].label(), expected_label);

        let state = RunnerState::new(metrics.series.len(), 0);
        let area = Rect::new(0, 0, 160, 20);
        let mut buffer = Buffer::empty(area);
        metrics.render(&state, area, &mut buffer);

        let rendered = buffer_to_string(&buffer);
        assert!(
            rendered.contains(r"\u{1b}"),
            "ESC must be visible: {rendered}"
        );
        assert!(
            rendered.contains(r"\u{85}"),
            "C1 must be visible: {rendered}"
        );
        assert_buffer_symbols_are_control_free(&buffer);
    }

    #[test]
    fn watch_metrics_rejects_series_cardinality_above_the_limit_before_allocation() {
        use std::fmt::Write as _;

        let mut at_limit = String::new();
        for index in 0..METRIC_SERIES_LIMIT {
            writeln!(
                at_limit,
                "{{\"step\":1,\"phase\":\"train\",\"name\":\"metric{index}\",\"values\":{{\"v\":1.0}}}}"
            )
            .expect("metrics series fixture line must be formatted");
        }
        let metrics = MetricsWatch::from_reader(Cursor::new(at_limit.clone()))
            .expect("metrics at the series limit must load");
        assert_eq!(metrics.series.len(), METRIC_SERIES_LIMIT);

        let mut above_limit = at_limit;
        above_limit.push_str(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"overflow\",\"values\":{\"v\":1.0}}\n",
        );
        let error = MetricsWatch::from_reader(Cursor::new(above_limit))
            .expect_err("series above the configured cardinality limit must be rejected");
        assert!(error.to_string().contains("cardinality limit"), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("line {}", METRIC_SERIES_LIMIT + 1)),
            "{error}"
        );
        assert!(error.to_string().contains("train/overflow/v"), "{error}");
    }

    #[test]
    fn watch_metrics_rejects_rows_above_the_one_mibibyte_ingress_limit() {
        let oversized_name = "x".repeat(1024 * 1024);
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"{oversized_name}\",\"values\":{{\"v\":1.0}}}}\n"
        );

        let error = MetricsWatch::from_reader(Cursor::new(input))
            .expect_err("row above the ingress byte limit must be rejected");
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(error.to_string().contains("1048576-byte"), "{error}");
    }

    #[test]
    fn watch_metrics_rejects_one_oversized_values_map_before_materializing_it() {
        use std::fmt::Write as _;

        let mut values = String::new();
        for index in 0..=METRIC_SERIES_LIMIT {
            if index != 0 {
                values.push(',');
            }
            write!(values, "\"v{index}\":1.0").expect("metrics value fixture must format");
        }
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{{{values}}}}}\n"
        );

        let error = MetricsWatch::from_reader(Cursor::new(input))
            .expect_err("values map above the allocation limit must be rejected");
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(
            error
                .to_string()
                .contains("values map exceeds the 256-entry allocation limit"),
            "{error}"
        );
    }

    #[test]
    fn watch_metrics_rejects_nonmonotone_series_with_line_number() {
        let input = concat!(
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":1.0}}\n",
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":0.5}}\n",
        );
        let error = MetricsWatch::from_reader(Cursor::new(input))
            .expect_err("nonmonotone metric samples must be rejected");
        assert!(error.to_string().contains("line 2"), "{error}");
        assert!(error.to_string().contains("train/loss/actor"), "{error}");
    }

    #[test]
    fn watch_metrics_limits_total_bytes_and_record_count_before_growth() {
        let input = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":1.0}}\n",
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":2.0}}\n",
        );
        let first_line_bytes = input
            .lines()
            .next()
            .expect("metrics fixture must contain a first row")
            .len()
            + 1;
        let args = crate::WatchLimitArgs {
            max_total_bytes: first_line_bytes as u64,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("metrics above the total byte limit must be rejected");
        assert!(
            error.to_string().contains("total bytes limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_records: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("metrics above the record count limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics record count limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");
    }

    #[test]
    fn watch_metrics_uses_configured_physical_row_limit() {
        let input = "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"v\":1.0}}\n";
        let args = crate::WatchLimitArgs {
            max_record_bytes: input.len() - 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("row above the configured physical byte limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics JSONL row at line 1 exceeds the"),
            "{error}"
        );
        assert!(error.to_string().contains("-byte ingress limit"), "{error}");
    }

    #[test]
    fn watch_metrics_limits_points_series_and_strings() {
        let args = crate::WatchLimitArgs {
            max_points_per_series: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("series above the configured point limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics points per series limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");

        let args = crate::WatchLimitArgs {
            max_total_points: 3,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("metrics above the configured total point limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics total point count limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_string_bytes: 4,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("metric strings above the configured byte limit must be rejected");
        assert!(
            error.to_string().contains("metrics JSON string bytes"),
            "{error}"
        );
        assert!(error.to_string().contains("line 1"), "{error}");
    }

    #[test]
    fn watch_metrics_limits_json_depth_elements_and_values_map() {
        let nested = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"v\":1.0},",
            "\"extra\":{\"nested\":{}}}\n",
        );
        let args = crate::WatchLimitArgs {
            max_json_depth: 2,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(nested),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("JSON above the configured nesting depth must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics JSON depth limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_json_elements: 3,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("JSON above the configured element limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("metrics JSON element count limit exceeded"),
            "{error}"
        );

        let values = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{",
            "\"a\":1.0,\"b\":2.0}}\n",
        );
        let args = crate::WatchLimitArgs {
            max_values_per_row: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(values),
            WatchLimits::from_args(&args).metrics,
        )
        .expect_err("values map above the configured per-row limit must be rejected");
        assert!(
            error
                .to_string()
                .contains("values map exceeds the 1-entry allocation limit"),
            "{error}"
        );
    }
}
