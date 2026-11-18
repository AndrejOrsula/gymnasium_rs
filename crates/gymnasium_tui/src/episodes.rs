//! Bounded episode history and per-worker episode-value sparklines.

use std::collections::{BTreeMap, VecDeque};

use num_traits::ToPrimitive;
use ratatui_core::buffer::Buffer;
use ratatui_core::layout::{Constraint, Rect};
use ratatui_core::style::{Color, Style};
use ratatui_core::widgets::Widget;
use ratatui_widgets::block::Block;
use ratatui_widgets::borders::Borders;
use ratatui_widgets::clear::Clear;
use ratatui_widgets::paragraph::Paragraph;
use ratatui_widgets::sparkline::Sparkline;
use ratatui_widgets::table::{Cell, Row, Table};
use thiserror::Error;

use crate::event::EpisodeOutcome;

const NORMALIZED_SCALE: u64 = 1_000_000;
const WORKER_ROW_HEIGHT: u16 = 3;

/// Invalid sparkline-strip configuration.
#[must_use]
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum SparklineStripError {
    /// The configured ring capacity is zero.
    #[error("sparkline capacity must be at least one")]
    CapacityTooSmall,
}

/// Result of attempting to append one worker value.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparklineAppendOutcome {
    /// The finite value was stored in the worker's ring.
    Accepted,
    /// The non-finite value was rejected and counted as a warning.
    RejectedNonFinite,
}

/// Invalid episode-log configuration.
#[must_use]
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum EpisodeLogError {
    /// The configured episode capacity is zero.
    #[error("episode capacity must be at least one")]
    CapacityTooSmall,
}

/// One completed episode.
#[derive(Clone, Debug, PartialEq)]
pub struct EpisodeSummary {
    /// Caller-defined identifier for the completed episode.
    pub episode: u64,
    /// Worker that completed the episode.
    pub worker: usize,
    /// Sum of rewards accumulated during the episode.
    pub episode_return: f64,
    /// Number of environment steps in the episode.
    pub length: u64,
    /// Termination and truncation flags recorded at the episode boundary.
    pub outcome: EpisodeOutcome,
}

/// Bounded completed episodes with a persistent viewport.
#[derive(Clone, Debug)]
pub struct EpisodeLog {
    capacity: usize,
    entries: VecDeque<EpisodeSummary>,
    offset_from_latest: usize,
}

impl EpisodeLog {
    /// Creates an empty log that retains at most `capacity` episodes.
    ///
    /// # Errors
    ///
    /// Returns [`EpisodeLogError::CapacityTooSmall`] if `capacity` is zero.
    pub fn new(capacity: usize) -> Result<Self, EpisodeLogError> {
        if capacity == 0 {
            return Err(EpisodeLogError::CapacityTooSmall);
        }
        Ok(Self {
            capacity,
            entries: VecDeque::with_capacity(capacity),
            offset_from_latest: 0,
        })
    }

    /// Returns the maximum number of completed episodes retained.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of currently retained episodes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Reports whether the log contains no episodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns stored episodes in chronological oldest-to-newest order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn entries(
        &self,
    ) -> impl DoubleEndedIterator<Item = &EpisodeSummary> + ExactSizeIterator + Clone {
        self.entries.iter()
    }

    /// Number of newer records skipped by the current viewport.
    #[must_use]
    pub const fn viewport_offset(&self) -> usize {
        self.offset_from_latest
    }

    /// Appends one episode while keeping a scrolled top record anchored.
    pub fn append(&mut self, summary: EpisodeSummary) {
        if self.offset_from_latest > 0 {
            self.offset_from_latest = self.offset_from_latest.saturating_add(1);
        }
        if self.entries.len() == self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back(summary);
        self.clamp_viewport();
    }

    /// Moves the viewport toward older episodes.
    pub fn scroll_older(&mut self, amount: usize) {
        self.offset_from_latest = self
            .offset_from_latest
            .saturating_add(amount)
            .min(self.maximum_offset());
    }

    /// Moves the viewport toward newer episodes.
    pub fn scroll_newer(&mut self, amount: usize) {
        self.offset_from_latest = self.offset_from_latest.saturating_sub(amount);
    }

    /// Returns to following the newest episode.
    pub fn follow_latest(&mut self) {
        self.offset_from_latest = 0;
    }

    fn maximum_offset(&self) -> usize {
        self.entries.len().saturating_sub(1)
    }

    fn clamp_viewport(&mut self) {
        self.offset_from_latest = self.offset_from_latest.min(self.maximum_offset());
    }

    fn visible_entries(&self) -> impl Iterator<Item = &EpisodeSummary> {
        self.entries.iter().rev().skip(self.offset_from_latest)
    }
}

impl Widget for &EpisodeLog {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        Clear.render(area, buf);

        let rows = self.visible_entries().map(|summary| {
            // Cells rather than owned strings: the outcome is a `&'static str`
            // and no longer needs an allocation to match the array element type.
            Row::new([
                Cell::from(summary.episode.to_string()),
                Cell::from(summary.worker.to_string()),
                Cell::from(format_value(summary.episode_return)),
                Cell::from(summary.length.to_string()),
                Cell::from(summary.outcome.as_str()),
            ])
        });
        let header = Row::new(["episode", "worker", "return", "length", "outcome"])
            .style(Style::default().fg(Color::Cyan));
        Table::new(
            rows,
            [
                Constraint::Length(9),
                Constraint::Length(7),
                Constraint::Length(12),
                Constraint::Length(8),
                Constraint::Min(21),
            ],
        )
        .header(header)
        .column_spacing(1)
        .block(
            Block::default()
                .title(format!("episodes offset={}", self.offset_from_latest))
                .borders(Borders::ALL),
        )
        .render(area, buf);
    }
}

/// Bounded recent signed values rendered in stable worker order.
#[derive(Clone, Debug)]
pub struct SparklineStrip {
    capacity: usize,
    rows: BTreeMap<usize, WorkerRow>,
}

/// One worker's value ring and its rejected non-finite value count.
#[derive(Clone, Debug)]
struct WorkerRow {
    values: VecDeque<f64>,
    non_finite_warnings: u64,
}

impl SparklineStrip {
    /// Creates an empty strip that keeps at most `capacity` values per worker.
    ///
    /// # Errors
    ///
    /// Returns [`SparklineStripError::CapacityTooSmall`] if `capacity` is zero.
    pub fn new(capacity: usize) -> Result<Self, SparklineStripError> {
        if capacity == 0 {
            return Err(SparklineStripError::CapacityTooSmall);
        }
        Ok(Self {
            capacity,
            rows: BTreeMap::new(),
        })
    }

    /// Returns the maximum number of values retained for each worker.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns the number of workers with a row in this strip.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.rows.len()
    }

    /// Returns worker identifiers in deterministic ascending order.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn workers(
        &self,
    ) -> impl DoubleEndedIterator<Item = usize> + ExactSizeIterator + Clone + '_ {
        self.rows.keys().copied()
    }

    /// Returns an immutable iterator over one worker's oldest-to-newest values.
    #[must_use]
    pub fn values(
        &self,
        worker: usize,
    ) -> Option<impl DoubleEndedIterator<Item = f64> + ExactSizeIterator + Clone + '_> {
        self.rows.get(&worker).map(|row| row.values.iter().copied())
    }

    /// Returns the number of rejected non-finite values for `worker`.
    #[must_use]
    pub fn warning_count(&self, worker: usize) -> Option<u64> {
        self.rows.get(&worker).map(|row| row.non_finite_warnings)
    }

    /// Returns the sum of rejected non-finite values across workers.
    #[must_use]
    pub fn total_warning_count(&self) -> u64 {
        self.rows.values().fold(0_u64, |total, row| {
            total.saturating_add(row.non_finite_warnings)
        })
    }

    /// Adds a stable worker row even when it does not yet have data.
    pub fn ensure_worker(&mut self, worker: usize) {
        self.ensure_row(worker);
    }

    /// Appends one finite value, evicting the worker's oldest value when full.
    pub fn append(&mut self, worker: usize, value: f64) -> SparklineAppendOutcome {
        let capacity = self.capacity;
        let row = self.ensure_row(worker);
        if !value.is_finite() {
            row.non_finite_warnings = row.non_finite_warnings.saturating_add(1);
            return SparklineAppendOutcome::RejectedNonFinite;
        }

        if row.values.len() == capacity {
            row.values.pop_front();
        }
        row.values.push_back(value);
        SparklineAppendOutcome::Accepted
    }

    fn ensure_row(&mut self, worker: usize) -> &mut WorkerRow {
        let capacity = self.capacity;
        self.rows.entry(worker).or_insert_with(|| WorkerRow {
            values: VecDeque::with_capacity(capacity),
            non_finite_warnings: 0,
        })
    }
}

impl Widget for &SparklineStrip {
    fn render(self, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        Clear.render(area, buf);

        let mut row_y = area.y;
        let mut remaining_height = area.height;
        for (&worker, row) in &self.rows {
            if remaining_height == 0 {
                break;
            }
            let row_height = remaining_height.min(WORKER_ROW_HEIGHT);
            let row_area = Rect::new(area.x, row_y, area.width, row_height);
            render_worker_row(worker, &row.values, row.non_finite_warnings, row_area, buf);
            row_y = row_y.saturating_add(row_height);
            remaining_height -= row_height;
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
struct PreparedSparkline {
    title: String,
    values: Vec<u64>,
}

fn render_worker_row(
    worker: usize,
    values: &VecDeque<f64>,
    warnings: u64,
    area: Rect,
    buf: &mut Buffer,
) {
    let block = Block::default().borders(Borders::ALL);
    let inner = block.inner(area);
    let prepared = prepare_sparkline(worker, values, warnings, usize::from(inner.width));
    let block = block.title(prepared.title.as_str());
    block.render(area, buf);
    if inner.is_empty() {
        return;
    }

    if prepared.values.is_empty() {
        Paragraph::new("no data")
            .style(Style::default().fg(if warnings == 0 {
                Color::DarkGray
            } else {
                Color::Yellow
            }))
            .render(inner, buf);
    } else {
        Sparkline::default()
            .data(prepared.values)
            .max(NORMALIZED_SCALE)
            .style(Style::default().fg(if warnings == 0 {
                Color::Cyan
            } else {
                Color::Yellow
            }))
            .render(inner, buf);
    }
}

fn prepare_sparkline(
    worker: usize,
    values: &VecDeque<f64>,
    warnings: u64,
    inner_width: usize,
) -> PreparedSparkline {
    let visible = values
        .iter()
        .skip(values.len().saturating_sub(inner_width))
        .copied()
        .collect::<Vec<_>>();
    let Some((minimum, maximum)) = extrema(&visible) else {
        return PreparedSparkline {
            title: format!("w{worker} no data warnings={warnings}"),
            values: Vec::new(),
        };
    };
    PreparedSparkline {
        title: format!(
            "w{worker} {}..{} warnings={warnings}",
            format_value(minimum),
            format_value(maximum)
        ),
        values: normalize(&visible, minimum, maximum),
    }
}

fn extrema(values: &[f64]) -> Option<(f64, f64)> {
    values
        .iter()
        .copied()
        .fold(None, |extrema, value| match extrema {
            Some((minimum, maximum)) => Some((minimum.min(value), maximum.max(value))),
            None => Some((value, value)),
        })
}

fn normalize(values: &[f64], minimum: f64, maximum: f64) -> Vec<u64> {
    let midpoint = NORMALIZED_SCALE / 2;
    if minimum == maximum {
        return vec![midpoint; values.len()];
    }

    let span = maximum - minimum;
    let scale = NORMALIZED_SCALE
        .to_f64()
        .expect("the normalization scale is exactly representable as f64");
    values
        .iter()
        .map(|&value| {
            let unit = if value == minimum {
                0.0
            } else if value == maximum {
                1.0
            } else if span.is_finite() {
                (value - minimum) / span
            } else {
                let half_minimum = minimum / 2.0;
                (value / 2.0 - half_minimum) / (maximum / 2.0 - half_minimum)
            };
            (unit.clamp(0.0, 1.0) * scale)
                .round()
                .to_u64()
                .unwrap_or(midpoint)
                .min(NORMALIZED_SCALE)
        })
        .collect()
}

fn format_value(value: f64) -> String {
    let magnitude = value.abs();
    if magnitude >= 10_000.0 || (magnitude > 0.0 && magnitude < 0.01) {
        format!("{value:.1e}")
    } else {
        format!("{value:.2}")
    }
}

#[cfg(test)]
mod sparkline_tests {
    use ratatui_core::style::Modifier;

    use super::*;
    use crate::headless;

    fn render(strip: &SparklineStrip, area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        strip.render(area, &mut buffer);
        buffer
    }

    fn collected(strip: &SparklineStrip, worker: usize) -> Vec<f64> {
        strip.values(worker).expect("worker should exist").collect()
    }

    #[test]
    fn sparkline_rejects_zero_capacity() {
        assert_eq!(
            SparklineStrip::new(0).unwrap_err(),
            SparklineStripError::CapacityTooSmall
        );
    }

    #[test]
    fn sparkline_capacity_is_per_worker_and_empty_workers_remain_visible() {
        let mut strip = SparklineStrip::new(2).unwrap();
        strip.ensure_worker(9);
        assert_eq!(strip.values(9).unwrap().len(), 0);
        assert_eq!(strip.warning_count(9), Some(0));

        for value in [1.0, 2.0, 3.0] {
            assert_eq!(strip.append(4, value), SparklineAppendOutcome::Accepted);
        }
        assert_eq!(strip.capacity(), 2);
        assert_eq!(strip.worker_count(), 2);
        assert_eq!(collected(&strip, 4), [2.0, 3.0]);
        assert_eq!(collected(&strip, 9), [] as [f64; 0]);

        let text = headless::buffer_to_string(&render(&strip, Rect::new(0, 0, 48, 6)));
        assert!(text.contains("w9 no data warnings=0"));
        assert!(text.contains("no data"));
    }

    #[test]
    fn sparkline_signed_negative_constant_empty_and_nonfinite_cases_are_defined() {
        let signed = VecDeque::from([-4.0, -2.0, 0.0, 4.0]);
        let prepared = prepare_sparkline(1, &signed, 0, 4);
        assert_eq!(prepared.title, "w1 -4.00..4.00 warnings=0");
        assert_eq!(
            prepared.values,
            [
                0,
                NORMALIZED_SCALE / 4,
                NORMALIZED_SCALE / 2,
                NORMALIZED_SCALE
            ]
        );

        let negative = VecDeque::from([-9.0, -5.0, -1.0]);
        assert_eq!(
            prepare_sparkline(2, &negative, 0, 3).values,
            [0, NORMALIZED_SCALE / 2, NORMALIZED_SCALE]
        );

        let constant = VecDeque::from([-7.0, -7.0, -7.0]);
        assert_eq!(
            prepare_sparkline(3, &constant, 0, 3).values,
            [NORMALIZED_SCALE / 2; 3]
        );

        let empty = VecDeque::new();
        assert_eq!(
            prepare_sparkline(4, &empty, 0, 8),
            PreparedSparkline {
                title: "w4 no data warnings=0".to_string(),
                values: Vec::new(),
            }
        );

        let mut strip = SparklineStrip::new(4).unwrap();
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(
                strip.append(5, value),
                SparklineAppendOutcome::RejectedNonFinite
            );
        }
        assert_eq!(collected(&strip, 5), [] as [f64; 0]);
        assert_eq!(strip.warning_count(5), Some(3));
        let text = headless::buffer_to_string(&render(&strip, Rect::new(0, 0, 48, 3)));
        assert!(text.contains("w5 no data warnings=3"));
    }

    #[test]
    fn sparkline_normalization_is_ordered_and_handles_extreme_finite_values() {
        let ordinary = normalize(&[-2.0, -1.0, 0.0, 1.0, 2.0], -2.0, 2.0);
        assert!(ordinary.windows(2).all(|pair| pair[0] < pair[1]));
        assert_eq!(ordinary.first(), Some(&0));
        assert_eq!(ordinary.last(), Some(&NORMALIZED_SCALE));

        let extreme_values = [-f64::MAX, -1.0, 0.0, 1.0, f64::MAX];
        let extreme = normalize(&extreme_values, -f64::MAX, f64::MAX);
        assert!(extreme.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!(extreme.first(), Some(&0));
        assert_eq!(extreme.last(), Some(&NORMALIZED_SCALE));
        assert!(extreme.iter().all(|value| *value <= NORMALIZED_SCALE));
    }

    #[test]
    fn sparkline_selects_the_newest_tail_for_the_actual_inner_width() {
        let values = VecDeque::from([1_000.0, -100.0, 1.0, 2.0, 3.0]);
        let area = Rect::new(0, 0, 5, 3);
        let block = Block::default().borders(Borders::ALL);
        let inner_width = usize::from(block.inner(area).width);
        let prepared = prepare_sparkline(6, &values, 0, inner_width);
        assert_eq!(prepared.title, "w6 1.00..3.00 warnings=0");
        assert_eq!(prepared.values, [0, NORMALIZED_SCALE / 2, NORMALIZED_SCALE]);
        assert_eq!(inner_width, 3);
    }

    #[test]
    fn sparkline_worker_order_is_stable() {
        let mut strip = SparklineStrip::new(2).unwrap();
        strip.ensure_worker(8);
        assert_eq!(strip.append(2, 2.0), SparklineAppendOutcome::Accepted);
        strip.ensure_worker(5);
        assert_eq!(strip.workers().collect::<Vec<_>>(), [2, 5, 8]);

        let text = headless::buffer_to_string(&render(&strip, Rect::new(0, 0, 48, 9)));
        let worker_2 = text.find("w2 ").unwrap();
        let worker_5 = text.find("w5 ").unwrap();
        let worker_8 = text.find("w8 ").unwrap();
        assert!(worker_2 < worker_5);
        assert!(worker_5 < worker_8);
    }

    #[test]
    fn sparkline_warning_counters_saturate_and_remain_visible() {
        let mut strip = SparklineStrip::new(1).unwrap();
        strip.ensure_worker(3);
        strip.rows.get_mut(&3).unwrap().non_finite_warnings = u64::MAX;
        assert_eq!(
            strip.append(3, f64::NAN),
            SparklineAppendOutcome::RejectedNonFinite
        );
        assert_eq!(strip.warning_count(3), Some(u64::MAX));
        assert_eq!(strip.total_warning_count(), u64::MAX);

        let text = headless::buffer_to_string(&render(&strip, Rect::new(0, 0, 64, 3)));
        assert!(text.contains(&format!("warnings={}", u64::MAX)));
    }

    #[test]
    fn sparkline_render_clears_reused_intersection_only() {
        let mut strip = SparklineStrip::new(8).unwrap();
        for value in [-3.0, 0.0, 4.0] {
            assert_eq!(strip.append(1, value), SparklineAppendOutcome::Accepted);
        }
        let area = Rect::new(10, 20, 36, 8);
        let expected = render(&strip, area);

        let mut reused = Buffer::empty(area);
        for cell in &mut reused.content {
            cell.set_symbol("X");
            cell.set_style(Style::default().fg(Color::Red).add_modifier(Modifier::BOLD));
        }
        strip.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut reused);
        assert_eq!(reused, expected);

        let mut partial = Buffer::empty(area);
        for cell in &mut partial.content {
            cell.set_symbol("X");
        }
        let requested = Rect::new(18, 22, 10, 3);
        strip.render(requested, &mut partial);
        assert_eq!(partial[(10, 20)].symbol(), "X");
        assert_ne!(partial[(18, 22)].symbol(), "X");
        assert_eq!(partial[(45, 27)].symbol(), "X");
    }

    #[test]
    fn sparkline_zero_and_tiny_areas_are_panic_free_and_deterministic() {
        let mut strip = SparklineStrip::new(2).unwrap();
        assert_eq!(strip.append(0, -1.0), SparklineAppendOutcome::Accepted);
        assert_eq!(strip.append(0, 1.0), SparklineAppendOutcome::Accepted);
        assert_eq!(
            strip.append(0, f64::NAN),
            SparklineAppendOutcome::RejectedNonFinite
        );

        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        strip.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);
        assert_eq!(zero.content(), []);

        for area in [
            Rect::new(7, 9, 1, 1),
            Rect::new(7, 9, 2, 1),
            Rect::new(7, 9, 2, 2),
            Rect::new(7, 9, 3, 2),
        ] {
            assert_eq!(render(&strip, area), render(&strip, area));
        }
    }
}

#[cfg(test)]
mod episode_log_tests {
    use ratatui_core::style::Modifier;

    use super::*;
    use crate::headless;

    fn summary(episode: u64, outcome: EpisodeOutcome) -> EpisodeSummary {
        EpisodeSummary {
            episode,
            worker: usize::try_from(episode % 3).unwrap(),
            episode_return: episode.to_f64().unwrap() / 4.0,
            length: episode.saturating_mul(10),
            outcome,
        }
    }

    fn render(log: &EpisodeLog, area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        log.render(area, &mut buffer);
        buffer
    }

    fn visible_episode_ids(log: &EpisodeLog) -> Vec<u64> {
        log.visible_entries()
            .map(|summary| summary.episode)
            .collect()
    }

    #[test]
    fn episode_log_rejects_zero_capacity_and_bounds_chronological_storage() {
        assert_eq!(
            EpisodeLog::new(0).unwrap_err(),
            EpisodeLogError::CapacityTooSmall
        );

        let mut log = EpisodeLog::new(2).unwrap();
        assert!(log.is_empty());
        for episode in 1..=3 {
            log.append(summary(episode, EpisodeOutcome::Terminated));
        }
        assert_eq!(log.capacity(), 2);
        assert_eq!(log.len(), 2);
        assert_eq!(
            log.entries()
                .map(|summary| summary.episode)
                .collect::<Vec<_>>(),
            [2, 3]
        );
    }

    #[test]
    fn episode_log_renders_all_exact_outcomes_in_newest_first_order() {
        let mut log = EpisodeLog::new(3).unwrap();
        log.append(summary(101, EpisodeOutcome::Terminated));
        log.append(summary(202, EpisodeOutcome::Truncated));
        log.append(summary(303, EpisodeOutcome::TerminatedAndTruncated));

        assert_eq!(visible_episode_ids(&log), [303, 202, 101]);
        let text = headless::buffer_to_string(&render(&log, Rect::new(0, 0, 96, 8)));
        assert!(text.contains("terminated"));
        assert!(text.contains("truncated"));
        assert!(text.contains("terminated+truncated"));
        assert!(text.find("303").unwrap() < text.find("202").unwrap());
        assert!(text.find("202").unwrap() < text.find("101").unwrap());
    }

    #[test]
    fn episode_log_scrolls_older_newer_and_follows_with_clamped_bounds() {
        let mut log = EpisodeLog::new(4).unwrap();
        log.scroll_older(usize::MAX);
        assert_eq!(log.viewport_offset(), 0);
        for episode in 1..=4 {
            log.append(summary(episode, EpisodeOutcome::Terminated));
        }

        log.scroll_older(usize::MAX);
        assert_eq!(log.viewport_offset(), 3);
        assert_eq!(visible_episode_ids(&log), [1]);
        log.scroll_newer(1);
        assert_eq!(log.viewport_offset(), 2);
        assert_eq!(visible_episode_ids(&log), [2, 1]);
        log.scroll_newer(usize::MAX);
        assert_eq!(log.viewport_offset(), 0);
        assert_eq!(visible_episode_ids(&log), [4, 3, 2, 1]);

        log.scroll_older(2);
        log.follow_latest();
        assert_eq!(log.viewport_offset(), 0);
    }

    #[test]
    fn episode_log_append_while_scrolled_anchors_the_same_top_record() {
        let mut log = EpisodeLog::new(5).unwrap();
        for episode in 1..=3 {
            log.append(summary(episode, EpisodeOutcome::Terminated));
        }
        log.scroll_older(1);
        assert_eq!(visible_episode_ids(&log).first(), Some(&2));

        log.append(summary(4, EpisodeOutcome::Truncated));
        assert_eq!(log.viewport_offset(), 2);
        assert_eq!(visible_episode_ids(&log).first(), Some(&2));
    }

    #[test]
    fn episode_log_repeated_eviction_clamps_anchor_and_follow_stays_latest() {
        let mut log = EpisodeLog::new(3).unwrap();
        for episode in 1..=3 {
            log.append(summary(episode, EpisodeOutcome::Terminated));
        }
        log.scroll_older(usize::MAX);
        assert_eq!(visible_episode_ids(&log), [1]);

        for (episode, expected_top) in [(4, 2), (5, 3), (6, 4)] {
            log.append(summary(episode, EpisodeOutcome::Truncated));
            assert_eq!(log.viewport_offset(), 2);
            assert_eq!(visible_episode_ids(&log).first(), Some(&expected_top));
        }
        assert_eq!(
            log.entries()
                .map(|summary| summary.episode)
                .collect::<Vec<_>>(),
            [4, 5, 6]
        );

        log.follow_latest();
        log.append(summary(7, EpisodeOutcome::TerminatedAndTruncated));
        assert_eq!(log.viewport_offset(), 0);
        assert_eq!(visible_episode_ids(&log).first(), Some(&7));
    }

    #[test]
    fn episode_log_render_clears_reused_intersection_only() {
        let mut log = EpisodeLog::new(3).unwrap();
        log.append(summary(1, EpisodeOutcome::Terminated));
        log.append(summary(2, EpisodeOutcome::TerminatedAndTruncated));
        let area = Rect::new(10, 20, 72, 8);
        let expected = render(&log, area);

        let mut reused = Buffer::empty(area);
        for cell in &mut reused.content {
            cell.set_symbol("X");
            cell.set_style(Style::default().fg(Color::Red).add_modifier(Modifier::BOLD));
        }
        log.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut reused);
        assert_eq!(reused, expected);

        let mut partial = Buffer::empty(area);
        for cell in &mut partial.content {
            cell.set_symbol("X");
        }
        let requested = Rect::new(18, 22, 30, 4);
        log.render(requested, &mut partial);
        assert_eq!(partial[(10, 20)].symbol(), "X");
        assert_ne!(partial[(18, 22)].symbol(), "X");
        assert_eq!(partial[(81, 27)].symbol(), "X");
    }

    #[test]
    fn episode_log_zero_tiny_and_narrow_areas_are_panic_free_and_deterministic() {
        let mut log = EpisodeLog::new(2).unwrap();
        log.append(summary(1, EpisodeOutcome::TerminatedAndTruncated));

        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        log.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);
        assert_eq!(zero.content(), []);

        for area in [
            Rect::new(7, 9, 1, 1),
            Rect::new(7, 9, 2, 1),
            Rect::new(7, 9, 3, 2),
            Rect::new(7, 9, 8, 4),
        ] {
            assert_eq!(render(&log, area), render(&log, area));
        }
    }
}
