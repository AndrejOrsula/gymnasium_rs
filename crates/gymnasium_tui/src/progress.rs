//! Progress derivation and deterministic terminal rendering.

use std::fmt;
use std::time::Duration;

use ratatui_core::buffer::Buffer;
use ratatui_core::layout::Rect;
use ratatui_core::style::{Color, Style};
use ratatui_core::widgets::Widget;
use ratatui_widgets::block::Block;
use ratatui_widgets::borders::Borders;
use ratatui_widgets::clear::Clear;
use ratatui_widgets::gauge::Gauge;
use ratatui_widgets::paragraph::Paragraph;

use crate::event::ProgressWindow;

/// Whether progress has a usable completion target.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgressMode {
    /// No producer snapshot is available.
    NoData,
    /// A snapshot is available, but its target is zero.
    Indeterminate,
    /// A snapshot has a non-zero target.
    Determinate,
}

/// A producer-state problem that prevents a trustworthy derived value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProgressWarning {
    /// The completed counter moved backwards within one invocation.
    CounterRegression,
    /// The target changed within one invocation.
    TargetChanged,
    /// The latest producer timestamp precedes the invocation baseline.
    ProducerClockReversed,
    /// The producer timestamps have no measurable separation.
    ZeroProducerElapsed,
    /// Floating-point throughput derivation produced an invalid value.
    InvalidThroughput,
    /// ETA derivation was non-finite or outside [`Duration`]'s range.
    InvalidEta,
}

impl fmt::Display for ProgressWarning {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::CounterRegression => "counter regressed",
            Self::TargetChanged => "target changed",
            Self::ProducerClockReversed => "producer clock reversed",
            Self::ZeroProducerElapsed => "zero producer elapsed",
            Self::InvalidThroughput => "invalid throughput",
            Self::InvalidEta => "invalid eta",
        })
    }
}

/// Backend-independent values derived from one bounded progress window.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressState {
    mode: ProgressMode,
    completed: Option<u64>,
    target: Option<u64>,
    ratio: f64,
    producer_elapsed: Option<Duration>,
    throughput: Option<f64>,
    eta: Option<Duration>,
    complete: bool,
    warnings: Vec<ProgressWarning>,
}

impl ProgressState {
    /// Derives display-safe values from producer-stamped progress.
    #[must_use]
    pub fn from_window(window: Option<ProgressWindow>) -> Self {
        let Some(window) = window else {
            return Self {
                mode: ProgressMode::NoData,
                completed: None,
                target: None,
                ratio: 0.0,
                producer_elapsed: None,
                throughput: None,
                eta: None,
                complete: false,
                warnings: Vec::new(),
            };
        };

        let first = window.first;
        let latest = window.latest;
        let has_measurement_interval = first != latest;
        let mode = if latest.target == 0 {
            ProgressMode::Indeterminate
        } else {
            ProgressMode::Determinate
        };
        let complete = latest.target > 0 && latest.completed >= latest.target;
        let ratio = safe_ratio(latest.completed, latest.target);
        let mut warnings = Vec::new();

        let target_changed = first.target != latest.target;
        if target_changed {
            warnings.push(ProgressWarning::TargetChanged);
        }

        let completed_delta = if let Some(delta) = latest.completed.checked_sub(first.completed) {
            Some(delta)
        } else {
            warnings.push(ProgressWarning::CounterRegression);
            None
        };

        let producer_elapsed = if has_measurement_interval {
            match latest.produced_at.checked_duration_since(first.produced_at) {
                None => {
                    warnings.push(ProgressWarning::ProducerClockReversed);
                    None
                }
                Some(elapsed) if elapsed.is_zero() => {
                    warnings.push(ProgressWarning::ZeroProducerElapsed);
                    None
                }
                Some(elapsed) => Some(elapsed),
            }
        } else {
            None
        };

        let throughput = match (completed_delta, producer_elapsed) {
            (Some(delta), Some(elapsed)) => {
                let value = delta as f64 / elapsed.as_secs_f64();
                if value.is_finite() && value >= 0.0 {
                    Some(value)
                } else {
                    warnings.push(ProgressWarning::InvalidThroughput);
                    None
                }
            }
            _ => None,
        };

        let eta = if complete {
            Some(Duration::ZERO)
        } else if latest.target == 0 || target_changed {
            None
        } else {
            throughput.and_then(|rate| {
                let remaining = latest.target.saturating_sub(latest.completed);
                let seconds = remaining as f64 / rate;
                if !seconds.is_finite() || seconds < 0.0 {
                    warnings.push(ProgressWarning::InvalidEta);
                    return None;
                }
                if let Ok(duration) = Duration::try_from_secs_f64(seconds) {
                    Some(duration)
                } else {
                    warnings.push(ProgressWarning::InvalidEta);
                    None
                }
            })
        };

        Self {
            mode,
            completed: Some(latest.completed),
            target: Some(latest.target),
            ratio,
            producer_elapsed,
            throughput,
            eta,
            complete,
            warnings,
        }
    }

    /// Returns whether the window has a usable completion target.
    #[must_use]
    pub const fn mode(&self) -> ProgressMode {
        self.mode
    }

    /// Returns the latest completed-item count, when a producer snapshot exists.
    #[must_use]
    pub const fn completed(&self) -> Option<u64> {
        self.completed
    }

    /// Returns the latest target count, when a producer snapshot exists.
    #[must_use]
    pub const fn target(&self) -> Option<u64> {
        self.target
    }

    /// Gauge-safe ratio, always finite and within zero through one.
    #[must_use]
    pub const fn ratio(&self) -> f64 {
        self.ratio
    }

    /// Returns elapsed time measured from producer timestamps.
    #[must_use]
    pub const fn producer_elapsed(&self) -> Option<Duration> {
        self.producer_elapsed
    }

    /// Returns the producer-derived completion rate in items per second.
    #[must_use]
    pub const fn throughput(&self) -> Option<f64> {
        self.throughput
    }

    /// Returns estimated remaining time when the producer data supports it.
    #[must_use]
    pub const fn eta(&self) -> Option<Duration> {
        self.eta
    }

    /// Returns whether the latest completed count meets or exceeds its target.
    #[must_use]
    pub const fn is_complete(&self) -> bool {
        self.complete
    }

    /// Returns whether the latest snapshot has a zero target.
    #[must_use]
    pub const fn is_indeterminate(&self) -> bool {
        matches!(self.mode, ProgressMode::Indeterminate)
    }

    /// Returns producer-data problems that prevented trustworthy derivation.
    #[must_use]
    pub fn warnings(&self) -> &[ProgressWarning] {
        &self.warnings
    }

    /// Returns whether any producer-data problems were detected.
    #[must_use]
    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }
}

/// A generic progress gauge with producer-derived rate and ETA.
#[derive(Clone, Debug)]
pub struct ProgressPane<U> {
    window: Option<ProgressWindow>,
    unit: U,
    state: ProgressState,
}

impl<U> ProgressPane<U>
where
    U: AsRef<str>,
{
    /// Creates a gauge using the supplied progress window and display unit.
    #[must_use]
    pub fn new(window: Option<ProgressWindow>, unit: U) -> Self {
        let state = ProgressState::from_window(window);
        Self {
            window,
            unit,
            state,
        }
    }

    /// Returns the producer window used to derive this gauge's state.
    #[must_use]
    pub const fn window(&self) -> Option<ProgressWindow> {
        self.window
    }

    /// Returns the unit label shown with progress values.
    #[must_use]
    pub fn unit(&self) -> &str {
        self.unit.as_ref()
    }

    /// Returns values derived from the producer window.
    #[must_use]
    pub const fn state(&self) -> &ProgressState {
        &self.state
    }

    /// Returns the gauge-safe completion ratio.
    #[must_use]
    pub const fn ratio(&self) -> f64 {
        self.state.ratio()
    }

    /// Returns the producer-derived rate in items per second.
    #[must_use]
    pub const fn throughput(&self) -> Option<f64> {
        self.state.throughput()
    }

    /// Returns the estimated remaining time, when available.
    #[must_use]
    pub const fn eta(&self) -> Option<Duration> {
        self.state.eta()
    }

    /// Returns warnings from deriving values from the producer window.
    #[must_use]
    pub fn warnings(&self) -> &[ProgressWarning] {
        self.state.warnings()
    }
}

impl<U> Widget for &ProgressPane<U>
where
    U: AsRef<str>,
{
    fn render(self, area: Rect, buf: &mut Buffer) {
        let area = area.intersection(*buf.area());
        if area.is_empty() {
            return;
        }
        Clear.render(area, buf);

        let title = if self.state.has_warnings() {
            format!("progress warnings={}", self.state.warnings().len())
        } else {
            "progress".to_string()
        };
        let block = Block::default().title(title).borders(Borders::ALL);
        let inner = block.inner(area);
        block.render(area, buf);
        if inner.is_empty() {
            return;
        }

        let gauge_area = Rect::new(inner.x, inner.y, inner.width, 1);
        let gauge_color = if self.state.has_warnings() {
            Color::Yellow
        } else if self.state.is_complete() {
            Color::Green
        } else {
            Color::Cyan
        };
        Gauge::default()
            .ratio(self.state.ratio())
            .label(self.gauge_label())
            .gauge_style(Style::default().fg(gauge_color))
            .use_unicode(true)
            .render(gauge_area, buf);

        let detail_height = inner.height.saturating_sub(1);
        if detail_height == 0 {
            return;
        }
        let detail_area = Rect::new(
            inner.x,
            inner.y.saturating_add(1),
            inner.width,
            detail_height,
        );
        Paragraph::new(self.detail_text()).render(detail_area, buf);
    }
}

impl<U> ProgressPane<U>
where
    U: AsRef<str>,
{
    fn gauge_label(&self) -> String {
        match (
            self.state.mode(),
            self.state.completed(),
            self.state.target(),
        ) {
            (ProgressMode::Indeterminate, Some(completed), _) => {
                format!("{completed} {} (indeterminate)", self.unit())
            }
            (ProgressMode::Determinate, Some(completed), Some(target)) => {
                format!(
                    "{completed}/{target} {} {:.0}%",
                    self.unit(),
                    self.state.ratio() * 100.0
                )
            }
            _ => "no progress data".to_string(),
        }
    }

    fn detail_text(&self) -> String {
        use std::fmt::Write as _;

        let elapsed = self
            .state
            .producer_elapsed()
            .map_or_else(|| "--".to_string(), format_duration);
        let eta = self
            .state
            .eta()
            .map_or_else(|| "--".to_string(), format_duration);
        let rate = self
            .state
            .throughput()
            .map_or_else(|| "--".to_string(), |value| format!("{value:.2}"));
        let mut text = format!(
            "elapsed {elapsed}  eta {eta}  rate {rate} {}/s",
            self.unit()
        );
        if self.state.has_warnings() {
            text.push('\n');
            text.push_str("warning: ");
            for (index, warning) in self.state.warnings().iter().enumerate() {
                if index > 0 {
                    text.push_str(", ");
                }
                let _ = write!(text, "{warning}");
            }
        }
        text
    }
}

fn safe_ratio(completed: u64, target: u64) -> f64 {
    if target == 0 {
        return 0.0;
    }
    if completed >= target {
        return 1.0;
    }
    let ratio = if completed <= target / 2 {
        completed as f64 / target as f64
    } else {
        1.0 - target.saturating_sub(completed) as f64 / target as f64
    };
    if !ratio.is_finite() {
        0.0
    } else if ratio >= 1.0 {
        f64::from_bits(1.0_f64.to_bits() - 1)
    } else {
        ratio.clamp(0.0, 1.0)
    }
}

fn format_duration(duration: Duration) -> String {
    let seconds = duration.as_secs();
    let hours = seconds / 3_600;
    let minutes = seconds % 3_600 / 60;
    let seconds = seconds % 60;
    if hours == 0 {
        format!("{minutes:02}:{seconds:02}")
    } else {
        format!("{hours:02}:{minutes:02}:{seconds:02}")
    }
}

#[cfg(test)]
mod tests {
    use std::time::Instant;

    use ratatui_core::style::Modifier;

    use super::*;
    use crate::event::ProgressSnapshot;

    fn window(
        first_completed: u64,
        latest_completed: u64,
        first_target: u64,
        latest_target: u64,
        elapsed: Duration,
    ) -> ProgressWindow {
        let start = Instant::now();
        ProgressWindow {
            first: ProgressSnapshot {
                completed: first_completed,
                target: first_target,
                produced_at: start,
            },
            latest: ProgressSnapshot {
                completed: latest_completed,
                target: latest_target,
                produced_at: start + elapsed,
            },
        }
    }

    fn render<U: AsRef<str>>(pane: &ProgressPane<U>, area: Rect) -> Buffer {
        let mut buffer = Buffer::empty(area);
        pane.render(area, &mut buffer);
        buffer
    }

    #[test]
    fn no_data_is_defined_and_uses_placeholders() {
        let pane = ProgressPane::new(None, "updates");
        assert_eq!(pane.state().mode(), ProgressMode::NoData);
        assert_eq!(pane.ratio(), 0.0);
        assert_eq!(pane.throughput(), None);
        assert_eq!(pane.eta(), None);
        assert_eq!(pane.warnings(), []);

        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 72, 5)));
        assert!(text.contains("no progress data"));
        assert!(text.contains("elapsed --"));
        assert!(text.contains("eta --"));
        assert!(text.contains("rate -- updates/s"));
    }

    #[test]
    fn first_snapshot_has_no_interval_without_a_false_warning() {
        let start = Instant::now();
        let snapshot = ProgressSnapshot {
            completed: 20,
            target: 100,
            produced_at: start,
        };
        let pane = ProgressPane::new(
            Some(ProgressWindow {
                first: snapshot,
                latest: snapshot,
            }),
            "updates",
        );
        assert_eq!(pane.state().producer_elapsed(), None);
        assert_eq!(pane.throughput(), None);
        assert_eq!(pane.eta(), None);
        assert_eq!(pane.warnings(), []);

        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 72, 5)));
        assert!(text.contains("elapsed --"));
        assert!(text.contains("eta --"));
        assert!(!text.contains("warning"));
    }

    #[test]
    fn resumed_baseline_is_excluded_from_throughput() {
        let pane = ProgressPane::new(
            Some(window(500, 550, 1_000, 1_000, Duration::from_secs(10))),
            "steps",
        );
        assert_eq!(pane.throughput(), Some(5.0));
        assert_eq!(
            pane.state().producer_elapsed(),
            Some(Duration::from_secs(10))
        );
        assert_eq!(pane.eta(), Some(Duration::from_secs(90)));
        assert!((pane.ratio() - 0.55).abs() < f64::EPSILON);
    }

    #[test]
    fn zero_target_is_explicitly_indeterminate_with_zero_gauge_ratio() {
        let pane = ProgressPane::new(Some(window(5, 15, 0, 0, Duration::from_secs(2))), "items");
        assert_eq!(pane.state().mode(), ProgressMode::Indeterminate);
        assert!(pane.state().is_indeterminate());
        assert_eq!(pane.ratio(), 0.0);
        assert_eq!(pane.throughput(), Some(5.0));
        assert_eq!(pane.eta(), None);
        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 60, 5)));
        assert!(text.contains("indeterminate"));
    }

    #[test]
    fn normal_progress_derives_rate_and_eta_from_producer_time() {
        let pane = ProgressPane::new(
            Some(window(20, 50, 100, 100, Duration::from_secs(10))),
            "updates",
        );
        assert_eq!(pane.throughput(), Some(3.0));
        assert!(
            (pane
                .eta()
                .expect("unfinished progress with positive throughput has an ETA")
                .as_secs_f64()
                - (50.0 / 3.0))
                .abs()
                < 1e-8
        );
        assert!((pane.ratio() - 0.5).abs() < f64::EPSILON);
        assert!(!pane.state().is_complete());
    }

    #[test]
    fn complete_and_overcomplete_progress_saturate_and_report_zero_eta() {
        for completed in [100, 125] {
            let pane = ProgressPane::new(
                Some(window(20, completed, 100, 100, Duration::from_secs(10))),
                "updates",
            );
            assert_eq!(pane.ratio(), 1.0);
            assert!(pane.state().is_complete());
            assert_eq!(pane.eta(), Some(Duration::ZERO));
        }
    }

    #[test]
    fn counter_regression_hides_rate_and_eta_and_warns_visibly() {
        let pane = ProgressPane::new(
            Some(window(90, 80, 100, 100, Duration::from_secs(1))),
            "steps",
        );
        assert_eq!(pane.throughput(), None);
        assert_eq!(pane.eta(), None);
        assert!(
            pane.warnings()
                .contains(&ProgressWarning::CounterRegression)
        );
        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 72, 6)));
        assert!(text.contains("warning: counter regressed"));
        assert!(text.contains("eta --"));
        assert!(text.contains("rate --"));
    }

    #[test]
    fn reversed_and_identical_producer_times_are_invalid() {
        let start = Instant::now();
        let reversed = ProgressWindow {
            first: ProgressSnapshot {
                completed: 10,
                target: 100,
                produced_at: start + Duration::from_secs(1),
            },
            latest: ProgressSnapshot {
                completed: 20,
                target: 100,
                produced_at: start,
            },
        };
        let reversed = ProgressPane::new(Some(reversed), "steps");
        assert_eq!(reversed.throughput(), None);
        assert_eq!(reversed.eta(), None);
        assert!(
            reversed
                .warnings()
                .contains(&ProgressWarning::ProducerClockReversed)
        );

        let identical = ProgressWindow {
            first: ProgressSnapshot {
                completed: 10,
                target: 100,
                produced_at: start,
            },
            latest: ProgressSnapshot {
                completed: 20,
                target: 100,
                produced_at: start,
            },
        };
        let identical = ProgressPane::new(Some(identical), "steps");
        assert_eq!(identical.throughput(), None);
        assert_eq!(identical.eta(), None);
        assert!(
            identical
                .warnings()
                .contains(&ProgressWarning::ZeroProducerElapsed)
        );
    }

    #[test]
    fn target_changes_keep_current_ratio_but_withhold_eta() {
        let pane = ProgressPane::new(
            Some(window(20, 50, 100, 200, Duration::from_secs(10))),
            "updates",
        );
        assert!((pane.ratio() - 0.25).abs() < f64::EPSILON);
        assert_eq!(pane.throughput(), Some(3.0));
        assert_eq!(pane.eta(), None);
        assert!(pane.warnings().contains(&ProgressWarning::TargetChanged));
        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 72, 6)));
        assert!(text.contains("warning: target changed"));
        assert!(text.contains("eta --"));
    }

    #[test]
    fn stalled_progress_reports_nonfinite_eta_as_a_visible_warning() {
        let pane = ProgressPane::new(
            Some(window(20, 20, 100, 100, Duration::from_secs(10))),
            "updates",
        );
        assert_eq!(pane.throughput(), Some(0.0));
        assert_eq!(pane.eta(), None);
        assert!(pane.warnings().contains(&ProgressWarning::InvalidEta));

        let text = crate::buffer_to_string(&render(&pane, Rect::new(0, 0, 72, 6)));
        assert!(text.contains("warning: invalid eta"));
        assert!(text.contains("eta --"));
        assert!(text.contains("rate 0.00 updates/s"));
    }

    #[test]
    fn every_counter_ratio_is_finite_and_gauge_safe() {
        for (completed, target) in [
            (0, 0),
            (0, u64::MAX),
            ((1_u64 << 53), (1_u64 << 53) + 1),
            (u64::MAX - 1, u64::MAX),
            (u64::MAX, u64::MAX),
            (u64::MAX, 1),
        ] {
            let ratio = safe_ratio(completed, target);
            assert!(ratio.is_finite());
            assert!((0.0..=1.0).contains(&ratio));
            if target > 0 && completed < target {
                assert!(ratio < 1.0);
            }
        }
    }

    #[test]
    fn render_clears_reused_intersection_and_preserves_outside_cells() {
        let pane = ProgressPane::new(
            Some(window(0, 50, 100, 100, Duration::from_secs(5))),
            "steps",
        );
        let area = Rect::new(10, 20, 48, 6);
        let expected = render(&pane, area);

        let mut reused = Buffer::empty(area);
        for cell in &mut reused.content {
            cell.set_symbol("X");
            cell.set_style(Style::default().fg(Color::Red).add_modifier(Modifier::BOLD));
        }
        pane.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut reused);
        assert_eq!(reused, expected);

        let mut partial = Buffer::empty(area);
        for cell in &mut partial.content {
            cell.set_symbol("X");
        }
        pane.render(Rect::new(20, 22, 8, 3), &mut partial);
        assert_eq!(partial[(10, 20)].symbol(), "X");
        assert_ne!(partial[(20, 22)].symbol(), "X");
        assert_eq!(partial[(57, 25)].symbol(), "X");

        let unchanged = partial.clone();
        pane.render(Rect::new(20, 22, 0, 3), &mut partial);
        pane.render(Rect::new(0, 0, 2, 2), &mut partial);
        assert_eq!(partial, unchanged);
    }

    #[test]
    fn zero_tiny_and_narrow_areas_are_panic_free_and_deterministic() {
        let pane = ProgressPane::new(Some(window(0, 1, 3, 3, Duration::from_secs(1))), "steps");
        let mut zero = Buffer::empty(Rect::new(0, 0, 0, 0));
        pane.render(Rect::new(0, 0, u16::MAX, u16::MAX), &mut zero);
        assert_eq!(zero.content(), []);

        for area in [
            Rect::new(7, 9, 1, 1),
            Rect::new(7, 9, 2, 2),
            Rect::new(7, 9, 4, 3),
            Rect::new(7, 9, 8, 6),
        ] {
            assert_eq!(render(&pane, area), render(&pane, area));
        }
    }
}
