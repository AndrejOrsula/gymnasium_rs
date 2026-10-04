//! Offline TUI playback of recorded trajectory/metrics JSONL and Arrow summaries.
//!
//! `watch` is deliberately **completed-file and offline**: it lazily indexes a completed file,
//! decodes at most one episode on demand, and has **no follow/live-file mode** — it never tails
//! a file that a trainer is still appending to. A streaming follow mode is deliberately out of
//! scope until a real consumer needs it. Unsupported inputs fail with explicit errors (format
//! guidance, bounded-row/series rejections below), never by silently degrading.
//!
//! Every watch path has a finite admission budget. Trajectory playback forwards the configured
//! structural limits to `JsonlTrajectoryReader`; a physical preflight narrows row admission when
//! the cache budget is smaller than the row budget, and each decoded episode is checked against a
//! deterministic serialized-byte accounting. That accounting is a logical payload bound, not a
//! claim about total process memory; temporary deserialization staging remains bounded by the
//! physical row limit. Arrow summaries forward the same budget to the bounded core Arrow reader.
//! Metrics and automatic format detection use the same physical row and total-byte limits plus
//! bounded JSON structure, strings, series, and points. The explicit `--format` override changes
//! schema selection only; it does not disable limits.

mod arrow;
mod format;
mod limits;
mod metrics;
mod trajectory;

use std::{
    fs::File,
    io::{BufRead, BufReader, Seek},
    time::Duration,
};

use gymnasium_tui::{
    rendering::{Buffer, Rect, clear_area},
    runner::{
        RunnerAction, RunnerConfig, RunnerMode, RunnerState, TerminalApp, run_stdout,
        validate_stdout_terminal,
    },
};

use self::{
    arrow::watch_arrow_summary,
    format::resolve_format_with_limits,
    limits::WatchLimits,
    metrics::MetricsWatch,
    trajectory::{ReplayPicture, TrajectoryWatch},
};
use crate::{
    CliError, CliResult, ViewRender, WatchFormat, WatchRequest,
    formatting::escape_terminal_text,
    picture::{color_mode, pixel_mode},
};

const REPLAY_INTERVAL: Duration = Duration::from_millis(250);
const METRIC_REDRAW_INTERVAL: Duration = Duration::from_secs(1);

enum WatchApp<S> {
    Trajectory(Box<TrajectoryWatch<S>>),
    Metrics(MetricsWatch),
}

impl<S> TerminalApp for WatchApp<S>
where
    S: BufRead + Seek,
{
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        match self {
            Self::Trajectory(trajectory) => trajectory.total_frames,
            Self::Metrics(metrics) => metrics.series.len(),
        }
    }

    fn step_interval(&self) -> Duration {
        match self {
            Self::Trajectory(_) => REPLAY_INTERVAL,
            Self::Metrics(_) => METRIC_REDRAW_INTERVAL,
        }
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        match self {
            Self::Trajectory(trajectory) => trajectory.render(state, area, buffer),
            Self::Metrics(metrics) => metrics.render(state, area, buffer),
        }
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        if let Self::Trajectory(trajectory) = self {
            trajectory.advance()?;
        }
        Ok(())
    }

    fn on_action(&mut self, action: RunnerAction, _state: &RunnerState) -> Result<(), Self::Error> {
        if let Self::Trajectory(trajectory) = self {
            trajectory.on_action(action)?;
        }
        Ok(())
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        Err(CliError::unsupported(
            "offline watch data has a fixed number of records",
        ))
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Err(CliError::unsupported(
            "offline watch data has a fixed number of records",
        ))
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

pub(super) fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    let limits = WatchLimits::from_args(&request.limits);
    let format = resolve_format_with_limits(request.path, request.format, limits)?;
    if format == WatchFormat::Arrow {
        return watch_arrow_summary(request.path, limits);
    }

    let file = File::open(request.path)?;
    let reader = BufReader::new(file);
    let mut app = match format {
        WatchFormat::Trajectory => WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader_with_limits(reader, limits)?
                .with_picture(replay_picture(&request)),
        )),
        WatchFormat::Metrics => WatchApp::Metrics(MetricsWatch::from_reader_with_limits(
            reader,
            limits.metrics,
        )?),
        WatchFormat::Arrow => unreachable!("Arrow returns before constructing a replay app"),
    };

    validate_stdout_terminal().map_err(|error| CliError::unsupported(error.to_string()))?;
    run_stdout(&mut app, RunnerConfig::default())
        .map_err(|error| CliError::unsupported(error.to_string()))
}

/// `watch` always runs in a terminal, so unset or `auto` colour is detected, as in interactive
/// `view`.
fn replay_picture(request: &WatchRequest<'_>) -> ReplayPicture {
    ReplayPicture {
        rgb: request.render == Some(ViewRender::Rgb),
        pixels: pixel_mode(request.picture.pixels),
        color: color_mode(request.picture.color, true),
    }
}

// Buffer drawing primitives shared by the trajectory and metrics views. Clearing is the
// TUI's `clear_area`, imported above so both views keep reaching it through `super`.

fn content_below(area: Rect, lines: u16) -> Rect {
    let skipped = lines.min(area.height);
    Rect::new(
        area.x,
        area.y.saturating_add(skipped),
        area.width,
        area.height.saturating_sub(skipped),
    )
}

fn write_line(buffer: &mut Buffer, area: Rect, row: u16, text: &str) {
    let area = area.intersection(*buffer.area());
    if row >= area.height {
        return;
    }
    let y = area.y.saturating_add(row);
    let text = escape_terminal_text(text);
    buffer.set_line(area.x, y, &text.as_str().into(), area.width);
}

#[cfg(test)]
mod test_support {
    use gymnasium_tui::rendering::Buffer;

    pub(super) const TRAJECTORY_FIXTURE: &str =
        include_str!("../../tests/fixtures/watch_trajectory_appended.jsonl");
    pub(super) const METRICS_FIXTURE: &str =
        include_str!("../../tests/fixtures/watch_oniro_metrics.jsonl");

    pub(super) fn assert_buffer_symbols_are_control_free(buffer: &Buffer) {
        let area = *buffer.area();
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                let symbol = buffer.cell((x, y)).map_or("", |cell| cell.symbol());
                assert!(
                    !symbol.chars().any(char::is_control),
                    "buffer cell at ({x}, {y}) contains a terminal control: {symbol:?}"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        test_support::{TRAJECTORY_FIXTURE, assert_buffer_symbols_are_control_free},
        *,
    };
    use gymnasium_tui::{apply_action, buffer_to_string};
    use std::io::Cursor;

    #[test]
    fn watch_header_preserves_graphemes_and_wide_cell_boundaries() {
        let area = Rect::new(5, 7, 10, 2);
        let mut buffer = Buffer::empty(area);
        write_line(&mut buffer, area, 0, "A中e\u{301}界Z");
        assert_eq!(buffer[(5, 7)].symbol(), "A");
        assert_eq!(buffer[(6, 7)].symbol(), "中");
        assert_eq!(buffer[(7, 7)].symbol(), " ");
        assert_eq!(buffer[(8, 7)].symbol(), "e\u{301}");
        assert_eq!(buffer[(9, 7)].symbol(), "界");
        assert_eq!(buffer[(10, 7)].symbol(), " ");
        assert_eq!(buffer[(11, 7)].symbol(), "Z");
        write_line(&mut buffer, Rect::new(5, 8, 3, 1), 0, "ab界");
        assert_eq!(buffer[(5, 8)].symbol(), "a");
        assert_eq!(buffer[(6, 8)].symbol(), "b");
        assert_eq!(buffer[(7, 8)].symbol(), " ");
        assert_eq!(buffer[(8, 8)].symbol(), " ");
        outln!(
            "CAPTURE unicode_header\n{}END_CAPTURE",
            buffer_to_string(&buffer)
        );
    }

    #[test]
    fn watch_trajectory_cursor_owns_timed_replay_and_focus_actions_with_wrap() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        ));
        let mut state = RunnerState::new(app.tile_count(), 0);

        app.step().unwrap();
        app.step().unwrap();
        apply_action(&mut app, &mut state, RunnerAction::TogglePause).unwrap();
        assert!(state.is_paused());

        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap();
        assert_eq!(trajectory_cursor(&app), 2);

        apply_action(&mut app, &mut state, RunnerAction::FocusFirst).unwrap();
        assert_eq!(trajectory_cursor(&app), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);

        apply_action(&mut app, &mut state, RunnerAction::FocusLast).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);
        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(trajectory_cursor(&app), 0);
    }

    #[test]
    fn watch_rendering_clips_tiny_areas_and_clears_reused_buffers() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        ));
        let state = RunnerState::new(app.tile_count(), 0);

        let tiny_area = Rect::new(0, 0, 1, 1);
        let mut tiny = Buffer::empty(tiny_area);
        app.render(&state, tiny_area, &mut tiny);

        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);
        app.render(&state, area, &mut buffer);
        assert!(buffer_to_string(&buffer).contains("reset"));

        app.step().unwrap();
        app.render(&state, area, &mut buffer);
        let rendered = buffer_to_string(&buffer);
        assert!(rendered.contains("transition 1/1"), "{rendered}");
        assert!(rendered.contains("episode_return=1.000000"), "{rendered}");
    }

    #[test]
    fn watch_trajectory_render_escapes_metadata_environment_ids() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap();
        trajectory.env_ids[0].push('\u{1b}');
        let app = WatchApp::Trajectory(Box::new(trajectory));
        let state = RunnerState::new(app.tile_count(), 0);
        let area = Rect::new(0, 0, 120, 20);
        let mut buffer = Buffer::empty(area);

        app.render(&state, area, &mut buffer);

        let rendered = buffer_to_string(&buffer);
        assert!(
            rendered.contains(r"\u{1b}"),
            "ESC must be visible: {rendered}"
        );
        assert_buffer_symbols_are_control_free(&buffer);
    }

    fn trajectory_cursor<S>(app: &WatchApp<S>) -> usize {
        match app {
            WatchApp::Trajectory(trajectory) => trajectory.cursor,
            WatchApp::Metrics(_) => panic!("expected trajectory watch app"),
        }
    }
}
