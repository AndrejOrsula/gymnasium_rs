use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::time::Duration;

use gymnasium_tui::rendering::{Buffer, Rect};
use gymnasium_tui::runner::{RunnerAction, RunnerConfig, RunnerMode, RunnerState, TerminalApp};

use super::limits::WatchLimits;
use super::metrics::MetricsWatch;
use super::trajectory::{ReplayPicture, TrajectoryWatch};
use crate::{CliError, CliResult, ViewRender, WatchFormat, WatchRequest, picture};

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

pub(crate) fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    let limits = WatchLimits::from_args(&request.limits);
    let format = super::format::resolve_format_with_limits(request.path, request.format, limits)?;
    if format == WatchFormat::Arrow {
        return super::arrow::watch_arrow_summary(request.path, limits);
    }

    let file = File::open(request.path)?;
    let reader = BufReader::new(file);
    let app = match format {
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

    crate::run_terminal_app(RunnerConfig::default(), || Ok(app))
}

/// `watch` always runs in a terminal, so unset or `auto` colour is detected, as in interactive
/// `view`.
#[must_use]
fn replay_picture(request: &WatchRequest<'_>) -> ReplayPicture {
    ReplayPicture {
        rgb: request.render == Some(ViewRender::Rgb),
        pixels: picture::pixel_mode(request.picture.pixels),
        color: picture::color_mode(request.picture.color, true),
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use gymnasium_tui::headless;

    use super::*;
    use crate::watch::test_support::{self, TRAJECTORY_FIXTURE};

    fn trajectory_cursor<S>(app: &WatchApp<S>) -> usize {
        match app {
            WatchApp::Trajectory(trajectory) => trajectory.cursor,
            WatchApp::Metrics(_) => panic!("expected trajectory watch app"),
        }
    }

    #[test]
    fn watch_trajectory_cursor_owns_timed_replay_and_focus_actions_with_wrap() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
                .expect("trajectory fixture must load for cursor actions"),
        ));
        let mut state = RunnerState::new(app.tile_count(), 0);

        app.step().expect("first trajectory frame must advance");
        app.step().expect("second trajectory frame must advance");
        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::TogglePause)
            .expect("trajectory app must accept pause action");
        assert!(state.is_paused());

        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusNext)
            .expect("trajectory app must accept next-focus action");
        assert_eq!(trajectory_cursor(&app), 3);
        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusPrevious)
            .expect("trajectory app must accept previous-focus action");
        assert_eq!(trajectory_cursor(&app), 2);

        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusFirst)
            .expect("trajectory app must accept first-focus action");
        assert_eq!(trajectory_cursor(&app), 0);
        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusPrevious)
            .expect("trajectory app must wrap previous focus");
        assert_eq!(trajectory_cursor(&app), 3);

        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusLast)
            .expect("trajectory app must accept last-focus action");
        assert_eq!(trajectory_cursor(&app), 3);
        gymnasium_tui::apply_action(&mut app, &mut state, RunnerAction::FocusNext)
            .expect("trajectory app must wrap next focus");
        assert_eq!(trajectory_cursor(&app), 0);
    }

    #[test]
    fn watch_rendering_clips_tiny_areas_and_clears_reused_buffers() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
                .expect("trajectory fixture must load for rendering"),
        ));
        let state = RunnerState::new(app.tile_count(), 0);

        let tiny_area = Rect::new(0, 0, 1, 1);
        let mut tiny = Buffer::empty(tiny_area);
        app.render(&state, tiny_area, &mut tiny);

        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);
        app.render(&state, area, &mut buffer);
        assert!(headless::buffer_to_string(&buffer).contains("reset"));

        app.step()
            .expect("trajectory frame must advance for rendering");
        app.render(&state, area, &mut buffer);
        let rendered = headless::buffer_to_string(&buffer);
        assert!(rendered.contains("transition 1/1"), "{rendered}");
        assert!(rendered.contains("episode_return=1.000000"), "{rendered}");
    }

    #[test]
    fn watch_trajectory_render_escapes_metadata_environment_ids() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
            .expect("trajectory fixture must load for metadata test");
        trajectory.env_ids[0].push('\u{1b}');
        let app = WatchApp::Trajectory(Box::new(trajectory));
        let state = RunnerState::new(app.tile_count(), 0);
        let area = Rect::new(0, 0, 120, 20);
        let mut buffer = Buffer::empty(area);

        app.render(&state, area, &mut buffer);

        let rendered = headless::buffer_to_string(&buffer);
        assert!(
            rendered.contains(r"\u{1b}"),
            "ESC must be visible: {rendered}"
        );
        test_support::assert_buffer_symbols_are_control_free(&buffer);
    }
}
