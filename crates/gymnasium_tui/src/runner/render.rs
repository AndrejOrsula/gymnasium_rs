//! Frame composition onto the terminal: the shared footer/help overlay drawn
//! around the app's own rendering, and the loop's single terminal-draw step.

use ratatui::Terminal;
use ratatui::backend::Backend;
use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use ratatui::style::{Color, Style};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Widget};

use super::{RunnerState, TerminalApp};

/// Renders an app plus the shared footer/help overlay into a pure buffer.
pub fn render_app<A: TerminalApp>(app: &A, state: &RunnerState, area: Rect, buf: &mut Buffer) {
    let area = area.intersection(*buf.area());
    if area.is_empty() {
        return;
    }
    Clear.render(area, buf);
    let content_height = area.height.saturating_sub(1);
    let content = Rect::new(area.x, area.y, area.width, content_height);
    app.render(state, content, buf);

    let footer = Rect::new(area.x, area.bottom().saturating_sub(1), area.width, 1);
    Clear.render(footer, buf);
    let diagnostic = state
        .status()
        .map(|message| format!("  diagnostic={message}"))
        .unwrap_or_default();
    let footer_text = format!(
        "{} mode={} tiles={} speed={:.2}x{}  [space] pause [.] step [+/-] scalar tiles [[/]] speed [q] quit",
        if state.is_paused() {
            "paused"
        } else {
            "running"
        },
        app.mode().as_str(),
        app.tile_count(),
        state.speed_multiplier(),
        diagnostic,
    );
    Paragraph::new(footer_text)
        .style(Style::default().fg(Color::DarkGray))
        .render(footer, buf);

    if state.is_help_visible() && !content.is_empty() {
        let width = content.width.min(64);
        let height = content.height.min(12);
        let help = Rect::new(
            content.x + content.width.saturating_sub(width) / 2,
            content.y + content.height.saturating_sub(height) / 2,
            width,
            height,
        );
        Clear.render(help, buf);
        Paragraph::new(
            "q/Esc/Ctrl-C quit\nSpace pause/resume\n. step once (paused)\n\
             arrows/hjkl/Tab move between tiles\n\
             Enter zooms in on selected tile\n+/- add/remove scalar tiles\n\
             [/] slow down/speed up\n? close this help",
        )
        .block(Block::default().title("keys").borders(Borders::ALL))
        .render(help, buf);
    }
}

pub(super) fn draw_terminal<B, A>(
    terminal: &mut Terminal<B>,
    app: &A,
    state: &RunnerState,
) -> Result<(), String>
where
    B: Backend,
    A: TerminalApp,
{
    terminal
        .draw(|frame| render_app(app, state, frame.area(), frame.buffer_mut()))
        .map(|_| ())
        .map_err(|error| format!("terminal draw: {error}"))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::super::RunnerAction;
    use super::super::test_support::{FakeApp, ManualClock};
    use super::*;
    use crate::headless;

    #[test]
    fn footer_always_reports_state_and_clears_reused_buffers() {
        let clock = ManualClock::new();
        let app = FakeApp::new(clock, Duration::from_millis(10));
        let area = Rect::new(0, 0, 100, 4);
        let mut buffer = Buffer::empty(area);
        let mut state = RunnerState::new(app.tile_count(), 0);
        state.set_status("a deliberately long diagnostic");
        render_app(&app, &state, area, &mut buffer);
        let running = headless::buffer_to_string(&buffer);
        assert!(running.contains("running mode=scalar tiles=2 speed=1.00x"));
        assert!(running.contains("diagnostic=a deliberately long diagnostic"));

        state = RunnerState::new(app.tile_count(), 0);
        let _ = state.apply(RunnerAction::TogglePause, app.mode(), app.tile_count());
        render_app(&app, &state, area, &mut buffer);
        let paused = headless::buffer_to_string(&buffer);
        assert!(paused.contains("paused mode=scalar tiles=2 speed=1.00x"));
        assert!(!paused.contains("deliberately long diagnostic"));

        let _ = state.apply(RunnerAction::ToggleHelp, app.mode(), app.tile_count());
        render_app(&app, &state, area, &mut buffer);
        assert!(
            headless::buffer_to_string(&buffer).contains("paused mode=scalar tiles=2 speed=1.00x")
        );
    }

    #[test]
    fn help_names_scalar_tile_controls() {
        let clock = ManualClock::new();
        let app = FakeApp::new(clock, Duration::from_millis(10));
        let area = Rect::new(0, 0, 80, 16);
        let mut buffer = Buffer::empty(area);
        let mut state = RunnerState::new(app.tile_count(), 0);
        let _ = state.apply(RunnerAction::ToggleHelp, app.mode(), app.tile_count());

        render_app(&app, &state, area, &mut buffer);

        let help = headless::buffer_to_string(&buffer);
        assert!(help.contains("+/- add/remove scalar tiles"));
        assert!(help.contains("move between tiles"));
        assert!(help.contains("zooms in on selected tile"));
    }
}
