use std::io::IsTerminal;

use ratatui::{buffer::Buffer, layout::Rect, widgets::Widget};

use crate::{native_env, CliError, CliResult};

#[derive(Clone, Debug, Eq, PartialEq)]
struct ViewState {
    env_id: String,
    count: usize,
    focus: usize,
    seed: u64,
}

impl ViewState {
    fn new(
        env_id: impl Into<String>,
        count: usize,
        focus: Option<usize>,
        seed: u64,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "view --count must be greater than zero",
            ));
        }

        let focus = focus.unwrap_or(0);
        if focus >= count {
            return Err(CliError::unsupported(format!(
                "view --focus {focus} is outside the rendered grid of {count} tile(s)"
            )));
        }

        Ok(Self {
            env_id: env_id.into(),
            count,
            focus,
            seed,
        })
    }

    fn apply(&mut self, action: ViewAction) {
        match action {
            ViewAction::Next => {
                self.focus = (self.focus + 1) % self.count;
            }
            ViewAction::Previous => {
                self.focus = if self.focus == 0 {
                    self.count - 1
                } else {
                    self.focus - 1
                };
            }
            ViewAction::First => {
                self.focus = 0;
            }
            ViewAction::Last => {
                self.focus = self.count - 1;
            }
            ViewAction::IncreaseCount => {
                self.count += 1;
            }
            ViewAction::DecreaseCount => {
                self.count = self.count.saturating_sub(1).max(1);
                self.focus = self.focus.min(self.count - 1);
            }
        }
    }

    #[cfg(test)]
    #[must_use]
    const fn count(&self) -> usize {
        self.count
    }

    #[cfg(test)]
    #[must_use]
    const fn focus(&self) -> usize {
        self.focus
    }

    #[must_use]
    fn preview_config(&self) -> gymnasium::envs::NativeTextPreviewConfig {
        gymnasium::envs::NativeTextPreviewConfig::new(&self.env_id)
            .with_count(self.count)
            .with_seed(self.seed)
            .with_focus(Some(self.focus))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewAction {
    Next,
    Previous,
    First,
    Last,
    IncreaseCount,
    DecreaseCount,
}

pub(super) fn view(
    env_id: &str,
    interactive: bool,
    count: usize,
    focus: Option<usize>,
    width: u16,
    height: u16,
    seed: u64,
) -> CliResult<()> {
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }

    let catalog = native_env::catalog()?;
    let canonical_id = native_env::canonical_env_id(&catalog, env_id)?;
    let mut state = ViewState::new(canonical_id, count, focus, seed)?;

    if interactive {
        return run_interactive_view(&catalog, &mut state);
    }

    print!("{}", render_headless_view(&catalog, &state, width, height)?);
    Ok(())
}

fn render_headless_view(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    state: &ViewState,
    width: u16,
    height: u16,
) -> CliResult<String> {
    let preview = gymnasium::envs::NativeTextPreview::render(catalog, state.preview_config())?;

    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    gymnasium::envs::ratatui::EnvGrid::from_native_text_frames(preview.frames())
        .render(area, &mut buffer);
    Ok(buffer_to_string(&buffer))
}

fn run_interactive_view(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    state: &mut ViewState,
) -> CliResult<()> {
    if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
        return Err(CliError::unsupported(
            "interactive terminal viewing requires stdin and stdout to be terminals",
        ));
    }

    let mut terminal = ratatui::try_init()?;
    let result = run_interactive_view_loop(catalog, state, &mut terminal);
    let restore_result = ratatui::try_restore();

    match (result, restore_result) {
        (Err(err), _) => Err(err),
        (Ok(()), Err(err)) => Err(err.into()),
        (Ok(()), Ok(())) => Ok(()),
    }
}

fn run_interactive_view_loop(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    state: &mut ViewState,
    terminal: &mut ratatui::DefaultTerminal,
) -> CliResult<()> {
    loop {
        let preview = gymnasium::envs::NativeTextPreview::render(catalog, state.preview_config())?;
        terminal.draw(|frame| {
            frame.render_widget(
                gymnasium::envs::ratatui::EnvGrid::from_native_text_frames(preview.frames()),
                frame.area(),
            );
        })?;

        match read_view_action()? {
            Some(ViewLoopAction::Apply(action)) => state.apply(action),
            Some(ViewLoopAction::Quit) => return Ok(()),
            None => {}
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ViewLoopAction {
    Apply(ViewAction),
    Quit,
}

fn read_view_action() -> CliResult<Option<ViewLoopAction>> {
    use ratatui::crossterm::event::{self, Event, KeyCode, KeyEventKind};

    let Event::Key(key) = event::read()? else {
        return Ok(None);
    };

    if key.kind != KeyEventKind::Press {
        return Ok(None);
    }

    let action = match key.code {
        KeyCode::Esc | KeyCode::Char('q') => ViewLoopAction::Quit,
        KeyCode::Right
        | KeyCode::Down
        | KeyCode::Tab
        | KeyCode::Char('j')
        | KeyCode::Char('l')
        | KeyCode::Char('n') => ViewLoopAction::Apply(ViewAction::Next),
        KeyCode::Left
        | KeyCode::Up
        | KeyCode::BackTab
        | KeyCode::Char('h')
        | KeyCode::Char('k')
        | KeyCode::Char('p') => ViewLoopAction::Apply(ViewAction::Previous),
        KeyCode::Home => ViewLoopAction::Apply(ViewAction::First),
        KeyCode::End => ViewLoopAction::Apply(ViewAction::Last),
        KeyCode::Char('+') | KeyCode::Char('=') => ViewLoopAction::Apply(ViewAction::IncreaseCount),
        KeyCode::Char('-') => ViewLoopAction::Apply(ViewAction::DecreaseCount),
        _ => return Ok(None),
    };

    Ok(Some(action))
}

fn buffer_to_string(buffer: &Buffer) -> String {
    let area = *buffer.area();
    let mut lines = Vec::with_capacity(area.height as usize);

    for y in area.y..area.y + area.height {
        let mut line = String::new();
        for x in area.x..area.x + area.width {
            let symbol = buffer
                .cell((x, y))
                .map_or(" ", ratatui::buffer::Cell::symbol);
            line.push_str(symbol);
        }
        lines.push(line.trim_end().to_string());
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    lines.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_state_wraps_focus_selection() {
        let mut state = ViewState::new("rs/classic_control/cart_pole", 3, None, 7).unwrap();

        assert_eq!(state.focus(), 0);

        state.apply(ViewAction::Previous);
        assert_eq!(state.focus(), 2);

        state.apply(ViewAction::Next);
        state.apply(ViewAction::Next);
        assert_eq!(state.focus(), 1);
    }

    #[test]
    fn view_state_clamps_focus_when_grid_shrinks() {
        let mut state = ViewState::new("rs/classic_control/cart_pole", 4, Some(3), 7).unwrap();

        state.apply(ViewAction::DecreaseCount);
        state.apply(ViewAction::DecreaseCount);

        assert_eq!(state.count(), 2);
        assert_eq!(state.focus(), 1);

        state.apply(ViewAction::DecreaseCount);
        state.apply(ViewAction::DecreaseCount);

        assert_eq!(state.count(), 1);
        assert_eq!(state.focus(), 0);
    }
}
