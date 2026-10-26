//! Key/event-to-action mapping and the action application policy: the default
//! keymap owns every binding, and applying an action executes at most one
//! application callback.

use ratatui::crossterm::event::{Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

use super::state::AppCommand;
use super::{ActionEffect, RunnerAction, RunnerState, TerminalApp};

/// Applies an action and executes only the bounded app callback it requests.
///
/// # Errors
///
/// Propagates the error from whichever callback the action requests:
/// [`TerminalApp::step`], [`TerminalApp::add_tile`],
/// [`TerminalApp::remove_tile`], or [`TerminalApp::on_action`]. A quit
/// invokes no callback and cannot fail. On error the [`RunnerState`]
/// transition has already been applied, but focus is not re-synced to the
/// app's tile count.
pub fn apply_action<A: TerminalApp>(
    app: &mut A,
    state: &mut RunnerState,
    action: RunnerAction,
) -> Result<ActionEffect, A::Error> {
    let effect = state.apply(action, app.mode(), app.tile_count());
    match effect.command {
        AppCommand::Step => app.step()?,
        AppCommand::AddTile => app.add_tile()?,
        AppCommand::RemoveTile => app.remove_tile()?,
        AppCommand::None => app.on_action(action, state)?,
        AppCommand::Quit => {}
    }
    state.sync_tile_count(app.tile_count());
    Ok(effect)
}

/// Maps a pressed key to the default runner keymap. Raw mode delivers Ctrl-C as a key press
/// rather than SIGINT, so it quits here; any other Control or Alt chord is unbound.
#[must_use]
pub fn action_for_key(key: KeyEvent) -> Option<RunnerAction> {
    if key.kind != KeyEventKind::Press {
        return None;
    }
    if key
        .modifiers
        .intersects(KeyModifiers::CONTROL | KeyModifiers::ALT)
    {
        return (key.modifiers.contains(KeyModifiers::CONTROL)
            && matches!(key.code, KeyCode::Char('c' | 'C')))
        .then_some(RunnerAction::Quit);
    }
    match key.code {
        KeyCode::Esc | KeyCode::Char('q') => Some(RunnerAction::Quit),
        KeyCode::Char(' ') => Some(RunnerAction::TogglePause),
        KeyCode::Char('.') => Some(RunnerAction::StepOnce),
        KeyCode::Right | KeyCode::Down | KeyCode::Tab | KeyCode::Char('j' | 'l' | 'n') => {
            Some(RunnerAction::FocusNext)
        }
        KeyCode::Left | KeyCode::Up | KeyCode::BackTab | KeyCode::Char('h' | 'k' | 'p') => {
            Some(RunnerAction::FocusPrevious)
        }
        KeyCode::Home => Some(RunnerAction::FocusFirst),
        KeyCode::End => Some(RunnerAction::FocusLast),
        KeyCode::Enter => Some(RunnerAction::ToggleZoom),
        KeyCode::Char('+' | '=') => Some(RunnerAction::IncreaseCount),
        KeyCode::Char('-') => Some(RunnerAction::DecreaseCount),
        KeyCode::Char('[') => Some(RunnerAction::Slower),
        KeyCode::Char(']') => Some(RunnerAction::Faster),
        KeyCode::Char('?') => Some(RunnerAction::ToggleHelp),
        _ => None,
    }
}

/// Maps a Crossterm event to a runner action. Resize never implies a step.
#[must_use]
pub fn action_for_event(event: Event) -> Option<RunnerAction> {
    match event {
        Event::Key(key) => action_for_key(key),
        Event::Resize(_, _) => Some(RunnerAction::Resize),
        Event::FocusGained | Event::FocusLost | Event::Mouse(_) | Event::Paste(_) => None,
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use ratatui::buffer::Buffer;
    use ratatui::layout::Rect;

    use super::super::RunnerMode;
    use super::super::test_support::{FakeApp, ManualClock};
    use super::*;

    #[test]
    fn keymap_covers_every_documented_binding_and_ignores_releases() {
        let bindings = [
            (KeyCode::Char('q'), RunnerAction::Quit),
            (KeyCode::Esc, RunnerAction::Quit),
            (KeyCode::Char(' '), RunnerAction::TogglePause),
            (KeyCode::Char('.'), RunnerAction::StepOnce),
            (KeyCode::Right, RunnerAction::FocusNext),
            (KeyCode::Down, RunnerAction::FocusNext),
            (KeyCode::Tab, RunnerAction::FocusNext),
            (KeyCode::Char('j'), RunnerAction::FocusNext),
            (KeyCode::Char('l'), RunnerAction::FocusNext),
            (KeyCode::Char('n'), RunnerAction::FocusNext),
            (KeyCode::Left, RunnerAction::FocusPrevious),
            (KeyCode::Up, RunnerAction::FocusPrevious),
            (KeyCode::BackTab, RunnerAction::FocusPrevious),
            (KeyCode::Char('h'), RunnerAction::FocusPrevious),
            (KeyCode::Char('k'), RunnerAction::FocusPrevious),
            (KeyCode::Char('p'), RunnerAction::FocusPrevious),
            (KeyCode::Home, RunnerAction::FocusFirst),
            (KeyCode::End, RunnerAction::FocusLast),
            (KeyCode::Enter, RunnerAction::ToggleZoom),
            (KeyCode::Char('+'), RunnerAction::IncreaseCount),
            (KeyCode::Char('='), RunnerAction::IncreaseCount),
            (KeyCode::Char('-'), RunnerAction::DecreaseCount),
            (KeyCode::Char('['), RunnerAction::Slower),
            (KeyCode::Char(']'), RunnerAction::Faster),
            (KeyCode::Char('?'), RunnerAction::ToggleHelp),
        ];
        for (code, action) in bindings {
            let press = KeyEvent::new(code, KeyModifiers::NONE);
            assert_eq!(action_for_key(press), Some(action), "key {code:?}");
        }
        // The `m` panel action was removed deliberately: no visible panel ever
        // consumed the state it mutated. The key must stay unbound until a
        // panel owner exists.
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::Char('m'), KeyModifiers::NONE,)),
            None
        );
        assert_eq!(
            action_for_event(Event::Resize(80, 24)),
            Some(RunnerAction::Resize)
        );

        let release = KeyEvent::new_with_kind(
            KeyCode::Char('q'),
            KeyModifiers::NONE,
            KeyEventKind::Release,
        );
        assert_eq!(action_for_key(release), None);
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::F(12), KeyModifiers::NONE,)),
            None
        );
        assert_eq!(action_for_event(Event::FocusGained), None);
    }

    #[test]
    fn ctrl_c_quits_and_modified_letters_are_unbound() {
        // Raw mode delivers Ctrl-C as a key press rather than SIGINT, so the keymap owns it.
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Some(RunnerAction::Quit)
        );
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::NONE)),
            None
        );
        // Control or Alt chords are not the plain binding they contain.
        for modifiers in [KeyModifiers::CONTROL, KeyModifiers::ALT] {
            for code in [KeyCode::Char('j'), KeyCode::Char('q'), KeyCode::Char(' ')] {
                assert_eq!(
                    action_for_key(KeyEvent::new(code, modifiers)),
                    None,
                    "{modifiers:?}+{code:?}"
                );
            }
        }
        // Shift stays transparent: terminals report `+`, `?` and BackTab with it.
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::Char('?'), KeyModifiers::SHIFT)),
            Some(RunnerAction::ToggleHelp)
        );
        assert_eq!(
            action_for_key(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT)),
            Some(RunnerAction::FocusPrevious)
        );
    }

    #[derive(Default)]
    struct ActionAwareApp {
        actions: Vec<RunnerAction>,
        tile_count: usize,
        steps: usize,
        adds: usize,
        removes: usize,
        closes: usize,
        fail_action: bool,
    }

    impl TerminalApp for ActionAwareApp {
        type Error = &'static str;

        fn mode(&self) -> RunnerMode {
            RunnerMode::Scalar
        }

        fn tile_count(&self) -> usize {
            self.tile_count
        }

        fn step_interval(&self) -> Duration {
            Duration::from_millis(10)
        }

        fn render(&self, _state: &RunnerState, _area: Rect, _buf: &mut Buffer) {}

        fn on_action(
            &mut self,
            action: RunnerAction,
            _state: &RunnerState,
        ) -> Result<(), Self::Error> {
            self.actions.push(action);
            if self.fail_action {
                Err("action failed")
            } else {
                Ok(())
            }
        }

        fn step(&mut self) -> Result<(), Self::Error> {
            self.steps += 1;
            Ok(())
        }

        fn add_tile(&mut self) -> Result<(), Self::Error> {
            self.adds += 1;
            self.tile_count += 1;
            Ok(())
        }

        fn remove_tile(&mut self) -> Result<(), Self::Error> {
            self.removes += 1;
            self.tile_count = self.tile_count.saturating_sub(1);
            Ok(())
        }

        fn close(&mut self) -> Result<(), Self::Error> {
            self.closes += 1;
            Ok(())
        }
    }

    #[test]
    fn action_hook_preserves_one_callback_error_and_quit_semantics() {
        let mut app = ActionAwareApp {
            tile_count: 2,
            ..ActionAwareApp::default()
        };
        let mut state = RunnerState::new(app.tile_count(), 0);

        apply_action(&mut app, &mut state, RunnerAction::FocusNext)
            .expect("runner action applies successfully");
        assert_eq!(app.actions, [RunnerAction::FocusNext]);
        assert_eq!((app.steps, app.adds, app.removes), (0, 0, 0));

        apply_action(&mut app, &mut state, RunnerAction::TogglePause)
            .expect("runner action applies successfully");
        assert_eq!(
            app.actions,
            [RunnerAction::FocusNext, RunnerAction::TogglePause]
        );
        apply_action(&mut app, &mut state, RunnerAction::StepOnce)
            .expect("runner action applies successfully");
        assert_eq!(app.steps, 1);
        assert_eq!(app.actions.len(), 2);

        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount)
            .expect("runner action applies successfully");
        assert_eq!((app.tile_count, app.adds), (3, 1));
        assert_eq!(app.actions.len(), 2);

        let quit = apply_action(&mut app, &mut state, RunnerAction::Quit)
            .expect("runner action applies successfully");
        assert!(quit.should_quit());
        assert_eq!(app.actions.len(), 2);
        assert_eq!(app.closes, 0);

        app.fail_action = true;
        let error = apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap_err();
        assert_eq!(error, "action failed");
        assert_eq!(app.actions.last(), Some(&RunnerAction::FocusPrevious));
        assert_eq!((app.steps, app.adds, app.removes, app.closes), (1, 1, 0, 0));
    }

    #[test]
    fn pure_actions_cover_state_and_mode_specific_commands() {
        let clock = ManualClock::new();
        let mut app = FakeApp::new(clock, Duration::from_millis(10));
        let mut state = RunnerState::new(app.tile_count(), 99);
        assert_eq!(state.focus(), 1);

        assert!(
            apply_action(&mut app, &mut state, RunnerAction::Quit)
                .expect("runner action applies successfully")
                .should_quit()
        );
        let running_step = apply_action(&mut app, &mut state, RunnerAction::StepOnce)
            .expect("runner action applies successfully");
        assert!(!running_step.should_step());
        assert_eq!(app.steps, 0);
        assert_eq!(state.status(), Some("pause before single-stepping"));

        let pause = apply_action(&mut app, &mut state, RunnerAction::TogglePause)
            .expect("runner action applies successfully");
        assert!(state.is_paused());
        assert!(pause.should_reschedule());
        let step = apply_action(&mut app, &mut state, RunnerAction::StepOnce)
            .expect("runner action applies successfully");
        assert!(step.should_step());
        assert_eq!(app.steps, 1);

        apply_action(&mut app, &mut state, RunnerAction::FocusNext)
            .expect("runner action applies successfully");
        assert_eq!(state.focus(), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious)
            .expect("runner action applies successfully");
        assert_eq!(state.focus(), 1);
        apply_action(&mut app, &mut state, RunnerAction::FocusFirst)
            .expect("runner action applies successfully");
        assert_eq!(state.focus(), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusLast)
            .expect("runner action applies successfully");
        assert_eq!(state.focus(), 1);
        apply_action(&mut app, &mut state, RunnerAction::ToggleZoom)
            .expect("runner action applies successfully");
        assert!(state.is_zoomed());
        apply_action(&mut app, &mut state, RunnerAction::ToggleHelp)
            .expect("runner action applies successfully");
        assert!(state.is_help_visible());

        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount)
            .expect("runner action applies successfully");
        assert_eq!((app.tile_count, app.adds), (3, 1));
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount)
            .expect("runner action applies successfully");
        assert_eq!((app.tile_count, app.removes), (2, 1));

        assert!(
            apply_action(&mut app, &mut state, RunnerAction::Faster)
                .expect("runner action applies successfully")
                .should_reschedule()
        );
        assert!(
            apply_action(&mut app, &mut state, RunnerAction::Faster)
                .expect("runner action applies successfully")
                .should_reschedule()
        );
        assert!(
            !apply_action(&mut app, &mut state, RunnerAction::Faster)
                .expect("runner action applies successfully")
                .should_reschedule()
        );
        assert_eq!(state.speed_multiplier(), 4.0);
        for _ in 0..4 {
            assert!(
                apply_action(&mut app, &mut state, RunnerAction::Slower)
                    .expect("runner action applies successfully")
                    .should_reschedule()
            );
        }
        assert!(
            !apply_action(&mut app, &mut state, RunnerAction::Slower)
                .expect("runner action applies successfully")
                .should_reschedule()
        );
        assert_eq!(state.speed_multiplier(), 0.25);

        app.tile_count = 1;
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount)
            .expect("runner action applies successfully");
        assert_eq!(app.removes, 1);
        assert_eq!(state.status(), Some("at least one scalar tile is required"));

        app.mode = RunnerMode::Vector;
        apply_action(&mut app, &mut state, RunnerAction::IncreaseCount)
            .expect("runner action applies successfully");
        assert_eq!(app.adds, 1);
        assert_eq!(
            state.status(),
            Some("vector width is fixed at 1 for this session")
        );
        apply_action(&mut app, &mut state, RunnerAction::DecreaseCount)
            .expect("runner action applies successfully");
        assert_eq!(app.removes, 1);
        assert_eq!(
            state.status(),
            Some("vector width is fixed at 1 for this session")
        );
        assert!(
            apply_action(&mut app, &mut state, RunnerAction::Resize)
                .expect("runner action applies successfully")
                .should_redraw()
        );
    }
}
