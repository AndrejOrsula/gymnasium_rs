//! Runner state, the [`TerminalApp`] contract, and terminal session entry points.
//!
//! The runner applies a shared keymap, help overlay, pacing policy, and terminal
//! cleanup around application callbacks. Public entry points and types are
//! re-exported here.

mod app;
#[cfg(feature = "envs")]
mod dashboard;
mod drive;
mod input;
mod render;
mod session;
mod state;
#[cfg(test)]
mod test_support;

pub use app::{RunnerConfig, RunnerError, TerminalApp};
#[cfg(feature = "envs")]
pub use dashboard::{DashboardApp, DashboardError};
pub use drive::{run_stderr, run_stdout};
pub use input::{action_for_event, action_for_key, apply_action};
pub use render::render_app;
pub use session::{validate_stderr_terminal, validate_stdout_terminal};
pub use state::{ActionEffect, RunnerAction, RunnerMode, RunnerState};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::test_support::{FakeTerminalOps, RestoreAwareApp};
    use super::*;
    use crate::Pacer;

    #[test]
    fn terminal_app_default_service_is_a_source_compatible_noop() {
        let ops = Arc::new(FakeTerminalOps::default());
        let mut app = RestoreAwareApp::new(ops);

        assert!(!app.service().expect("default application service succeeds"));
    }

    #[test]
    fn a_footer_diagnostic_clears_on_the_next_action() {
        let mut state = RunnerState::new(1, 0);
        let _ = state.apply(RunnerAction::StepOnce, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), Some("pause before single-stepping"));

        let _ = state.apply(RunnerAction::Resize, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), Some("pause before single-stepping"));
        let _ = state.apply(RunnerAction::TogglePause, RunnerMode::Scalar, 1);
        assert_eq!(state.status(), None);
        let effect = state.apply(RunnerAction::StepOnce, RunnerMode::Scalar, 1);
        assert!(effect.should_step());
        assert_eq!(state.status(), None);
    }

    #[test]
    fn scaled_zero_and_max_intervals_disable_pacing_without_panicking() {
        let base = Instant::now();
        let mut state = RunnerState::new(1, 0);
        assert_eq!(state.scaled_interval(Duration::ZERO), Duration::ZERO);
        let zero = Pacer::with_start(Some(state.scaled_interval(Duration::ZERO)), base);
        assert_eq!(zero.interval(), None);

        let _ = state.apply(RunnerAction::Slower, RunnerMode::Scalar, 1);
        assert_eq!(state.scaled_interval(Duration::MAX), Duration::MAX);
        let maximum = Pacer::with_start(Some(state.scaled_interval(Duration::MAX)), base);
        assert_eq!(maximum.interval(), None);
    }

    #[test]
    fn scaled_nonzero_intervals_never_round_down_to_disabled_pacing() {
        let base = Instant::now();
        let mut state = RunnerState::new(1, 0);
        for _ in 0..2 {
            let _ = state.apply(RunnerAction::Slower, RunnerMode::Scalar, 1);
        }

        for expected in [4, 2, 1, 1, 1].map(Duration::from_nanos) {
            let scaled = state.scaled_interval(Duration::from_nanos(1));
            assert_eq!(scaled, expected);
            assert_eq!(
                Pacer::with_start(Some(scaled), base).interval(),
                Some(expected)
            );
            let _ = state.apply(RunnerAction::Faster, RunnerMode::Scalar, 1);
        }
    }
}
