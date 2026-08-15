//! Deterministic headless grid rendering and live interactive terminal
//! viewing of native environments behind the CLI `view` command (features
//! `envs` + `ratatui`).
//!
//! # Private seam map
//!
//! The view command's cross-cutting concerns each have ONE private owner:
//!
//! - `scalar` — the scalar live-view model: per-tile environment ownership
//!   (`ScalarTile` construction, deterministic stepping, pending-reset
//!   handling, close-once semantics) and the resizable `ScalarLiveApp` grid
//!   with its close-all error collection.
//! - `vector` — the vector live-view model: the fixed-width `VectorLiveApp`
//!   over one native vector environment, its per-worker `VectorWorker`
//!   mirrors, batched action/observation plumbing, and the NextStep-autoreset
//!   worker-update rules (`apply_vector_worker_update`) that reject
//!   mismatched reset semantics without mutating worker state.
//! - `dispatch` — command-surface composition: the `LiveViewApp`
//!   scalar/vector dispatch enum behind one `TerminalApp`, the interactive
//!   runner entry (`run_interactive_view`), and the deterministic headless
//!   grid renderer (`render_headless_view`).
//! - `support` — cross-family policy helpers: deterministic per-tile seeding
//!   (`tile_seed`), render-output-to-visual lowering (`visual_for`,
//!   `visual_from_output`), close-on-failure and cleanup composition
//!   (`close_after_initialization_error`, `close_once`, `attempt_all`,
//!   `with_cleanup`), and render cadence (`render_interval`).
//!
//! This module keeps the [`view`] entry point consumed by `main` and the
//! validated [`ViewState`] shared by headless and interactive dispatch.

mod dispatch;
mod scalar;
mod support;
mod vector;

use dispatch::{render_headless_view, run_interactive_view};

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

    #[must_use]
    fn preview_config(&self) -> gymnasium::envs::NativeTextPreviewConfig {
        gymnasium::envs::NativeTextPreviewConfig::new(&self.env_id)
            .with_count(self.count)
            .with_seed(self.seed)
            .with_focus(Some(self.focus))
    }
}

pub(super) fn view(request: crate::ViewRequest<'_>) -> CliResult<()> {
    let crate::ViewRequest {
        env_id,
        interactive,
        vector,
        count,
        focus,
        width,
        height,
        seed,
        fallback_fps,
    } = request;
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }
    if vector && !interactive {
        return Err(CliError::unsupported(
            "view --vec requires --interactive; headless vector viewing is not supported",
        ));
    }

    let catalog = native_env::catalog()?;
    let canonical_id = native_env::canonical_env_id(&catalog, env_id)?;
    let state = ViewState::new(canonical_id, count, focus, seed)?;

    if interactive {
        return run_interactive_view(&catalog, &state, vector, fallback_fps);
    }

    print!("{}", render_headless_view(&catalog, &state, width, height)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_state_validates_initial_count_and_focus() {
        let state = ViewState::new("rs/classic_control/cart_pole", 3, Some(2), 7).unwrap();
        assert_eq!(state.count, 3);
        assert_eq!(state.focus, 2);

        assert!(ViewState::new("rs/classic_control/cart_pole", 0, None, 7).is_err());
        assert!(ViewState::new("rs/classic_control/cart_pole", 3, Some(3), 7).is_err());
    }
}
