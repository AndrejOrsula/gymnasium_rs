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
//!   runner entry (`run_interactive_view`), the resident entry
//!   (`run_resident_view`), and the deterministic headless grid renderer
//!   (`render_headless_view`).
//! - `command` — the CLI entry, validated [`ViewState`], option and state
//!   construction, and resident runtime selection.
//! - `support` — cross-family policy helpers: deterministic per-tile seeding
//!   (`tile_seed`), escaped tile titles (`tile_title`), the scalar/vector live
//!   grid (`render_tiles`), render-output-to-visual lowering (`visual_for`,
//!   `visual_from_output`), close-on-failure and cleanup composition
//!   (`close_after_initialization_error`, `close_once`, `attempt_all`,
//!   `with_cleanup`), render cadence (`render_interval`), and picture
//!   presentation (`Presentation`, `pixel_mode`, `color_mode`).
//! - `resident` (`cubecl-wgpu` or `cubecl-cpu`) — the runtime-generic
//!   `ResidentLiveApp` and the headless `render_headless_resident_view`.
//!
//! This module keeps the [`view`] entry point consumed by `main` and the
//! validated [`ViewState`] shared by headless and interactive dispatch.

mod command;
mod dispatch;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
mod resident;
mod scalar;
mod support;
mod vector;

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use command::ViewOptions;
use command::ViewState;
pub(super) use command::view;
