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

mod dispatch;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
mod resident;
mod scalar;
mod support;
mod vector;

use dispatch::{render_headless_view, run_interactive_view};

use std::collections::BTreeMap;

use crate::args::{ViewColor, ViewPixels, ViewRender, ViewRuntime};
use gymnasium::InfoValue;

use crate::{CliError, CliResult, native_env};

/// Upper bound on `--count`, `--width` and `--height`. Each sizes an allocation (one environment
/// per tile, one cell per headless position), so an unbounded value would abort the process
/// instead of reporting an error; no terminal shows more.
const MAX_VIEW_EXTENT: usize = 1024;

#[derive(Clone, Copy, Default)]
struct ViewOptions {
    render: Option<ViewRender>,
    pixels: Option<ViewPixels>,
    color: Option<ViewColor>,
    runtime: ViewRuntime,
}

#[derive(Clone, Debug, PartialEq)]
struct ViewState {
    env_id: String,
    count: usize,
    focus: usize,
    seed: u64,
    /// Construction-time parameter overrides, already resolved against the environment's
    /// published schema, applied identically to every tile or lane.
    params: BTreeMap<String, InfoValue>,
    render: Option<ViewRender>,
    pixels: Option<ViewPixels>,
    color: Option<ViewColor>,
    runtime: ViewRuntime,
}

impl ViewState {
    fn new(
        env_id: impl Into<String>,
        count: usize,
        focus: Option<usize>,
        seed: u64,
        params: BTreeMap<String, InfoValue>,
        options: ViewOptions,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "view --count must be greater than zero",
            ));
        }
        if count > MAX_VIEW_EXTENT {
            return Err(CliError::unsupported(format!(
                "view --count must be at most {MAX_VIEW_EXTENT}, got {count}"
            )));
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
            params,
            render: options.render,
            pixels: options.pixels,
            color: options.color,
            runtime: options.runtime,
        })
    }

    #[must_use]
    fn preview_config(&self) -> gymnasium::envs::NativeTextPreviewConfig {
        gymnasium::envs::NativeTextPreviewConfig::new(&self.env_id)
            .with_count(self.count)
            .with_seed(self.seed)
            .with_focus(Some(self.focus))
            .with_params_map(self.params.clone())
    }

    #[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
    const fn options(&self) -> ViewOptions {
        ViewOptions {
            render: self.render,
            pixels: self.pixels,
            color: self.color,
            runtime: self.runtime,
        }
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
        params,
        resident,
        render,
        pixels,
        color,
        runtime,
    } = request;
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }
    if usize::from(width.max(height)) > MAX_VIEW_EXTENT {
        return Err(CliError::unsupported(format!(
            "view --width and --height must each be at most {MAX_VIEW_EXTENT}, got {width}x{height}"
        )));
    }
    if vector && !interactive {
        return Err(CliError::unsupported(
            "view --vec requires --interactive; headless vector viewing is not supported",
        ));
    }
    // Refused rather than ignored: a resident view is already one fixed-width device environment
    // of N lanes, so `--vec` asks for something it is, and accepting the flag silently would
    // leave the operator believing it selected a different model.
    if vector && resident {
        return Err(CliError::unsupported(
            "view --resident is already a fixed-width device environment; --vec does not apply",
        ));
    }
    if !resident && runtime != ViewRuntime::Auto {
        return Err(CliError::unsupported("view --runtime requires --resident"));
    }

    let catalog = native_env::catalog()?;
    // A resident view resolves through discovery rather than through the registry: the
    // resident-only rows are deliberately absent from the registry, and refusing to VIEW the one
    // environment that exists only on the device would defeat the point of the flag.
    let canonical_id = if resident {
        native_env::discovered_env_id(&catalog, env_id)?
    } else {
        native_env::canonical_env_id(&catalog, env_id)?
    };
    let param_overrides = native_env::resolve_overrides(&catalog, &canonical_id, params)?;
    let state = ViewState::new(
        canonical_id,
        count,
        focus,
        seed,
        param_overrides,
        ViewOptions {
            render,
            pixels,
            color,
            runtime,
        },
    )?;

    if resident {
        return view_resident(&state, interactive, width, height, fallback_fps);
    }

    if interactive {
        return run_interactive_view(&catalog, &state, vector, fallback_fps);
    }

    out!("{}", render_headless_view(&catalog, &state, width, height)?);
    Ok(())
}

/// Dispatch the device-resident view, or explain why this build cannot.
///
/// A parameter override is refused here rather than ignored: the resident construction door takes
/// its own override map (the resident `Static` rule is stricter than the host one), and silently
/// dropping a `--param` would show a world the operator did not ask for.
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
fn view_resident(
    state: &ViewState,
    interactive: bool,
    width: u16,
    height: u16,
    fallback_fps: std::num::NonZeroU32,
) -> CliResult<()> {
    let use_cpu = match state.runtime {
        ViewRuntime::Auto => !cfg!(feature = "cubecl-wgpu"),
        ViewRuntime::Cpu => true,
        ViewRuntime::Wgpu => false,
    };
    if use_cpu {
        #[cfg(feature = "cubecl-cpu")]
        return view_resident_with_runtime::<cubecl::cpu::CpuRuntime>(
            state,
            interactive,
            width,
            height,
            fallback_fps,
        );
        #[cfg(not(feature = "cubecl-cpu"))]
        return Err(CliError::unsupported(
            "view --runtime cpu requires rebuilding the CLI with the cubecl-cpu feature",
        ));
    }
    #[cfg(feature = "cubecl-wgpu")]
    return view_resident_with_runtime::<cubecl::wgpu::WgpuRuntime>(
        state,
        interactive,
        width,
        height,
        fallback_fps,
    );
    #[cfg(not(feature = "cubecl-wgpu"))]
    Err(CliError::unsupported(
        "view --runtime wgpu requires rebuilding the CLI with the cubecl-wgpu feature",
    ))
}

#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
fn view_resident_with_runtime<R: gymnasium::backend::CubeClBackend>(
    state: &ViewState,
    interactive: bool,
    width: u16,
    height: u16,
    fallback_fps: std::num::NonZeroU32,
) -> CliResult<()> {
    if !state.params.is_empty() {
        return Err(CliError::unsupported(
            "view --resident does not accept --param yet; construct the resident environment \
             directly to retarget it",
        ));
    }
    if interactive {
        let app = resident::ResidentLiveApp::<R>::new(
            &state.env_id,
            state.count,
            state.seed,
            fallback_fps,
            state.options(),
        )?;
        return dispatch::run_resident_view(app, state.focus);
    }
    out!(
        "{}",
        resident::render_headless_resident_view::<R>(
            &state.env_id,
            state.count,
            state.focus,
            state.seed,
            width,
            height,
            state.options(),
        )?
    );
    Ok(())
}

#[cfg(not(any(feature = "cubecl-wgpu", feature = "cubecl-cpu")))]
fn view_resident(
    state: &ViewState,
    _interactive: bool,
    _width: u16,
    _height: u16,
    _fallback_fps: std::num::NonZeroU32,
) -> CliResult<()> {
    let feature = match state.runtime {
        ViewRuntime::Auto => "cubecl-wgpu or cubecl-cpu",
        ViewRuntime::Wgpu => "cubecl-wgpu",
        ViewRuntime::Cpu => "cubecl-cpu",
    };
    Err(CliError::unsupported(format!(
        "device-resident viewing of '{}' requires rebuilding the CLI with {feature}",
        state.env_id
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_state_validates_initial_count_and_focus() {
        let state = ViewState::new(
            "rs/classic_control/cart_pole",
            3,
            Some(2),
            7,
            BTreeMap::new(),
            ViewOptions::default(),
        )
        .unwrap();
        assert_eq!(state.count, 3);
        assert_eq!(state.focus, 2);

        assert!(
            ViewState::new(
                "rs/classic_control/cart_pole",
                0,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
        assert!(
            ViewState::new(
                "rs/classic_control/cart_pole",
                MAX_VIEW_EXTENT,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_ok()
        );
        assert!(
            ViewState::new(
                "rs/classic_control/cart_pole",
                MAX_VIEW_EXTENT + 1,
                None,
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
        assert!(
            ViewState::new(
                "rs/classic_control/cart_pole",
                3,
                Some(3),
                7,
                BTreeMap::new(),
                ViewOptions::default()
            )
            .is_err()
        );
    }
}
