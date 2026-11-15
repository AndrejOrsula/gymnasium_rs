//! Private composition owner of the view command surface (see the seam map in
//! [`super`]): the [`LiveViewApp`] scalar/vector dispatch enum that presents
//! both families behind one `TerminalApp`, the interactive runner entry
//! ([`run_interactive_view`]), and the deterministic headless grid renderer
//! ([`render_headless_view`]).

use std::num::NonZeroU32;
use std::time::Duration;

use gymnasium::RenderMode;
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
use gymnasium::backend::CubeClBackend;
use gymnasium::envs::NativeEnvCatalog;
use gymnasium::envs::{AnyNativeFamilyEnv, NativeEnvConfig, NativeTextPreview};
use gymnasium_tui::headless;
use gymnasium_tui::rendering::{Buffer, Rect};
use gymnasium_tui::runner::{RunnerConfig, RunnerMode, RunnerState, TerminalApp};
use gymnasium_tui::{EnvTile, HeadlessTextTile};

use super::ViewState;
use super::scalar::ScalarLiveApp;
use super::support::{self, Presentation};
use super::vector::VectorLiveApp;
use crate::args::ViewRender;
use crate::formatting::{escape_terminal_text, escape_terminal_text_preserving_newlines};
use crate::{CliError, CliResult, cleanup, picture};

/// Both variants are boxed: each live model owns per-tile or per-lane state whose size is
/// unrelated to the other's, so keeping the dispatch enum one pointer wide means neither model
/// pays for the other's growth.
enum LiveViewApp {
    Scalar(Box<ScalarLiveApp>),
    Vector(Box<VectorLiveApp>),
}

impl LiveViewApp {
    fn try_new(
        catalog: &NativeEnvCatalog,
        state: &ViewState,
        vector: bool,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        let presentation = view_presentation(state, true);
        if vector {
            VectorLiveApp::new_with_presentation(
                catalog,
                support::ViewEnv::new(state.env_id.clone(), state.options.clone()),
                state.count,
                state.seed,
                state.params.clone(),
                fallback_fps,
                presentation,
            )
            .map(Box::new)
            .map(Self::Vector)
        } else {
            ScalarLiveApp::new_with_presentation(
                catalog.clone(),
                support::ViewEnv::new(state.env_id.clone(), state.options.clone()),
                state.count,
                state.seed,
                state.params.clone(),
                fallback_fps,
                presentation,
            )
            .map(Box::new)
            .map(Self::Scalar)
        }
    }
}

/// The one mapping from the view arguments to a [`Presentation`]. `interactive` lets an `auto`
/// color request probe the terminal, which the live runner does and the headless grid never does.
fn view_presentation(state: &ViewState, interactive: bool) -> Presentation {
    Presentation {
        render: render_mode(state.render.unwrap_or_default()),
        pixels: picture::pixel_mode(state.pixels),
        color: picture::color_mode(state.color, interactive),
    }
}

fn render_mode(mode: ViewRender) -> RenderMode {
    match mode {
        ViewRender::Scene => RenderMode::Scene,
        ViewRender::Rgb => RenderMode::Image,
    }
}

impl TerminalApp for LiveViewApp {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        match self {
            Self::Scalar(app) => app.mode(),
            Self::Vector(app) => app.mode(),
        }
    }

    fn tile_count(&self) -> usize {
        match self {
            Self::Scalar(app) => app.tile_count(),
            Self::Vector(app) => app.tile_count(),
        }
    }

    fn step_interval(&self) -> Duration {
        match self {
            Self::Scalar(app) => app.step_interval(),
            Self::Vector(app) => app.step_interval(),
        }
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        match self {
            Self::Scalar(app) => app.render(state, area, buffer),
            Self::Vector(app) => app.render(state, area, buffer),
        }
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Scalar(app) => app.step(),
            Self::Vector(app) => app.step(),
        }
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Scalar(app) => app.add_tile(),
            Self::Vector(app) => app.add_tile(),
        }
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Scalar(app) => app.remove_tile(),
            Self::Vector(app) => app.remove_tile(),
        }
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        match self {
            Self::Scalar(app) => app.close(),
            Self::Vector(app) => app.close(),
        }
    }
}

pub(super) fn render_headless_view(
    catalog: &NativeEnvCatalog,
    state: &ViewState,
    width: u16,
    height: u16,
) -> CliResult<String> {
    if state.render.is_some() || state.pixels.is_some() || state.color.is_some() {
        return render_configured_headless_view(catalog, state, width, height);
    }
    let preview = NativeTextPreview::render(catalog, state.preview_config())?;
    // One pass over the frames produces both escaped fields; the previous form
    // walked the frame list three times and built two separate collections.
    let escaped = preview
        .frames()
        .iter()
        .map(|frame| {
            (
                escape_terminal_text(frame.title()),
                escape_terminal_text_preserving_newlines(frame.text()),
            )
        })
        .collect::<Vec<_>>();
    let tiles = preview
        .frames()
        .iter()
        .zip(&escaped)
        .map(|(frame, (title, text))| HeadlessTextTile::new(title, text).focused(frame.focused()))
        .collect::<Vec<_>>();
    Ok(gymnasium_tui::render_text_grid(&tiles, width, height))
}

fn render_configured_headless_view(
    catalog: &NativeEnvCatalog,
    state: &ViewState,
    width: u16,
    height: u16,
) -> CliResult<String> {
    let presentation = view_presentation(state, false);
    let mut titles = Vec::with_capacity(state.count);
    let mut visuals = Vec::with_capacity(state.count);
    for index in 0..state.count {
        let seed = support::tile_seed(state.seed, index)?;
        let env = catalog.make_family(
            NativeEnvConfig::new(&state.env_id)
                .with_options(state.options.clone())
                .with_seed(seed)
                .with_render_mode(presentation.render.clone())
                .with_params_map(state.params.clone()),
        )?;
        // The rendered visual owns its data, so each environment closes before the next opens.
        let visual = cleanup::run_with_cleanup(
            env,
            |env| {
                env.reset()?;
                gymnasium_tui::TileVisual::from_render_output(env.render()?).map_err(|error| {
                    CliError::context(format!("headless view render failed: {error}"), error)
                })
            },
            AnyNativeFamilyEnv::close,
        )?;
        titles.push(support::tile_title(
            &gymnasium::EnvIdentity::new(&state.env_id, state.options.clone()),
            index,
        ));
        visuals.push(visual);
    }
    let tiles = titles
        .iter()
        .zip(&visuals)
        .map(|(title, visual)| {
            EnvTile::new(title, visual.content())
                .focused(false)
                .pixel_mode(presentation.pixels)
                .color_mode(presentation.color)
        })
        .collect::<Vec<_>>();
    let grid = gymnasium_tui::EnvGrid::new(&tiles).focused_index(Some(state.focus));
    Ok(headless::render_env_grid(&grid, width, height))
}

pub(super) fn run_interactive_view(
    catalog: &NativeEnvCatalog,
    state: &ViewState,
    vector: bool,
    fallback_fps: NonZeroU32,
) -> CliResult<()> {
    crate::run_terminal_app(
        RunnerConfig {
            focus: state.focus,
            ..RunnerConfig::default()
        },
        || LiveViewApp::try_new(catalog, state, vector, fallback_fps),
    )
}

/// Run the interactive device-resident view through the same runner every other live view uses.
///
/// The resident app is not a `LiveViewApp` variant: that enum's two variants are host models that
/// share tile mutation and close semantics, and a resident environment has neither. Sharing the
/// RUNNER is the part that matters, and that is what this does.
#[cfg(any(feature = "cubecl-wgpu", feature = "cubecl-cpu"))]
pub(super) fn run_resident_view<R: CubeClBackend>(
    app: super::resident::ResidentLiveApp<R>,
    focus: usize,
) -> CliResult<()> {
    crate::run_terminal_app(
        RunnerConfig {
            focus,
            ..RunnerConfig::default()
        },
        || Ok(app),
    )
}
