//! Private cross-family policy owner of the view command (see the seam map in
//! [`super`]): deterministic per-tile seeding, render-output-to-visual
//! lowering shared by the scalar and vector families, close-on-failure and
//! cleanup composition, and the render-cadence rule that turns a native or
//! fallback FPS into a step interval.

use std::{fmt::Display, num::NonZeroU32, time::Duration};

use crate::args::{ViewColor, ViewPixels};
use gymnasium::RenderOutput;
use gymnasium_tui::{ColorMode, PixelMode, TileVisual, TileVisualError};

use crate::{CliError, CliResult, cleanup};

#[cfg(test)]
pub(super) const DEFAULT_FALLBACK_FPS: NonZeroU32 = NonZeroU32::new(20).unwrap();

#[derive(Clone)]
pub(super) struct Presentation {
    pub render: gymnasium::RenderMode,
    pub pixels: PixelMode,
    pub color: ColorMode,
}

impl Default for Presentation {
    fn default() -> Self {
        Self {
            render: gymnasium::RenderMode::Scene,
            pixels: PixelMode::Auto,
            color: ColorMode::TrueColor,
        }
    }
}

pub(super) fn tile_seed(base_seed: u64, index: usize) -> CliResult<u64> {
    let index = u64::try_from(index)
        .map_err(|_| CliError::unsupported(format!("tile index {index} does not fit in u64")))?;
    base_seed.checked_add(index).ok_or_else(|| {
        CliError::unsupported(format!(
            "view seed {base_seed} overflows u64 at tile {index}"
        ))
    })
}

pub(super) fn visual_for(env: &mut gymnasium::envs::AnyNativeFamilyEnv) -> CliResult<TileVisual> {
    visual_from_output(env.render()?, "scalar environment")
}

/// Lowers one typed render result through the TUI's tile intake.
///
/// Scene and RGB frame outputs both become tile visuals; the selected pixel
/// mode controls how any RGB frame appears in the terminal.
pub(super) fn visual_from_output(output: RenderOutput, context: &str) -> CliResult<TileVisual> {
    match TileVisual::from_render_output(output) {
        Ok(visual) => Ok(visual),
        Err(TileVisualError::NoOutput) => Err(CliError::unsupported(format!(
            "{context} returned no visual output"
        ))),
        Err(TileVisualError::Opaque { type_name }) => Err(CliError::unsupported(format!(
            "{context} returned unsupported opaque output '{type_name}'"
        ))),
        Err(_) => Err(CliError::unsupported(format!(
            "{context} returned a future unsupported render output"
        ))),
    }
}

pub(super) const fn pixel_mode(value: Option<ViewPixels>) -> PixelMode {
    let Some(value) = value else {
        return PixelMode::Auto;
    };
    match value {
        ViewPixels::Auto => PixelMode::Auto,
        ViewPixels::HalfBlock => PixelMode::HalfBlock,
        ViewPixels::Braille => PixelMode::Braille,
        ViewPixels::Ascii => PixelMode::Ascii,
    }
}

pub(super) fn color_mode(value: Option<ViewColor>, interactive: bool) -> ColorMode {
    match value.unwrap_or_default() {
        ViewColor::Auto if interactive => ColorMode::detect(),
        ViewColor::Auto | ViewColor::Truecolor => ColorMode::TrueColor,
        ViewColor::Indexed => ColorMode::Indexed,
        ViewColor::Ansi16 => ColorMode::Ansi16,
        ViewColor::Mono => ColorMode::Monochrome,
    }
}

pub(super) fn close_after_initialization_error(
    env: gymnasium::envs::AnyNativeFamilyEnv,
    primary: CliError,
    _index: usize,
) -> CliError {
    cleanup::run_with_cleanup(
        env,
        |_| Err::<(), _>(primary),
        gymnasium::envs::AnyNativeFamilyEnv::close,
    )
    .expect_err("injected initialization failure must remain an error")
}

pub(super) fn close_once<E>(
    closed: &mut bool,
    close: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    if *closed {
        return Ok(());
    }
    *closed = true;
    close()
}

pub(super) fn attempt_all<T, E>(
    items: &mut [T],
    mut operation: impl FnMut(&mut T) -> Result<(), E>,
) -> Vec<(usize, String)>
where
    E: Display,
{
    let mut errors = Vec::new();
    for (index, item) in items.iter_mut().enumerate() {
        if let Err(error) = operation(item) {
            errors.push((index, error.to_string()));
        }
    }
    errors
}

pub(super) fn with_cleanup(primary: CliError, cleanup: Vec<String>) -> CliError {
    if cleanup.is_empty() {
        primary
    } else {
        CliError::PrimaryAndCleanup {
            primary: Box::new(primary),
            cleanup: Box::new(CliError::unsupported(format!(
                "cleanup errors: {}",
                cleanup.join(" | ")
            ))),
        }
    }
}

pub(super) fn render_interval(fps: Option<u32>, fallback_fps: NonZeroU32) -> Duration {
    let fps = fps.filter(|fps| *fps > 0).unwrap_or(fallback_fps.get());
    Duration::from_nanos((1_000_000_000_u64 / u64::from(fps)).max(1))
}

#[cfg(test)]
mod tests {
    use gymnasium_tui::{ColorMode, PixelMode, runner::TerminalApp};

    use super::*;
    use crate::view::{scalar::ScalarLiveApp, vector::VectorLiveApp};

    #[test]
    fn live_view_scalar_and_vector_cadence_match_native_fps_and_configured_fallback() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let fallback = NonZeroU32::new(17).unwrap();
        let cases = [
            ("rs/classic_control/cart_pole", Duration::from_millis(20)),
            (
                "rs/classic_control/mountain_car",
                Duration::from_nanos(1_000_000_000 / 30),
            ),
            ("rs/classic_control/acrobot", Duration::from_millis(200)),
        ];

        for (env_id, expected) in cases {
            let mut scalar = ScalarLiveApp::new(
                catalog.clone(),
                env_id,
                1,
                13,
                std::collections::BTreeMap::new(),
                fallback,
            )
            .unwrap();
            let mut vector = VectorLiveApp::new(
                &catalog,
                env_id,
                2,
                13,
                std::collections::BTreeMap::new(),
                fallback,
            )
            .unwrap();
            assert_eq!(scalar.step_interval(), expected, "scalar {env_id}");
            assert_eq!(vector.step_interval(), expected, "vector {env_id}");
            assert_eq!(
                scalar.step_interval(),
                vector.step_interval(),
                "scalar/vector parity {env_id}"
            );
            scalar.close_all().unwrap();
            vector.close_vector().unwrap();
        }
        let fallback_interval = Duration::from_nanos(1_000_000_000 / 17);
        assert_eq!(render_interval(None, fallback), fallback_interval);
        assert_eq!(render_interval(Some(0), fallback), fallback_interval);
        assert_eq!(
            render_interval(None, NonZeroU32::MAX),
            Duration::from_nanos(1)
        );
    }

    #[test]
    fn close_collector_attempts_every_item_and_preserves_all_errors() {
        let mut items = [0_u8, 1, 2, 3];
        let mut attempted = Vec::new();

        let errors = attempt_all(&mut items, |item| {
            attempted.push(*item);
            match *item {
                1 => Err("close one"),
                3 => Err("close three"),
                _ => Ok(()),
            }
        });

        assert_eq!(attempted, [0, 1, 2, 3]);
        assert_eq!(
            errors,
            vec![(1, "close one".to_string()), (3, "close three".to_string())]
        );
        let combined = with_cleanup(
            CliError::unsupported("primary failure"),
            errors
                .into_iter()
                .map(|(index, error)| format!("tile {index}: {error}"))
                .collect(),
        );
        let message = combined.to_string();
        assert!(message.contains("primary failure"));
        assert!(message.contains("tile 1: close one"));
        assert!(message.contains("tile 3: close three"));
    }

    #[test]
    fn vector_live_view_failed_close_is_not_retried() {
        let mut closed = false;
        let mut attempts = 0;

        let first = close_once(&mut closed, || {
            attempts += 1;
            Err("injected close failure")
        });
        assert_eq!(first, Err("injected close failure"));
        assert!(closed);

        close_once(&mut closed, || {
            attempts += 1;
            Ok::<(), &str>(())
        })
        .unwrap();
        assert!(closed);

        close_once(&mut closed, || {
            attempts += 1;
            Ok::<(), &str>(())
        })
        .unwrap();
        assert_eq!(attempts, 1);
    }

    #[test]
    fn text_render_output_escapes_controls_but_preserves_lf() {
        let TileVisual::Text(text) = visual_from_output(
            RenderOutput::text("frame\nnext\r\u{1b}[31m\u{85}"),
            "test environment",
        )
        .unwrap() else {
            panic!("text render output must lower to a text visual");
        };

        assert_eq!(text, "frame\nnext\\r\\u{1b}[31m\\u{85}");
        assert!(
            text.chars()
                .all(|character| character == '\n' || !character.is_control()),
            "text render output contains a terminal control: {text:?}"
        );
    }

    #[test]
    fn view_presentation_maps_cli_modes_for_headless_and_interactive() {
        assert_eq!(pixel_mode(None), PixelMode::Auto);
        assert_eq!(pixel_mode(Some(ViewPixels::Auto)), PixelMode::Auto);
        assert_eq!(
            pixel_mode(Some(ViewPixels::HalfBlock)),
            PixelMode::HalfBlock
        );
        assert_eq!(pixel_mode(Some(ViewPixels::Braille)), PixelMode::Braille);
        assert_eq!(pixel_mode(Some(ViewPixels::Ascii)), PixelMode::Ascii);
        assert_eq!(color_mode(None, false), ColorMode::TrueColor);
        assert_eq!(
            color_mode(Some(ViewColor::Auto), false),
            ColorMode::TrueColor
        );
        assert_eq!(color_mode(Some(ViewColor::Auto), true), ColorMode::detect());
        assert_eq!(
            color_mode(Some(ViewColor::Truecolor), false),
            ColorMode::TrueColor
        );
        assert_eq!(
            color_mode(Some(ViewColor::Indexed), false),
            ColorMode::Indexed
        );
        assert_eq!(
            color_mode(Some(ViewColor::Ansi16), false),
            ColorMode::Ansi16
        );
        assert_eq!(
            color_mode(Some(ViewColor::Mono), false),
            ColorMode::Monochrome
        );
    }
}
