//! Private scalar live-view owner of the view command (see the seam map in
//! [`super`]): per-tile environment ownership — [`ScalarTile`] construction,
//! deterministic stepping, pending-reset handling, and close-once semantics —
//! plus the resizable [`ScalarLiveApp`] grid that adds/removes tiles at
//! runtime and collects every close error on shutdown.

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::time::Duration;

use gymnasium::InfoValue;
use gymnasium::envs::{AnyNativeFamilyEnv, NativeEnvCatalog, NativeEnvConfig, Observation};
use gymnasium_tui::rendering::{Buffer, Rect};
use gymnasium_tui::runner::{RunnerMode, RunnerState, TerminalApp};
use gymnasium_tui::{EpisodeProgress, TileStatus, TileVisual};
use rand::rngs::StdRng;

use super::command::MAX_VIEW_EXTENT;
use super::support::{self, Presentation};
use crate::{CliError, CliResult, cleanup};

struct ScalarTile {
    index: usize,
    title: String,
    env: AnyNativeFamilyEnv,
    observation: Observation,
    rng: StdRng,
    progress: EpisodeProgress,
    visual: TileVisual,
    closed: bool,
}

impl ScalarTile {
    fn new(
        catalog: &NativeEnvCatalog,
        env_id: &str,
        options: &BTreeMap<String, String>,
        index: usize,
        base_seed: u64,
        params: &BTreeMap<String, InfoValue>,
        presentation: Presentation,
    ) -> CliResult<Self> {
        use rand::SeedableRng;

        let seed = support::tile_seed(base_seed, index)?;
        let mut env = catalog.make_family(
            NativeEnvConfig::new(env_id)
                .with_options(options.clone())
                .with_seed(seed)
                .with_render_mode(presentation.render)
                .with_params_map(params.clone()),
        )?;
        let observation = match env.reset() {
            Ok(reset) => reset.observation,
            Err(error) => {
                return Err(support::close_after_initialization_error(
                    env,
                    error.into(),
                    AnyNativeFamilyEnv::close,
                ));
            }
        };
        let visual = match support::visual_for(&mut env) {
            Ok(visual) => visual,
            Err(error) => {
                return Err(support::close_after_initialization_error(
                    env,
                    error,
                    AnyNativeFamilyEnv::close,
                ));
            }
        };

        Ok(Self {
            index,
            title: support::tile_title(env.spec().identity(), index),
            env,
            observation,
            rng: StdRng::seed_from_u64(seed),
            progress: EpisodeProgress::new(),
            visual,
            closed: false,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        if self.progress.pending_reset() {
            self.observation = self.env.reset()?.observation;
            self.progress.on_reset();
            self.refresh_visual()?;
            return Ok(());
        }

        let transition = self.env.step_sampled(&mut self.rng)?;
        self.observation = transition.observation;
        self.progress.on_transition(
            f64::from(transition.reward),
            transition.terminated,
            transition.truncated,
        );
        self.refresh_visual()
    }

    fn refresh_visual(&mut self) -> CliResult<()> {
        self.visual = support::visual_for(&mut self.env)?;
        Ok(())
    }

    fn status(&self) -> TileStatus {
        self.progress.status()
    }

    fn close(&mut self) -> CliResult<()> {
        if self.closed {
            return Ok(());
        }
        self.closed = true;
        self.env.close().map_err(cleanup::provider_unknown_close)
    }
}

impl Drop for ScalarTile {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

pub(super) struct ScalarLiveApp {
    catalog: NativeEnvCatalog,
    env_id: String,
    /// Row options selecting the viewed combination, reapplied whenever a tile is added.
    options: BTreeMap<String, String>,
    base_seed: u64,
    /// Resolved construction-time overrides, reapplied whenever a tile is added.
    params: BTreeMap<String, InfoValue>,
    tiles: Vec<ScalarTile>,
    step_interval: Duration,
    presentation: Presentation,
}

impl ScalarLiveApp {
    #[cfg(test)]
    pub(super) fn new(
        catalog: NativeEnvCatalog,
        env_id: impl Into<String>,
        count: usize,
        base_seed: u64,
        params: BTreeMap<String, InfoValue>,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        Self::new_with_presentation(
            catalog,
            support::ViewEnv::new(env_id, BTreeMap::new()),
            count,
            base_seed,
            params,
            fallback_fps,
            Presentation::default(),
        )
    }

    pub(super) fn new_with_presentation(
        catalog: NativeEnvCatalog,
        env: support::ViewEnv,
        count: usize,
        base_seed: u64,
        params: BTreeMap<String, InfoValue>,
        fallback_fps: NonZeroU32,
        presentation: Presentation,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "scalar live view requires at least one environment",
            ));
        }
        let support::ViewEnv {
            id: env_id,
            options,
        } = env;
        let mut tiles = Vec::with_capacity(count);
        for index in 0..count {
            match ScalarTile::new(
                &catalog,
                &env_id,
                &options,
                index,
                base_seed,
                &params,
                presentation.clone(),
            ) {
                Ok(tile) => tiles.push(tile),
                Err(primary) => {
                    let cleanup = close_scalar_tiles(&mut tiles);
                    return Err(support::with_cleanup(primary, cleanup));
                }
            }
        }
        let step_interval = support::render_interval(tiles[0].env.render_fps(), fallback_fps);

        Ok(Self {
            catalog,
            env_id,
            options,
            base_seed,
            params,
            tiles,
            step_interval,
            presentation,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        for tile in &mut self.tiles {
            tile.tick()?;
        }
        Ok(())
    }

    fn add_scalar_tile(&mut self) -> CliResult<()> {
        let index = self.tiles.len();
        if index >= MAX_VIEW_EXTENT {
            return Err(CliError::unsupported(format!(
                "view shows at most {MAX_VIEW_EXTENT} tiles"
            )));
        }
        let tile = ScalarTile::new(
            &self.catalog,
            &self.env_id,
            &self.options,
            index,
            self.base_seed,
            &self.params,
            self.presentation.clone(),
        )?;
        self.tiles.push(tile);
        Ok(())
    }

    fn remove_scalar_tile(&mut self) -> CliResult<()> {
        if self.tiles.len() <= 1 {
            return Err(CliError::unsupported(
                "at least one scalar tile is required",
            ));
        }
        let mut tile = self
            .tiles
            .pop()
            .expect("scalar tile count was checked before removal");
        tile.close().map_err(|error| {
            CliError::context(
                format!("failed to close scalar tile {}: {error}", tile.index),
                error,
            )
        })
    }

    pub(super) fn close_all(&mut self) -> CliResult<()> {
        let errors = close_scalar_tiles(&mut self.tiles);
        if errors.is_empty() {
            Ok(())
        } else {
            Err(CliError::unsupported(format!(
                "failed to close scalar environments: {}",
                errors.join(" | ")
            )))
        }
    }
}

impl TerminalApp for ScalarLiveApp {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Scalar
    }

    fn tile_count(&self) -> usize {
        self.tiles.len()
    }

    fn step_interval(&self) -> Duration {
        self.step_interval
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        support::render_tiles(
            self.tiles
                .iter()
                .map(|tile| (tile.title.as_str(), &tile.visual, tile.status())),
            &self.presentation,
            state,
            area,
            buffer,
        );
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        self.tick()
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        self.add_scalar_tile()
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        self.remove_scalar_tile()
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        self.close_all()
    }
}

#[must_use]
fn close_scalar_tiles(tiles: &mut [ScalarTile]) -> Vec<String> {
    support::attempt_all(tiles, ScalarTile::close)
        .into_iter()
        .map(|(index, error)| format!("tile {index}: {error}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use gymnasium::{RenderOutput, TensorLike};

    use super::*;
    use crate::view::support::DEFAULT_FALLBACK_FPS;

    #[test]
    fn adding_tiles_stops_at_the_view_extent() {
        let mut app = ScalarLiveApp::new(
            NativeEnvCatalog::new().unwrap(),
            "rs/classic_control/cart_pole",
            MAX_VIEW_EXTENT - 1,
            3,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        TerminalApp::add_tile(&mut app).expect("the last tile within the extent is admitted");
        assert_eq!(app.tile_count(), MAX_VIEW_EXTENT);
        let error = TerminalApp::add_tile(&mut app).expect_err("one tile past the extent");
        assert!(error.to_string().contains("at most 1024 tiles"), "{error}");
        assert_eq!(app.tile_count(), MAX_VIEW_EXTENT);
    }

    #[test]
    fn scalar_live_catalog_tiles_start_from_deterministic_visible_resets() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let env_ids = catalog
            .ids()
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();

        for env_id in env_ids {
            let mut first = ScalarLiveApp::new(
                catalog.clone(),
                &env_id,
                2,
                11,
                BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();
            let mut second = ScalarLiveApp::new(
                catalog.clone(),
                &env_id,
                2,
                11,
                BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();

            assert_eq!(first.tile_count(), 2);
            assert!(!first.step_interval().is_zero());
            for (index, (first_tile, second_tile)) in
                first.tiles.iter().zip(&second.tiles).enumerate()
            {
                assert_eq!(first_tile.index, index);
                assert_eq!(
                    first_tile.title,
                    support::tile_title(first_tile.env.spec().identity(), index)
                );
                assert_eq!(first_tile.status(), TileStatus::default());
                assert!(!first_tile.progress.pending_reset());
                assert!(matches!(first_tile.visual, TileVisual::Scene(_)));
                assert_eq!(
                    first_tile.observation.to_vec().unwrap(),
                    second_tile.observation.to_vec().unwrap()
                );
            }

            first.close_all().unwrap();
            second.close_all().unwrap();
        }
    }

    #[test]
    fn scalar_live_terminal_frame_survives_until_reset_only_tick() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            29,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        for _ in 0..1_000 {
            app.tick().unwrap();
            if app.tiles[0].progress.pending_reset() {
                break;
            }
        }

        let terminal = app.tiles[0].status();
        assert!(app.tiles[0].progress.pending_reset());
        assert!(terminal.terminated || terminal.truncated);
        assert_ne!(terminal.terminated, terminal.truncated);
        assert!(terminal.step > 0);
        assert!(matches!(app.tiles[0].visual, TileVisual::Scene(_)));

        app.tick().unwrap();

        assert_eq!(app.tiles[0].status(), TileStatus::default());
        assert!(!app.tiles[0].progress.pending_reset());
        assert!(matches!(app.tiles[0].visual, TileVisual::Scene(_)));
        app.close_all().unwrap();
    }

    #[test]
    fn scalar_live_remove_and_readd_replays_same_seed_and_action_stream() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog.clone(),
            "rs/classic_control/mountain_car",
            2,
            41,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let mut reference = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/mountain_car",
            2,
            41,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let initial = app.tiles[1].observation.to_vec().unwrap();

        reference.tiles[1].tick().unwrap();
        let expected_after_step = reference.tiles[1].observation.to_vec().unwrap();
        let expected_status = reference.tiles[1].status();

        app.remove_scalar_tile().unwrap();
        assert_eq!(app.tile_count(), 1);
        app.add_scalar_tile().unwrap();
        assert_eq!(app.tiles[1].observation.to_vec().unwrap(), initial);

        app.tiles[1].tick().unwrap();
        assert_eq!(
            app.tiles[1].observation.to_vec().unwrap(),
            expected_after_step
        );
        assert_eq!(app.tiles[1].status(), expected_status);

        app.close_all().unwrap();
        reference.close_all().unwrap();
    }

    #[test]
    fn scalar_live_consumes_typed_scene_and_text_outputs() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            7,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        let visual = support::visual_for(&mut app.tiles[0].env).unwrap();
        assert!(matches!(visual, TileVisual::Scene(_)));

        let visual =
            support::visual_from_output(RenderOutput::text("fallback"), "test environment")
                .unwrap();
        assert_eq!(visual, TileVisual::Text("fallback".to_string()));
        app.close_all().unwrap();
    }

    #[test]
    fn scalar_live_renders_status_grid_through_terminal_app() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            2,
            5,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        app.tick().unwrap();
        let state = RunnerState::new(2, 1);
        let area = Rect::new(0, 0, 140, 16);
        let mut buffer = Buffer::empty(area);

        TerminalApp::render(&app, &state, area, &mut buffer);
        let output = gymnasium_tui::buffer_to_string(&buffer);

        assert!(output.contains("rs/classic_control/cart_pole #0"));
        assert!(output.contains("rs/classic_control/cart_pole #1"));
        assert!(output.contains("step=1"));
        assert!(output.contains("term=false trunc=false"));
        app.close_all().unwrap();
    }

    #[test]
    fn scalar_seed_overflow_closes_already_created_tiles() {
        let catalog = NativeEnvCatalog::new().unwrap();
        let error = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            2,
            u64::MAX,
            BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .err()
        .expect("second tile seed must overflow");

        assert!(error.to_string().contains("overflows u64 at tile 1"));
    }
}
