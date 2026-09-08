//! Private scalar live-view owner of the view command (see the seam map in
//! [`super`]): per-tile environment ownership — [`ScalarTile`] construction,
//! deterministic stepping, pending-reset handling, and close-once semantics —
//! plus the resizable [`ScalarLiveApp`] grid that adds/removes tiles at
//! runtime and collects every close error on shutdown.

use std::{num::NonZeroU32, time::Duration};

use gymnasium::{RenderMode, Scene};
use gymnasium_tui::{
    rendering::{Buffer, Rect, Widget},
    runner::{RunnerMode, RunnerState, TerminalApp},
    EnvGrid, EnvTile, TileContent, TileStatus,
};
use rand::{rngs::StdRng, SeedableRng};

use super::support::{
    attempt_all, close_after_initialization_error, render_interval, tile_seed, visual_for,
    with_cleanup,
};
use crate::{cleanup, formatting::escape_terminal_text, CliError, CliResult};

struct ScalarTile {
    index: usize,
    title: String,
    env: gymnasium::envs::AnyNativeFamilyEnv,
    observation: gymnasium::envs::Observation,
    rng: StdRng,
    reward: f64,
    step: u64,
    episode_return: f64,
    terminated: bool,
    truncated: bool,
    pending_reset: bool,
    text: String,
    scene: Option<Scene>,
    closed: bool,
}

impl ScalarTile {
    fn new(
        catalog: &gymnasium::envs::NativeEnvCatalog,
        env_id: &str,
        index: usize,
        base_seed: u64,
        params: &std::collections::BTreeMap<String, gymnasium::InfoValue>,
    ) -> CliResult<Self> {
        let seed = tile_seed(base_seed, index)?;
        let mut env = catalog.make_family(
            gymnasium::envs::NativeEnvConfig::new(env_id)
                .with_seed(seed)
                .with_render_mode(RenderMode::Scene)
                .with_params_map(params.clone()),
        )?;
        let observation = match env.reset() {
            Ok(reset) => reset.observation,
            Err(error) => {
                return Err(close_after_initialization_error(env, error.into(), index));
            }
        };
        let (scene, text) = match visual_for(&mut env) {
            Ok(visual) => visual,
            Err(error) => {
                return Err(close_after_initialization_error(env, error, index));
            }
        };

        Ok(Self {
            index,
            title: escape_terminal_text(&format!("{env_id} #{index}")),
            env,
            observation,
            rng: StdRng::seed_from_u64(seed),
            reward: 0.0,
            step: 0,
            episode_return: 0.0,
            terminated: false,
            truncated: false,
            pending_reset: false,
            text,
            scene,
            closed: false,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        if self.pending_reset {
            self.observation = self.env.reset()?.observation;
            self.reward = 0.0;
            self.step = 0;
            self.episode_return = 0.0;
            self.terminated = false;
            self.truncated = false;
            self.pending_reset = false;
            self.refresh_visual()?;
            return Ok(());
        }

        let transition = self.env.step_sampled(&mut self.rng)?;
        self.observation = transition.observation;
        self.reward = f64::from(transition.reward);
        self.step = self.step.saturating_add(1);
        self.episode_return += self.reward;
        self.terminated = transition.terminated;
        self.truncated = transition.truncated;
        self.pending_reset = self.terminated || self.truncated;
        self.refresh_visual()
    }

    fn refresh_visual(&mut self) -> CliResult<()> {
        let (scene, text) = visual_for(&mut self.env)?;
        self.scene = scene;
        self.text = text;
        Ok(())
    }

    fn status(&self) -> TileStatus {
        TileStatus::new(
            self.reward,
            self.step,
            self.episode_return,
            self.terminated,
            self.truncated,
        )
    }

    fn content(&self) -> TileContent<'_> {
        self.scene
            .as_ref()
            .map_or(TileContent::Text(&self.text), TileContent::Scene)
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
    catalog: gymnasium::envs::NativeEnvCatalog,
    env_id: String,
    base_seed: u64,
    /// Resolved construction-time overrides, reapplied whenever a tile is added.
    params: std::collections::BTreeMap<String, gymnasium::InfoValue>,
    tiles: Vec<ScalarTile>,
    step_interval: Duration,
}

impl ScalarLiveApp {
    pub(super) fn new(
        catalog: gymnasium::envs::NativeEnvCatalog,
        env_id: impl Into<String>,
        count: usize,
        base_seed: u64,
        params: std::collections::BTreeMap<String, gymnasium::InfoValue>,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "scalar live view requires at least one environment",
            ));
        }
        let env_id = env_id.into();
        let mut tiles = Vec::with_capacity(count);
        for index in 0..count {
            match ScalarTile::new(&catalog, &env_id, index, base_seed, &params) {
                Ok(tile) => tiles.push(tile),
                Err(primary) => {
                    let cleanup = close_scalar_tiles(&mut tiles);
                    return Err(with_cleanup(primary, cleanup));
                }
            }
        }
        let step_interval = render_interval(tiles[0].env.render_fps(), fallback_fps);

        Ok(Self {
            catalog,
            env_id,
            base_seed,
            params,
            tiles,
            step_interval,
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
        let tile = ScalarTile::new(
            &self.catalog,
            &self.env_id,
            index,
            self.base_seed,
            &self.params,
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
            CliError::unsupported(format!(
                "failed to close scalar tile {}: {error}",
                tile.index
            ))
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
        let tiles = self
            .tiles
            .iter()
            .map(|tile| EnvTile::new(&tile.title, tile.content()).status(tile.status()))
            .collect::<Vec<_>>();
        let grid = EnvGrid::new(&tiles)
            .focused_index(Some(state.focus()))
            .zoom_to_focused(state.is_zoomed());
        grid.render(area, buffer);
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

fn close_scalar_tiles(tiles: &mut [ScalarTile]) -> Vec<String> {
    attempt_all(tiles, ScalarTile::close)
        .into_iter()
        .map(|(index, error)| format!("tile {index}: {error}"))
        .collect()
}

#[cfg(test)]
mod tests {
    use gymnasium::{RenderOutput, TensorLike};

    use super::*;
    use crate::view::support::{visual_from_output, DEFAULT_FALLBACK_FPS};

    #[test]
    fn scalar_live_catalog_tiles_start_from_deterministic_visible_resets() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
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
                std::collections::BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();
            let mut second = ScalarLiveApp::new(
                catalog.clone(),
                &env_id,
                2,
                11,
                std::collections::BTreeMap::new(),
                DEFAULT_FALLBACK_FPS,
            )
            .unwrap();

            assert_eq!(first.tile_count(), 2);
            assert!(!first.step_interval().is_zero());
            for (index, (first_tile, second_tile)) in
                first.tiles.iter().zip(&second.tiles).enumerate()
            {
                assert_eq!(first_tile.index, index);
                assert_eq!(first_tile.title, format!("{env_id} #{index}"));
                assert_eq!(first_tile.status(), TileStatus::default());
                assert!(!first_tile.pending_reset);
                assert!(first_tile.scene.is_some());
                assert!(first_tile.text.is_empty());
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
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            29,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        for _ in 0..1_000 {
            app.tick().unwrap();
            if app.tiles[0].pending_reset {
                break;
            }
        }

        let terminal = app.tiles[0].status();
        assert!(app.tiles[0].pending_reset);
        assert!(terminal.terminated || terminal.truncated);
        assert_ne!(terminal.terminated, terminal.truncated);
        assert!(terminal.step > 0);
        assert!(app.tiles[0].scene.is_some());

        app.tick().unwrap();

        assert_eq!(app.tiles[0].status(), TileStatus::default());
        assert!(!app.tiles[0].pending_reset);
        assert!(app.tiles[0].scene.is_some());
        app.close_all().unwrap();
    }

    #[test]
    fn scalar_live_remove_and_readd_replays_same_seed_and_action_stream() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog.clone(),
            "rs/classic_control/mountain_car",
            2,
            41,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let mut reference = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/mountain_car",
            2,
            41,
            std::collections::BTreeMap::new(),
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
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            7,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        let (scene, text) = visual_for(&mut app.tiles[0].env).unwrap();
        assert!(scene.is_some());
        assert!(text.is_empty());

        let (scene, text) =
            visual_from_output(RenderOutput::text("fallback"), "test environment").unwrap();
        assert!(scene.is_none());
        assert_eq!(text, "fallback");
        app.close_all().unwrap();
    }

    #[test]
    fn scalar_live_renders_status_grid_through_terminal_app() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            2,
            5,
            std::collections::BTreeMap::new(),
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
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let error = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            2,
            u64::MAX,
            std::collections::BTreeMap::new(),
            DEFAULT_FALLBACK_FPS,
        )
        .err()
        .expect("second tile seed must overflow");

        assert!(error.to_string().contains("overflows u64 at tile 1"));
    }
}
