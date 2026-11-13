//! Private resident live-view owner of the view command (feature `ratatui` plus
//! `cubecl-wgpu` or `cubecl-cpu`): the runtime-generic counterpart of the `scalar` and
//! `vector` live models.
//!
//! A resident environment keeps its whole state in its CubeCL runtime, so this owner never
//! holds an observation. It holds the environment and refreshes one view per
//! lane after each step: a [`Scene`](gymnasium::Scene) for the state-space
//! rows and an RGB [`RenderFrame`](gymnasium::RenderFrame) for the pixel row.
//! Redraws draw these cached views with the portable image widget in the
//! selected `--pixels`/`--color` mode;
//! `--render` swaps scenes and rasterized frames. The same views feed the headless grid
//! (`render_headless_resident_view`). This app does not opt into terminal graphics protocols. Actions come from one seeded host RNG per
//! lane, uploaded through the environment's own checked host-action door, so
//! the viewer needs no device vocabulary of its own.

use std::num::NonZeroU32;
use std::time::Duration;

use crate::args::ViewRender;
use gymnasium::backend::CubeClBackend;
use gymnasium::envs::classic_control::{
    ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, ResidentSceneEnv,
};
use gymnasium::envs::{
    ResidentAcrobot, ResidentCartPole, ResidentFlappy, ResidentMountainCar,
    ResidentMountainCarContinuous, ResidentPendulum, ResidentPointMass,
};
use gymnasium_tui::rendering::{Buffer, Rect, Widget};
use gymnasium_tui::runner::{RunnerMode, RunnerState, TerminalApp};
use gymnasium_tui::{EnvGrid, EnvTile, TileVisual};
use rand::rngs::StdRng;

use crate::picture;
use crate::{CliError, CliResult};

use super::ViewOptions;
use super::support;

/// Frames per second a resident view falls back to.
///
/// Resident rows publish no `render_fps` (they are a device tier, not a
/// Gymnasium spec), so the viewer's own cadence is the only one there is.
const RESIDENT_FALLBACK_FPS: Option<u32> = None;

/// The device-resident environments a terminal view can drive.
///
/// A closed set rather than a trait object: the two resident traits differ in
/// action dtype, and erasing that difference here would only move the same
/// match one level down while losing the typed action row.
enum ResidentEnv<R: CubeClBackend> {
    Acrobot(Box<ResidentAcrobot<R>>),
    CartPole(Box<ResidentCartPole<R>>),
    Flappy(Box<ResidentFlappy<R>>),
    Pendulum(Box<ResidentPendulum<R>>),
    MountainCar(Box<ResidentMountainCar<R>>),
    MountainCarContinuous(Box<ResidentMountainCarContinuous<R>>),
    PointMass(Box<ResidentPointMass<R>>),
}

impl<R: CubeClBackend> ResidentEnv<R> {
    /// Construct the resident environment a catalog ID names.
    ///
    /// The ID vocabulary is the catalog's, including its aliases, so
    /// `view --resident` and every other command name the same environments.
    fn try_new(
        env_id: &str,
        env_options: &std::collections::BTreeMap<String, String>,
        lanes: usize,
        seed: u64,
    ) -> CliResult<Self> {
        let catalog = gymnasium::envs::NativeEnvCatalog::new()?;
        let descriptor = catalog.descriptor_with_options(env_id, env_options)?;
        let discrete = descriptor
            .options()
            .get("action")
            .is_some_and(|value| value == "discrete");
        let env = match descriptor.id() {
            "rs/classic_control/acrobot" if discrete => {
                Self::Acrobot(Box::new(ResidentAcrobot::<R>::try_new(lanes, seed)?))
            }
            "rs/classic_control/cart_pole" if discrete => {
                Self::CartPole(Box::new(ResidentCartPole::<R>::try_new(lanes, seed)?))
            }
            "rs/classic_control/flappy" => {
                Self::Flappy(Box::new(ResidentFlappy::<R>::try_new(lanes, seed)?))
            }
            "rs/classic_control/pendulum" => {
                Self::Pendulum(Box::new(ResidentPendulum::<R>::try_new(lanes, seed)?))
            }
            "rs/classic_control/mountain_car" if discrete => {
                Self::MountainCar(Box::new(ResidentMountainCar::<R>::try_new(lanes, seed)?))
            }
            "rs/classic_control/mountain_car" => Self::MountainCarContinuous(Box::new(
                ResidentMountainCarContinuous::<R>::try_new(lanes, seed)?,
            )),
            "rs/classic_control/point_mass" => {
                Self::PointMass(Box::new(ResidentPointMass::<R>::try_new(lanes, seed)?))
            }
            other => {
                return Err(CliError::unsupported(format!(
                    "environment '{other}' ships no device-resident implementation; \
                     view --resident supports flappy, pendulum, point_mass, mountain_car \
                     (its continuous default), and acrobot, cart_pole and mountain_car with \
                     --option action=discrete"
                )));
            }
        };
        Ok(env)
    }

    fn reset(&mut self) -> CliResult<()> {
        match self {
            Self::Acrobot(env) => env.try_reset_device()?,
            Self::CartPole(env) => env.try_reset_device()?,
            Self::Flappy(env) => env.try_reset_device()?,
            Self::Pendulum(env) => env.try_reset_device()?,
            Self::MountainCar(env) => env.try_reset_device()?,
            Self::MountainCarContinuous(env) => env.try_reset_device()?,
            Self::PointMass(env) => env.try_reset_device()?,
        }
        Ok(())
    }

    fn lanes(&self) -> usize {
        match self {
            Self::Acrobot(env) => ResidentDiscreteEnv::<R>::num_envs(env.as_ref()),
            Self::CartPole(env) => ResidentPixelEnv::<R>::num_envs(env.as_ref()),
            Self::Flappy(env) => ResidentPixelEnv::<R>::num_envs(env.as_ref()),
            Self::Pendulum(env) => ResidentContinuousEnv::<R>::num_envs(env.as_ref()),
            Self::MountainCar(env) => ResidentDiscreteEnv::<R>::num_envs(env.as_ref()),
            Self::MountainCarContinuous(env) => ResidentContinuousEnv::<R>::num_envs(env.as_ref()),
            Self::PointMass(env) => ResidentContinuousEnv::<R>::num_envs(env.as_ref()),
        }
    }

    /// One view per lane: a raster for the pixel row, a scene for the rest,
    /// scenes for every row under `--render scene`, or rasterized scenes for
    /// the state-space rows under `--render rgb`.
    ///
    /// Unset, Flappy is shown as its rendered frame because that is the
    /// observation a policy trains on and the reason the pixel tier exists; the
    /// state-space rows are shown as scenes because a scene stays legible at any
    /// tile size.
    ///
    /// Each lane's view is a [`TileVisual`], owned by the app because a tile borrows it.
    fn lane_views(&self, render: Option<ViewRender>) -> CliResult<Vec<TileVisual>> {
        let scenes = match self {
            Self::Acrobot(env) => env.lane_scenes()?,
            Self::Flappy(env) if render == Some(ViewRender::Scene) => env.lane_scenes()?,
            Self::Flappy(env) => {
                return Ok(env
                    .render_frames()?
                    .into_iter()
                    .map(|frame| TileVisual::Frame(Box::new(frame)))
                    .collect());
            }
            Self::CartPole(env) => env.lane_scenes()?,
            Self::Pendulum(env) => env.lane_scenes()?,
            Self::MountainCar(env) => env.lane_scenes()?,
            Self::MountainCarContinuous(env) => env.lane_scenes()?,
            Self::PointMass(env) => env.lane_scenes()?,
        };
        if render == Some(ViewRender::Rgb) {
            return scenes
                .iter()
                .map(|scene| {
                    Ok(TileVisual::Frame(Box::new(picture::rasterize_scene(
                        scene,
                    )?)))
                })
                .collect();
        }
        Ok(scenes.into_iter().map(TileVisual::Scene).collect())
    }

    /// One step with a fresh random action per lane, drawn from the lane's own stream.
    fn step_random(&mut self, rngs: &mut [StdRng]) -> CliResult<()> {
        match self {
            Self::Acrobot(env) => {
                let actions = discrete_actions(rngs, 3);
                env.step_host_actions(&actions)?;
            }
            Self::CartPole(env) => {
                let actions = discrete_actions(rngs, 2);
                env.step_host_actions(&actions)?;
            }
            Self::Flappy(env) => {
                let actions = discrete_actions(rngs, 2);
                env.step_host_actions(&actions)?;
            }
            Self::Pendulum(env) => {
                let actions = continuous_actions::<ResidentPendulum<R>, R>(rngs);
                env.step_host_actions(&actions)?;
            }
            Self::MountainCar(env) => {
                let actions = discrete_actions(rngs, 3);
                env.step_host_actions(&actions)?;
            }
            Self::MountainCarContinuous(env) => {
                let actions = continuous_actions::<ResidentMountainCarContinuous<R>, R>(rngs);
                env.step_host_actions(&actions)?;
            }
            Self::PointMass(env) => {
                let actions = continuous_actions::<ResidentPointMass<R>, R>(rngs);
                env.step_host_actions(&actions)?;
            }
        }
        Ok(())
    }
}

fn discrete_actions(rngs: &mut [StdRng], n_actions: u32) -> Vec<u32> {
    use rand::RngExt;

    rngs.iter_mut()
        .map(|rng| rng.random_range(0..n_actions))
        .collect()
}

fn continuous_actions<E: ResidentContinuousEnv<R>, R: CubeClBackend>(
    rngs: &mut [StdRng],
) -> Vec<f32> {
    use rand::RngExt;

    let mut actions = Vec::with_capacity(rngs.len() * E::ACT_DIM);
    for rng in rngs {
        for (&low, &high) in E::ACTION_LOW_PER_DIM.iter().zip(E::ACTION_HIGH_PER_DIM) {
            actions.push(rng.random_range(low..=high));
        }
    }
    actions
}

/// The live resident view: a fixed-width grid over one device-resident environment.
pub(super) struct ResidentLiveApp<R: CubeClBackend> {
    env: ResidentEnv<R>,
    titles: Vec<String>,
    rngs: Vec<StdRng>,
    views: Vec<TileVisual>,
    step_interval: Duration,
    pixels: gymnasium_tui::PixelMode,
    color: gymnasium_tui::ColorMode,
    render: Option<ViewRender>,
}

impl<R: CubeClBackend> ResidentLiveApp<R> {
    pub(super) fn try_new(
        env_id: &str,
        env_options: &std::collections::BTreeMap<String, String>,
        lanes: usize,
        base_seed: u64,
        fallback_fps: NonZeroU32,
        options: ViewOptions,
    ) -> CliResult<Self> {
        use rand::SeedableRng;

        if lanes == 0 {
            return Err(CliError::unsupported(
                "resident view requires at least one lane",
            ));
        }
        let mut env = ResidentEnv::try_new(env_id, env_options, lanes, base_seed)?;
        env.reset()?;
        let rngs = (0..lanes)
            .map(|index| support::tile_seed(base_seed, index).map(StdRng::seed_from_u64))
            .collect::<CliResult<Vec<_>>>()?;
        let views = env.lane_views(options.render)?;
        Ok(Self {
            titles: (0..lanes)
                .map(|index| {
                    support::tile_title(
                        &gymnasium::EnvIdentity::new(env_id, env_options.clone()),
                        index,
                    )
                })
                .collect(),
            env,
            rngs,
            views,
            step_interval: support::render_interval(RESIDENT_FALLBACK_FPS, fallback_fps),
            pixels: picture::pixel_mode(options.pixels),
            color: picture::color_mode(options.color, true),
            render: options.render,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        self.env.step_random(&mut self.rngs)?;
        self.views = self.env.lane_views(self.render)?;
        Ok(())
    }

    fn tiles(&self) -> Vec<EnvTile<'_>> {
        self.titles
            .iter()
            .zip(&self.views)
            .map(|(title, view)| EnvTile::new(title, view.content()))
            .collect()
    }

    fn fixed_width_error(&self) -> CliError {
        CliError::unsupported(format!(
            "resident lane count fixed at {}; restart with --count to change it",
            self.env.lanes()
        ))
    }
}

impl<R: CubeClBackend> TerminalApp for ResidentLiveApp<R> {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        self.titles.len()
    }

    fn step_interval(&self) -> Duration {
        self.step_interval
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        let tiles = self.tiles();
        let grid = EnvGrid::new(&tiles)
            .focused_index(Some(state.focus()))
            .zoom_to_focused(state.is_zoomed())
            .pixel_mode(self.pixels)
            .color_mode(self.color);
        grid.render(area, buffer);
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        self.tick()
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        Err(self.fixed_width_error())
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Err(self.fixed_width_error())
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        // A resident environment owns device buffers and releases them on drop; there is no
        // separate close door to call, and inventing one here would be a second lifecycle.
        Ok(())
    }
}

/// Render one deterministic headless grid of resident lanes.
pub(super) fn render_headless_resident_view<R: CubeClBackend>(
    identity: &gymnasium::EnvIdentity,
    lanes: usize,
    focus: usize,
    seed: u64,
    width: u16,
    height: u16,
    options: ViewOptions,
) -> CliResult<String> {
    let mut env = ResidentEnv::<R>::try_new(identity.id(), identity.options(), lanes, seed)?;
    env.reset()?;
    let views = env.lane_views(options.render)?;
    let titles = (0..lanes)
        .map(|index| support::tile_title(identity, index))
        .collect::<Vec<_>>();
    let tiles = titles
        .iter()
        .zip(&views)
        .map(|(title, view)| EnvTile::new(title, view.content()))
        .collect::<Vec<_>>();
    let grid = EnvGrid::new(&tiles)
        .focused_index(Some(focus))
        .pixel_mode(picture::pixel_mode(options.pixels))
        .color_mode(picture::color_mode(options.color, false));
    Ok(gymnasium_tui::headless::render_env_grid(
        &grid, width, height,
    ))
}
