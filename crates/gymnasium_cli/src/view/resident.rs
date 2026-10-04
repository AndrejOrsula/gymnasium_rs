//! Private resident live-view owner of the view command (features `cubecl-wgpu`
//! plus `ratatui`): the device-resident counterpart of the `scalar` and
//! `vector` live models.
//!
//! A resident environment keeps its whole state on the GPU, so this owner never
//! holds an observation. It holds the environment, and each redraw asks the
//! environment for one view per lane: a [`Scene`](gymnasium::Scene) for the
//! state-space rows and an RGB [`RenderFrame`](gymnasium::RenderFrame) for the
//! pixel row, displayed by the portable frame widget. This app does not opt
//! into terminal graphics protocols. Actions come from one seeded host RNG per
//! lane, uploaded through the environment's own checked host-action door, so
//! the viewer needs no device vocabulary of its own.

use std::{num::NonZeroU32, time::Duration};

use gymnasium::envs::classic_control::{
    ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, ResidentSceneEnv,
};
use gymnasium::envs::{
    WgpuResidentAcrobot, WgpuResidentCartPole, WgpuResidentFlappy, WgpuResidentMountainCar,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};
use gymnasium_tui::{
    EnvGrid, EnvTile, TileVisual,
    rendering::{Buffer, Rect, Widget},
    runner::{RunnerMode, RunnerState, TerminalApp},
};
use rand::{RngExt, SeedableRng, rngs::StdRng};

use crate::{CliError, CliResult, formatting::escape_terminal_text};

use super::support::{render_interval, tile_seed};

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
enum ResidentEnv {
    Acrobot(Box<WgpuResidentAcrobot>),
    CartPole(Box<WgpuResidentCartPole>),
    Flappy(Box<WgpuResidentFlappy>),
    Pendulum(Box<WgpuResidentPendulum>),
    MountainCar(Box<WgpuResidentMountainCar>),
    MountainCarContinuous(Box<WgpuResidentMountainCarContinuous>),
    PointMass(Box<WgpuResidentPointMass>),
}

impl ResidentEnv {
    /// Construct the resident environment a catalog ID names.
    ///
    /// The ID vocabulary is the catalog's, including its aliases, so
    /// `view --resident` and every other command name the same environments.
    fn try_new(env_id: &str, lanes: usize, seed: u64) -> CliResult<Self> {
        let env = match env_id {
            "rs/classic_control/acrobot" => {
                Self::Acrobot(Box::new(WgpuResidentAcrobot::try_new(lanes, seed)?))
            }
            "rs/classic_control/cart_pole" => {
                Self::CartPole(Box::new(WgpuResidentCartPole::try_new(lanes, seed)?))
            }
            "rs/classic_control/flappy" => {
                Self::Flappy(Box::new(WgpuResidentFlappy::try_new(lanes, seed)?))
            }
            "rs/classic_control/pendulum" => {
                Self::Pendulum(Box::new(WgpuResidentPendulum::try_new(lanes, seed)?))
            }
            "rs/classic_control/mountain_car" => {
                Self::MountainCar(Box::new(WgpuResidentMountainCar::try_new(lanes, seed)?))
            }
            "rs/classic_control/mountain_car_continuous" => Self::MountainCarContinuous(Box::new(
                WgpuResidentMountainCarContinuous::try_new(lanes, seed)?,
            )),
            "rs/classic_control/point_mass" => {
                Self::PointMass(Box::new(WgpuResidentPointMass::try_new(lanes, seed)?))
            }
            other => {
                return Err(CliError::unsupported(format!(
                    "environment '{other}' ships no device-resident implementation; \
                     view --resident supports acrobot, cart_pole, flappy, mountain_car, \
                     mountain_car_continuous, pendulum, and point_mass"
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
            Self::Acrobot(env) => ResidentDiscreteEnv::num_envs(env.as_ref()),
            Self::CartPole(env) => ResidentPixelEnv::num_envs(env.as_ref()),
            Self::Flappy(env) => ResidentPixelEnv::num_envs(env.as_ref()),
            Self::Pendulum(env) => ResidentContinuousEnv::num_envs(env.as_ref()),
            Self::MountainCar(env) => ResidentDiscreteEnv::num_envs(env.as_ref()),
            Self::MountainCarContinuous(env) => ResidentContinuousEnv::num_envs(env.as_ref()),
            Self::PointMass(env) => ResidentContinuousEnv::num_envs(env.as_ref()),
        }
    }

    /// One view per lane: a raster for the pixel row, a scene for the rest.
    ///
    /// Flappy is shown as its rendered frame because that is the observation a
    /// policy trains on and the reason the pixel tier exists; the state-space
    /// rows are shown as scenes because a scene stays legible at any tile size.
    ///
    /// Each lane's view is a [`TileVisual`], owned by the app because a tile borrows it.
    fn lane_views(&self) -> CliResult<Vec<TileVisual>> {
        let views = match self {
            Self::Acrobot(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
            Self::Flappy(env) => env
                .render_frames()?
                .into_iter()
                .map(|frame| TileVisual::Frame(Box::new(frame)))
                .collect(),
            Self::CartPole(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
            Self::Pendulum(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
            Self::MountainCar(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
            Self::MountainCarContinuous(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
            Self::PointMass(env) => env
                .lane_scenes()?
                .into_iter()
                .map(TileVisual::Scene)
                .collect(),
        };
        Ok(views)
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
                let actions = continuous_actions::<WgpuResidentPendulum>(rngs);
                env.step_host_actions(&actions)?;
            }
            Self::MountainCar(env) => {
                let actions = discrete_actions(rngs, 3);
                env.step_host_actions(&actions)?;
            }
            Self::MountainCarContinuous(env) => {
                let actions = continuous_actions::<WgpuResidentMountainCarContinuous>(rngs);
                env.step_host_actions(&actions)?;
            }
            Self::PointMass(env) => {
                let actions = continuous_actions::<WgpuResidentPointMass>(rngs);
                env.step_host_actions(&actions)?;
            }
        }
        Ok(())
    }
}

fn discrete_actions(rngs: &mut [StdRng], n_actions: u32) -> Vec<u32> {
    rngs.iter_mut()
        .map(|rng| rng.random_range(0..n_actions))
        .collect()
}

fn continuous_actions<E: ResidentContinuousEnv>(rngs: &mut [StdRng]) -> Vec<f32> {
    let mut actions = Vec::with_capacity(rngs.len() * E::ACT_DIM);
    for rng in rngs.iter_mut() {
        for dim in 0..E::ACT_DIM {
            let low = E::ACTION_LOW_PER_DIM[dim];
            let high = E::ACTION_HIGH_PER_DIM[dim];
            actions.push(rng.random_range(low..=high));
        }
    }
    actions
}

/// The live resident view: a fixed-width grid over one device-resident environment.
pub(super) struct ResidentLiveApp {
    env: ResidentEnv,
    titles: Vec<String>,
    rngs: Vec<StdRng>,
    views: Vec<TileVisual>,
    step_interval: Duration,
}

impl ResidentLiveApp {
    pub(super) fn new(
        env_id: &str,
        lanes: usize,
        base_seed: u64,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        if lanes == 0 {
            return Err(CliError::unsupported(
                "resident view requires at least one lane",
            ));
        }
        let mut env = ResidentEnv::try_new(env_id, lanes, base_seed)?;
        env.reset()?;
        let rngs = (0..lanes)
            .map(|index| tile_seed(base_seed, index).map(StdRng::seed_from_u64))
            .collect::<CliResult<Vec<_>>>()?;
        let views = env.lane_views()?;
        Ok(Self {
            titles: (0..lanes)
                .map(|index| escape_terminal_text(&format!("{env_id} #{index}")))
                .collect(),
            env,
            rngs,
            views,
            step_interval: render_interval(RESIDENT_FALLBACK_FPS, fallback_fps),
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        self.env.step_random(&mut self.rngs)?;
        self.views = self.env.lane_views()?;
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

impl TerminalApp for ResidentLiveApp {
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
            .zoom_to_focused(state.is_zoomed());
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
pub(super) fn render_headless_resident_view(
    env_id: &str,
    lanes: usize,
    focus: usize,
    seed: u64,
    width: u16,
    height: u16,
) -> CliResult<String> {
    let mut env = ResidentEnv::try_new(env_id, lanes, seed)?;
    env.reset()?;
    let views = env.lane_views()?;
    let titles = (0..lanes)
        .map(|index| escape_terminal_text(&format!("{env_id} #{index}")))
        .collect::<Vec<_>>();
    let tiles = titles
        .iter()
        .zip(&views)
        .map(|(title, view)| EnvTile::new(title, view.content()))
        .collect::<Vec<_>>();
    let grid = EnvGrid::new(&tiles).focused_index(Some(focus));
    Ok(gymnasium_tui::headless::render_env_grid(
        &grid, width, height,
    ))
}
