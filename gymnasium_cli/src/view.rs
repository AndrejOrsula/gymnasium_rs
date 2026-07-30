use std::{fmt::Display, num::NonZeroU32, time::Duration};

use gymnasium::{
    batch_tensors, space::SpaceSampleUniform, split_batched_tensor, Env, RenderMode, Scene,
    TensorLike, VectorAutoResetMode, VectorEnv, VectorResetOptions, VectorWorkerStep,
    VectorWorkerStepKind,
};
use gymnasium_tui::{
    render_text_grid,
    rendering::{Buffer, Rect, Widget},
    runner::{
        run_stdout, validate_stdout_terminal, RunnerConfig, RunnerMode, RunnerState, TerminalApp,
    },
    EnvGrid, EnvTile, HeadlessTextTile, TileContent, TileStatus,
};
use rand::{rngs::StdRng, SeedableRng};

use crate::{native_env, CliError, CliResult};

#[cfg(test)]
const DEFAULT_FALLBACK_FPS: NonZeroU32 = NonZeroU32::new(20).unwrap();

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

struct ScalarTile {
    index: usize,
    env_id: String,
    title: String,
    env: gymnasium::envs::AnyNativeEnv,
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
    ) -> CliResult<Self> {
        let seed = tile_seed(base_seed, index)?;
        let mut env = catalog.make(
            gymnasium::envs::NativeEnvConfig::new(env_id)
                .with_seed(seed)
                .with_render_mode(RenderMode::Text),
        )?;
        let observation = match env.reset() {
            Ok(reset) => reset.observation,
            Err(error) => {
                return Err(close_after_initialization_error(env, error.into(), index));
            }
        };
        let (scene, text) = match visual_for(&mut env, env_id, &observation) {
            Ok(visual) => visual,
            Err(error) => {
                return Err(close_after_initialization_error(env, error, index));
            }
        };

        Ok(Self {
            index,
            env_id: env_id.to_string(),
            title: format!("{env_id} #{index}"),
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

        let action = self.env.action_space().sample(&mut self.rng)?;
        let transition = self.env.step(action)?;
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
        let (scene, text) = visual_for(&mut self.env, &self.env_id, &self.observation)?;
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
        self.env.close()?;
        self.closed = true;
        Ok(())
    }
}

impl Drop for ScalarTile {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

struct ScalarLiveApp {
    catalog: gymnasium::envs::NativeEnvCatalog,
    env_id: String,
    base_seed: u64,
    tiles: Vec<ScalarTile>,
    step_interval: Duration,
}

impl ScalarLiveApp {
    fn new(
        catalog: gymnasium::envs::NativeEnvCatalog,
        env_id: impl Into<String>,
        count: usize,
        base_seed: u64,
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
            match ScalarTile::new(&catalog, &env_id, index, base_seed) {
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
        let tile = ScalarTile::new(&self.catalog, &self.env_id, index, self.base_seed)?;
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

    fn close_all(&mut self) -> CliResult<()> {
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

struct VectorWorker {
    index: usize,
    title: String,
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
}

impl VectorWorker {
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

    fn replace_observation(
        &mut self,
        observation: gymnasium::envs::Observation,
        visual: (Option<Scene>, String),
    ) {
        self.observation = observation;
        self.scene = visual.0;
        self.text = visual.1;
    }
}

struct VectorLiveApp {
    env_id: String,
    env: gymnasium::envs::AnyNativeVectorEnv,
    single_observation_shape: Vec<usize>,
    workers: Vec<VectorWorker>,
    step_interval: Duration,
    closed: bool,
}

impl VectorLiveApp {
    fn new(
        catalog: &gymnasium::envs::NativeEnvCatalog,
        env_id: impl Into<String>,
        count: usize,
        base_seed: u64,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        if count == 0 {
            return Err(CliError::unsupported(
                "vector live view requires at least one worker",
            ));
        }
        let env_id = env_id.into();
        let seeds = (0..count)
            .map(|index| tile_seed(base_seed, index))
            .collect::<CliResult<Vec<_>>>()?;
        let mut env = catalog.make_vector(
            gymnasium::envs::NativeVectorEnvConfig::new(&env_id, count)
                .with_seed(base_seed)
                .with_render_mode(RenderMode::Text)
                .with_auto_reset_mode(VectorAutoResetMode::NextStep),
        )?;
        let single_observation_shape = env.observation_space().shape().to_vec();
        let reset = match env.reset(VectorResetOptions::default()) {
            Ok(reset) => reset,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error.into()));
            }
        };
        if reset.reset_mask.len() != count || reset.reset_mask.iter().any(|reset| !reset) {
            let error = CliError::unsupported(format!(
                "initial vector reset mask must contain {count} true entries, got {:?}",
                reset.reset_mask
            ));
            return Err(close_after_vector_initialization_error(env, error));
        }
        let observations = match split_batched_tensor::<f32, gymnasium::envs::Observation>(
            &reset.observations,
            count,
            &single_observation_shape,
        ) {
            Ok(observations) => observations,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error.into()));
            }
        };
        let visuals = match vector_visuals(&mut env, &env_id, &observations) {
            Ok(visuals) => visuals,
            Err(error) => {
                return Err(close_after_vector_initialization_error(env, error));
            }
        };
        let workers = observations
            .into_iter()
            .zip(visuals)
            .zip(seeds)
            .enumerate()
            .map(
                |(index, ((observation, (scene, text)), seed))| VectorWorker {
                    index,
                    title: format!("{env_id} #{index}"),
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
                },
            )
            .collect();

        let step_interval = render_interval(env.render_fps(), fallback_fps);
        Ok(Self {
            env_id,
            env,
            single_observation_shape,
            workers,
            step_interval,
            closed: false,
        })
    }

    fn tick(&mut self) -> CliResult<()> {
        let actions = {
            let action_space = self.env.action_space();
            self.workers
                .iter_mut()
                .map(|worker| action_space.sample(&mut worker.rng))
                .collect::<gymnasium::GymnasiumResult<Vec<_>>>()?
        };
        let actions = batch_tensors::<usize, gymnasium::envs::DiscreteAction>(actions.iter())?;
        let step = self.env.step(actions)?;
        let count = self.workers.len();
        step.validate_worker_lengths(count)?;
        let observations = split_batched_tensor::<f32, gymnasium::envs::Observation>(
            &step.observations,
            count,
            &self.single_observation_shape,
        )?;
        let semantics = (0..count)
            .map(|index| step.worker_step(index))
            .collect::<gymnasium::GymnasiumResult<Vec<_>>>()?;
        let visuals = vector_visuals(&mut self.env, &self.env_id, &observations)?;

        for ((((worker, observation), visual), semantic), reward) in self
            .workers
            .iter_mut()
            .zip(observations)
            .zip(visuals)
            .zip(semantics)
            .zip(step.rewards)
        {
            apply_vector_worker_update(worker, observation, visual, semantic, f64::from(reward))?;
        }
        Ok(())
    }

    fn close_vector(&mut self) -> CliResult<()> {
        close_retryable(&mut self.closed, || self.env.close().map_err(Into::into))
    }

    fn fixed_width_error(&self) -> CliError {
        CliError::unsupported(format!(
            "vector width fixed at {}; restart with --count to change it",
            self.workers.len()
        ))
    }
}

impl Drop for VectorLiveApp {
    fn drop(&mut self) {
        let _ = self.close_vector();
    }
}

impl TerminalApp for VectorLiveApp {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        self.workers.len()
    }

    fn step_interval(&self) -> Duration {
        self.step_interval
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        let tiles = self
            .workers
            .iter()
            .map(|worker| EnvTile::new(&worker.title, worker.content()).status(worker.status()))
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
        Err(self.fixed_width_error())
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Err(self.fixed_width_error())
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        self.close_vector()
    }
}

fn apply_vector_worker_update(
    worker: &mut VectorWorker,
    observation: gymnasium::envs::Observation,
    visual: (Option<Scene>, String),
    semantic: VectorWorkerStep,
    reward: f64,
) -> CliResult<()> {
    match semantic.kind() {
        VectorWorkerStepKind::Transition => {
            if worker.pending_reset {
                return Err(CliError::unsupported(format!(
                    "vector worker {} expected a next-step reset entry",
                    worker.index
                )));
            }
            worker.replace_observation(observation, visual);
            worker.reward = reward;
            worker.step = worker.step.saturating_add(1);
            worker.episode_return += reward;
            worker.terminated = semantic.terminated();
            worker.truncated = semantic.truncated();
            worker.pending_reset = semantic.done();
        }
        VectorWorkerStepKind::NextStepAutoReset => {
            if !worker.pending_reset {
                return Err(CliError::unsupported(format!(
                    "vector worker {} reset without a preceding terminal transition",
                    worker.index
                )));
            }
            worker.replace_observation(observation, visual);
            worker.reward = 0.0;
            worker.step = 0;
            worker.episode_return = 0.0;
            worker.terminated = false;
            worker.truncated = false;
            worker.pending_reset = false;
        }
        VectorWorkerStepKind::SameStepAutoReset => {
            return Err(CliError::unsupported(format!(
                "vector worker {} returned same-step autoreset while NextStep was configured",
                worker.index
            )));
        }
    }
    Ok(())
}

fn tile_seed(base_seed: u64, index: usize) -> CliResult<u64> {
    let index = u64::try_from(index)
        .map_err(|_| CliError::unsupported(format!("tile index {index} does not fit in u64")))?;
    base_seed.checked_add(index).ok_or_else(|| {
        CliError::unsupported(format!(
            "view seed {base_seed} overflows u64 at tile {index}"
        ))
    })
}

fn visual_for(
    env: &mut gymnasium::envs::AnyNativeEnv,
    env_id: &str,
    observation: &gymnasium::envs::Observation,
) -> CliResult<(Option<Scene>, String)> {
    let values = observation.to_vec()?;
    let scene = gymnasium::envs::scene_from_obs(env_id, &values);
    let text = if scene.is_some() {
        String::new()
    } else {
        env.render_text()?
    };
    Ok((scene, text))
}

fn vector_visuals(
    env: &mut gymnasium::envs::AnyNativeVectorEnv,
    env_id: &str,
    observations: &[gymnasium::envs::Observation],
) -> CliResult<Vec<(Option<Scene>, String)>> {
    let scenes = observations
        .iter()
        .map(|observation| {
            observation
                .to_vec()
                .map(|values| gymnasium::envs::scene_from_obs(env_id, &values))
        })
        .collect::<gymnasium::GymnasiumResult<Vec<_>>>()?;
    if scenes.iter().all(Option::is_some) {
        return Ok(scenes
            .into_iter()
            .map(|scene| (scene, String::new()))
            .collect());
    }

    let texts = env.render_texts()?;
    if texts.len() != observations.len() {
        return Err(CliError::unsupported(format!(
            "vector render returned {} text frames for {} workers",
            texts.len(),
            observations.len()
        )));
    }
    Ok(scenes
        .into_iter()
        .zip(texts)
        .map(|(scene, text)| {
            if scene.is_some() {
                (scene, String::new())
            } else {
                (None, text)
            }
        })
        .collect())
}

fn close_after_initialization_error(
    mut env: gymnasium::envs::AnyNativeEnv,
    primary: CliError,
    index: usize,
) -> CliError {
    close_resource_after_error(
        &mut env,
        primary,
        &format!("tile {index} initialization close"),
        Env::close,
    )
}

fn close_after_vector_initialization_error(
    mut env: gymnasium::envs::AnyNativeVectorEnv,
    primary: CliError,
) -> CliError {
    close_resource_after_error(
        &mut env,
        primary,
        "vector initialization close",
        VectorEnv::close,
    )
}

fn close_resource_after_error<T, E>(
    resource: &mut T,
    primary: CliError,
    context: &str,
    close: impl FnOnce(&mut T) -> Result<(), E>,
) -> CliError
where
    E: Display,
{
    match close(resource) {
        Ok(()) => primary,
        Err(cleanup) => with_cleanup(primary, vec![format!("{context}: {cleanup}")]),
    }
}

fn close_retryable<E>(closed: &mut bool, close: impl FnOnce() -> Result<(), E>) -> Result<(), E> {
    if *closed {
        return Ok(());
    }
    close()?;
    *closed = true;
    Ok(())
}

fn close_scalar_tiles(tiles: &mut [ScalarTile]) -> Vec<String> {
    attempt_all(tiles, ScalarTile::close)
        .into_iter()
        .map(|(index, error)| format!("tile {index}: {error}"))
        .collect()
}

fn attempt_all<T, E>(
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

fn with_cleanup(primary: CliError, cleanup: Vec<String>) -> CliError {
    if cleanup.is_empty() {
        primary
    } else {
        CliError::unsupported(format!(
            "{primary}; cleanup errors: {}",
            cleanup.join(" | ")
        ))
    }
}

fn render_interval(fps: Option<u32>, fallback_fps: NonZeroU32) -> Duration {
    let fps = fps.filter(|fps| *fps > 0).unwrap_or(fallback_fps.get());
    Duration::from_nanos((1_000_000_000_u64 / u64::from(fps)).max(1))
}

enum LiveViewApp {
    Scalar(ScalarLiveApp),
    Vector(Box<VectorLiveApp>),
}

impl LiveViewApp {
    fn new(
        catalog: &gymnasium::envs::NativeEnvCatalog,
        state: &ViewState,
        vector: bool,
        fallback_fps: NonZeroU32,
    ) -> CliResult<Self> {
        if vector {
            VectorLiveApp::new(
                catalog,
                state.env_id.clone(),
                state.count,
                state.seed,
                fallback_fps,
            )
            .map(Box::new)
            .map(Self::Vector)
        } else {
            ScalarLiveApp::new(
                catalog.clone(),
                state.env_id.clone(),
                state.count,
                state.seed,
                fallback_fps,
            )
            .map(Self::Scalar)
        }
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

fn render_headless_view(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    state: &ViewState,
    width: u16,
    height: u16,
) -> CliResult<String> {
    let preview = gymnasium::envs::NativeTextPreview::render(catalog, state.preview_config())?;
    let tiles = preview
        .frames()
        .iter()
        .map(|frame| HeadlessTextTile::new(frame.title(), frame.text()).focused(frame.focused()))
        .collect::<Vec<_>>();
    Ok(render_text_grid(&tiles, width, height))
}

fn run_interactive_view(
    catalog: &gymnasium::envs::NativeEnvCatalog,
    state: &ViewState,
    vector: bool,
    fallback_fps: NonZeroU32,
) -> CliResult<()> {
    validate_stdout_terminal().map_err(|error| CliError::unsupported(error.to_string()))?;
    let mut app = LiveViewApp::new(catalog, state, vector, fallback_fps)?;
    run_stdout(
        &mut app,
        RunnerConfig {
            focus: state.focus,
            ..RunnerConfig::default()
        },
    )
    .map_err(|error| CliError::unsupported(error.to_string()))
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

    #[test]
    fn scalar_live_catalog_tiles_start_from_deterministic_visible_resets() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let env_ids = catalog
            .ids()
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();

        for env_id in env_ids {
            let mut first =
                ScalarLiveApp::new(catalog.clone(), &env_id, 2, 11, DEFAULT_FALLBACK_FPS).unwrap();
            let mut second =
                ScalarLiveApp::new(catalog.clone(), &env_id, 2, 11, DEFAULT_FALLBACK_FPS).unwrap();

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
            let mut scalar = ScalarLiveApp::new(catalog.clone(), env_id, 1, 13, fallback).unwrap();
            let mut vector = VectorLiveApp::new(&catalog, env_id, 2, 13, fallback).unwrap();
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
    fn scalar_live_terminal_frame_survives_until_reset_only_tick() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            29,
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
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let mut reference = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/mountain_car",
            2,
            41,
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
    fn scalar_live_prefers_scene_and_falls_back_to_text() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = ScalarLiveApp::new(
            catalog,
            "rs/classic_control/cart_pole",
            1,
            7,
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let observation = app.tiles[0].observation.clone();

        let (scene, text) = visual_for(
            &mut app.tiles[0].env,
            "rs/classic_control/cart_pole",
            &observation,
        )
        .unwrap();
        assert!(scene.is_some());
        assert!(text.is_empty());

        let (scene, text) =
            visual_for(&mut app.tiles[0].env, "unknown-environment", &observation).unwrap();
        assert!(scene.is_none());
        assert!(!text.is_empty());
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
            DEFAULT_FALLBACK_FPS,
        )
        .err()
        .expect("second tile seed must overflow");

        assert!(error.to_string().contains("overflows u64 at tile 1"));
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
    fn vector_live_view_retryable_close_marks_closed_only_after_success() {
        let mut closed = false;
        let mut attempts = 0;

        let first = close_retryable(&mut closed, || {
            attempts += 1;
            Err("injected close failure")
        });
        assert_eq!(first, Err("injected close failure"));
        assert!(!closed);

        close_retryable(&mut closed, || {
            attempts += 1;
            Ok::<(), &str>(())
        })
        .unwrap();
        assert!(closed);

        close_retryable(&mut closed, || {
            attempts += 1;
            Ok::<(), &str>(())
        })
        .unwrap();
        assert_eq!(attempts, 2);
    }

    #[test]
    fn vector_live_catalog_is_seeded_next_step_and_deterministic() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let env_ids = catalog
            .ids()
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();

        for env_id in env_ids {
            let mut first =
                VectorLiveApp::new(&catalog, &env_id, 3, 17, DEFAULT_FALLBACK_FPS).unwrap();
            let mut second =
                VectorLiveApp::new(&catalog, &env_id, 3, 17, DEFAULT_FALLBACK_FPS).unwrap();

            assert_eq!(first.mode(), RunnerMode::Vector);
            assert_eq!(first.env.num_envs(), 3);
            assert_eq!(first.env.auto_reset_mode(), VectorAutoResetMode::NextStep);
            assert_eq!(
                first.single_observation_shape,
                second.single_observation_shape
            );
            for (index, (first_worker, second_worker)) in
                first.workers.iter().zip(&second.workers).enumerate()
            {
                assert_eq!(first_worker.index, index);
                assert_eq!(first_worker.status(), TileStatus::default());
                assert!(first_worker.scene.is_some());
                assert!(first_worker.text.is_empty());
                assert_eq!(
                    first_worker.observation.to_vec().unwrap(),
                    second_worker.observation.to_vec().unwrap()
                );
            }

            first.tick().unwrap();
            second.tick().unwrap();
            for (first_worker, second_worker) in first.workers.iter().zip(&second.workers) {
                assert_eq!(first_worker.status(), second_worker.status());
                assert_eq!(
                    first_worker.observation.to_vec().unwrap(),
                    second_worker.observation.to_vec().unwrap()
                );
            }

            first.close_vector().unwrap();
            assert!(first.closed);
            first.close_vector().unwrap();
            second.close_vector().unwrap();
        }
    }

    #[test]
    fn vector_live_next_step_reset_is_placeholder_not_transition() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/cart_pole",
            4,
            23,
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();

        let terminal_worker = loop {
            app.tick().unwrap();
            if let Some(index) = app.workers.iter().position(|worker| worker.pending_reset) {
                break index;
            }
            assert!(
                app.workers.iter().all(|worker| worker.step < 1_000),
                "seeded CartPole vector did not terminate or truncate"
            );
        };
        let terminal = app.workers[terminal_worker].status();
        assert!(terminal.terminated || terminal.truncated);
        assert_ne!(terminal.terminated, terminal.truncated);
        assert!(terminal.step > 0);
        assert!(app.workers[terminal_worker].pending_reset);

        app.tick().unwrap();

        let reset = &app.workers[terminal_worker];
        assert_eq!(reset.status(), TileStatus::default());
        assert!(!reset.pending_reset);
        assert!(reset.scene.is_some());
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_live_fixed_width_methods_never_mutate_workers() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/mountain_car",
            3,
            5,
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        let initial_observations = app
            .workers
            .iter()
            .map(|worker| worker.observation.to_vec().unwrap())
            .collect::<Vec<_>>();

        let add_error = TerminalApp::add_tile(&mut app).unwrap_err();
        let remove_error = TerminalApp::remove_tile(&mut app).unwrap_err();

        assert!(add_error.to_string().contains("vector width fixed at 3"));
        assert!(remove_error.to_string().contains("vector width fixed at 3"));
        assert_eq!(app.tile_count(), 3);
        assert_eq!(
            app.workers
                .iter()
                .map(|worker| worker.observation.to_vec().unwrap())
                .collect::<Vec<_>>(),
            initial_observations
        );
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_live_renders_worker_status_grid() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let mut app = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/acrobot",
            2,
            31,
            DEFAULT_FALLBACK_FPS,
        )
        .unwrap();
        app.tick().unwrap();
        let state = RunnerState::new(2, 0);
        let area = Rect::new(0, 0, 140, 16);
        let mut buffer = Buffer::empty(area);

        TerminalApp::render(&app, &state, area, &mut buffer);
        let output = gymnasium_tui::buffer_to_string(&buffer);

        assert!(output.contains("rs/classic_control/acrobot #0"));
        assert!(output.contains("rs/classic_control/acrobot #1"));
        assert!(output.contains("step=1"));
        assert!(output.contains("term=false trunc=false"));
        app.close_vector().unwrap();
    }

    #[test]
    fn vector_tensor_split_and_batch_errors_propagate() {
        let batched = <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(
            &[2, 2],
            vec![0.0, 1.0, 2.0, 3.0],
        )
        .unwrap();
        let split_error =
            split_batched_tensor::<f32, gymnasium::envs::Observation>(&batched, 3, &[2])
                .unwrap_err();
        assert!(split_error.to_string().contains("wrong shape"));

        let actions = Vec::<gymnasium::envs::DiscreteAction>::new();
        let batch_error =
            batch_tensors::<usize, gymnasium::envs::DiscreteAction>(actions.iter()).unwrap_err();
        assert!(batch_error.to_string().contains("empty tensor collection"));
    }

    #[test]
    fn vector_same_step_semantics_are_rejected_without_state_mutation() {
        let observation =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![0.0])
                .unwrap();
        let semantic = vector_worker_step(&observation, true, false, true, true);
        let mut worker = VectorWorker {
            index: 2,
            title: "worker".to_string(),
            observation: observation.clone(),
            rng: StdRng::seed_from_u64(0),
            reward: 4.0,
            step: 7,
            episode_return: 9.0,
            terminated: true,
            truncated: false,
            pending_reset: true,
            text: "terminal".to_string(),
            scene: None,
        };
        let before = worker.status();

        let error = apply_vector_worker_update(
            &mut worker,
            observation,
            (None, "reset".to_string()),
            semantic,
            0.0,
        )
        .unwrap_err();

        assert!(error.to_string().contains("same-step autoreset"));
        assert_eq!(worker.status(), before);
        assert!(worker.pending_reset);
        assert_eq!(worker.text, "terminal");
    }

    #[test]
    fn vector_transition_preserves_terminated_and_truncated_independently() {
        let initial =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![0.0])
                .unwrap();
        let transition =
            <gymnasium::envs::Observation as TensorLike<f32>>::from_shape_vec(&[1], vec![1.0])
                .unwrap();
        let semantic = vector_worker_step(&transition, false, true, false, true);
        let mut worker = VectorWorker {
            index: 0,
            title: "worker".to_string(),
            observation: initial,
            rng: StdRng::seed_from_u64(0),
            reward: 0.0,
            step: 0,
            episode_return: 0.0,
            terminated: false,
            truncated: false,
            pending_reset: false,
            text: String::new(),
            scene: None,
        };

        apply_vector_worker_update(
            &mut worker,
            transition,
            (None, "truncated".to_string()),
            semantic,
            1.5,
        )
        .unwrap();

        assert_eq!(worker.status(), TileStatus::new(1.5, 1, 1.5, false, true));
        assert!(worker.pending_reset);
    }

    fn vector_worker_step(
        observation: &gymnasium::envs::Observation,
        terminated: bool,
        truncated: bool,
        auto_reset: bool,
        has_final_observation: bool,
    ) -> VectorWorkerStep {
        gymnasium::VectorStepReturn::<gymnasium::envs::AnyNativeVectorEnv> {
            observations: observation.clone(),
            rewards: vec![0.0],
            terminations: vec![terminated],
            truncations: vec![truncated],
            infos: gymnasium::VectorInfo::new(1),
            auto_reset_mask: vec![auto_reset],
            final_observation_mask: vec![has_final_observation],
            final_observations: has_final_observation.then(|| observation.clone()),
            final_infos: gymnasium::VectorInfo::new(1),
        }
        .worker_step(0)
        .unwrap()
    }

    #[test]
    fn vector_seed_overflow_fails_before_construction() {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().unwrap();
        let error = VectorLiveApp::new(
            &catalog,
            "rs/classic_control/cart_pole",
            2,
            u64::MAX,
            DEFAULT_FALLBACK_FPS,
        )
        .err()
        .expect("second worker seed must overflow");

        assert!(error.to_string().contains("overflows u64 at tile 1"));
    }

    #[test]
    fn vector_constructor_cleanup_is_attempted_exactly_once_and_preserved() {
        let mut resource = ();
        let mut attempts = 0;

        let error = close_resource_after_error(
            &mut resource,
            CliError::unsupported("vector construction failed"),
            "vector initialization close",
            |_| {
                attempts += 1;
                Err("injected close failure")
            },
        );

        assert_eq!(attempts, 1);
        let message = error.to_string();
        assert!(message.contains("vector construction failed"));
        assert!(message.contains("vector initialization close: injected close failure"));
    }
}
