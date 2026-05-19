//! CLI tool for the Rust implementation of Gymnasium.

use std::{fmt::Display, path::PathBuf, process::ExitCode, str::FromStr};

use clap::{Parser, Subcommand};
#[cfg(feature = "envs")]
use gymnasium::{
    space::SpaceSampleUniform, Env, EnvCheckOptions, EnvExt, GymnasiumResult, TensorLike,
};
use gymnasium::{GymnasiumError, RenderMode};
#[cfg(all(feature = "envs", feature = "ratatui"))]
use ratatui::{buffer::Buffer, layout::Rect, widgets::Widget};

fn main() -> ExitCode {
    match run(Args::parse()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

#[derive(Parser, Debug)]
#[command(author, version, about)]
struct Args {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// List registered native environments.
    List {
        /// Include aliases next to canonical environment IDs.
        #[arg(long)]
        aliases: bool,
    },
    /// Run the Gymnasium environment checker for a native environment.
    Check {
        /// Environment ID or alias.
        env_id: String,
        /// Deterministic seed used by the checker and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Exit nonzero if the checker reports any issue.
        #[arg(long)]
        strict: bool,
    },
    /// Run a short random-action rollout for a native environment.
    Rollout {
        /// Environment ID or alias.
        env_id: String,
        /// Maximum number of steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed used by the action sampler and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Render mode to request from the environment.
        #[arg(long, default_value = "none", value_parser = parse_render_mode)]
        render_mode: RenderMode,
        /// Write the rollout as a JSONL trajectory dataset when built with the dataset feature.
        #[arg(long, value_name = "PATH")]
        record: Option<PathBuf>,
        /// Write the rollout as an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
    },
    /// Record a short random-action rollout for a native environment.
    Record {
        /// Environment ID or alias.
        env_id: String,
        /// Dataset output path.
        path: PathBuf,
        /// Maximum number of steps to execute.
        #[arg(long, default_value_t = 5)]
        steps: u64,
        /// Deterministic seed used by the action sampler and environment config.
        #[arg(long, default_value_t = 0)]
        seed: u64,
        /// Render mode to request from the environment.
        #[arg(long, default_value = "none", value_parser = parse_render_mode)]
        render_mode: RenderMode,
        /// Also write an experimental Arrow IPC dataset when built with the arrow feature.
        #[arg(long, value_name = "PATH")]
        arrow: Option<PathBuf>,
    },
    /// Placeholder for the future interactive terminal viewer.
    View {
        /// Environment ID or alias.
        env_id: String,
        /// Number of environment tiles to show in the grid.
        #[arg(long, default_value_t = 4)]
        count: usize,
        /// Focused tile index.
        #[arg(long)]
        focus: Option<usize>,
        /// Terminal width used by the headless renderer.
        #[arg(long, default_value_t = 80)]
        width: u16,
        /// Terminal height used by the headless renderer.
        #[arg(long, default_value_t = 24)]
        height: u16,
        /// Deterministic seed used by the rendered environments.
        #[arg(long, default_value_t = 0)]
        seed: u64,
    },
}

#[derive(Debug)]
enum CliError {
    Gymnasium(GymnasiumError),
    Unsupported(String),
}

impl CliError {
    fn unsupported(message: impl Into<String>) -> Self {
        Self::Unsupported(message.into())
    }
}

impl From<GymnasiumError> for CliError {
    fn from(value: GymnasiumError) -> Self {
        Self::Gymnasium(value)
    }
}

impl Display for CliError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Gymnasium(err) => write!(f, "{err}"),
            Self::Unsupported(message) => write!(f, "{message}"),
        }
    }
}

impl std::error::Error for CliError {}

type CliResult<T> = Result<T, CliError>;

fn run(args: Args) -> CliResult<()> {
    match args.command {
        Command::List { aliases } => list_envs(aliases),
        Command::Check {
            env_id,
            seed,
            strict,
        } => check_env(&env_id, seed, strict),
        Command::Rollout {
            env_id,
            steps,
            seed,
            render_mode,
            record,
            arrow,
        } => {
            if record.is_some() || arrow.is_some() {
                return record_rollout(
                    &env_id,
                    steps,
                    seed,
                    render_mode,
                    record.as_ref(),
                    arrow.as_ref(),
                );
            }
            rollout(&env_id, steps, seed, render_mode)
        }
        Command::Record {
            env_id,
            path,
            steps,
            seed,
            render_mode,
            arrow,
        } => record_rollout(
            &env_id,
            steps,
            seed,
            render_mode,
            Some(&path),
            arrow.as_ref(),
        ),
        Command::View {
            env_id,
            count,
            focus,
            width,
            height,
            seed,
        } => view(&env_id, count, focus, width, height, seed),
    }
}

fn parse_render_mode(value: &str) -> Result<RenderMode, String> {
    RenderMode::from_str(value).map_err(|()| format!("invalid render mode '{value}'"))
}

#[cfg(not(all(feature = "envs", feature = "dataset")))]
fn recording_unavailable(env_id: &str, path: Option<&PathBuf>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "trajectory recording for '{env_id}'{suffix} requires rebuilding the CLI with the dataset feature"
    ))
}

#[cfg(any(
    not(all(feature = "envs", feature = "dataset")),
    all(feature = "envs", feature = "dataset", not(feature = "arrow"))
))]
fn arrow_unavailable(env_id: &str, path: Option<&PathBuf>) -> CliError {
    let suffix = path.map_or_else(String::new, |path| format!(" at '{}'", path.display()));
    CliError::unsupported(format!(
        "Arrow export for '{env_id}'{suffix} requires rebuilding the CLI with the arrow feature"
    ))
}

#[cfg(feature = "envs")]
fn native_registry() -> CliResult<gymnasium::Registry> {
    let mut registry = gymnasium::Registry::new();
    gymnasium::envs::register_all(&mut registry)?;
    Ok(registry)
}

#[cfg(feature = "envs")]
fn list_envs(aliases: bool) -> CliResult<()> {
    let registry = native_registry()?;

    for id in registry.ids() {
        println!("{id}");
    }

    if aliases {
        for (alias, id) in registry.aliases() {
            println!("{alias} -> {id}");
        }
    }

    Ok(())
}

#[cfg(not(feature = "envs"))]
fn list_envs(_aliases: bool) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
fn check_env(env_id: &str, seed: u64, strict: bool) -> CliResult<()> {
    let registry = native_registry()?;
    match canonical_env_id(&registry, env_id)?.as_str() {
        gymnasium::envs::CART_POLE_ID => check_native_env::<gymnasium::envs::CartPoleEnv>(
            &registry,
            env_id,
            gymnasium::envs::CartPoleConfig::default().with_seed(seed),
            seed,
            strict,
        ),
        gymnasium::envs::MOUNTAIN_CAR_ID => check_native_env::<gymnasium::envs::MountainCarEnv>(
            &registry,
            env_id,
            gymnasium::envs::MountainCarConfig::default().with_seed(seed),
            seed,
            strict,
        ),
        id => Err(CliError::unsupported(format!(
            "native environment '{id}' is registered but the CLI has no typed adapter for it yet"
        ))),
    }
}

#[cfg(not(feature = "envs"))]
fn check_env(_env_id: &str, _seed: u64, _strict: bool) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(feature = "envs")]
fn check_native_env<E>(
    registry: &gymnasium::Registry,
    env_id: &str,
    cfg: E::Config,
    seed: u64,
    strict: bool,
) -> CliResult<()>
where
    E: Env + 'static,
    E::ActionSpace: gymnasium::space::SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    let spec = registry.spec(env_id)?;
    let mut env = registry.make::<E>(env_id, cfg)?.checked();
    let options = if strict {
        EnvCheckOptions::strict()
    } else {
        EnvCheckOptions::warning()
    }
    .with_seed(seed);
    let report = gymnasium::check_env(&mut env, options)?;

    println!("env_id: {}", spec.id());
    println!(
        "check: {}",
        if report.is_ok() { "ok" } else { "issues-found" }
    );
    println!("issues: {}", report.issues().len());
    for issue in report.issues() {
        println!("issue: {issue}");
    }
    Ok(())
}

#[cfg(feature = "envs")]
fn rollout(env_id: &str, steps: u64, seed: u64, render_mode: RenderMode) -> CliResult<()> {
    let registry = native_registry()?;
    match canonical_env_id(&registry, env_id)?.as_str() {
        gymnasium::envs::CART_POLE_ID => rollout_native_env::<gymnasium::envs::CartPoleEnv>(
            &registry,
            env_id,
            gymnasium::envs::CartPoleConfig::default()
                .with_seed(seed)
                .with_render_mode(render_mode),
            steps,
            seed,
        ),
        gymnasium::envs::MOUNTAIN_CAR_ID => rollout_native_env::<gymnasium::envs::MountainCarEnv>(
            &registry,
            env_id,
            gymnasium::envs::MountainCarConfig::default()
                .with_seed(seed)
                .with_render_mode(render_mode),
            steps,
            seed,
        ),
        id => Err(CliError::unsupported(format!(
            "native environment '{id}' is registered but the CLI has no typed adapter for it yet"
        ))),
    }
}

#[cfg(not(feature = "envs"))]
fn rollout(_env_id: &str, _steps: u64, _seed: u64, _render_mode: RenderMode) -> CliResult<()> {
    Err(native_envs_unavailable())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_rollout(
    env_id: &str,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    record_path: Option<&PathBuf>,
    arrow_path: Option<&PathBuf>,
) -> CliResult<()> {
    #[cfg(not(feature = "arrow"))]
    if arrow_path.is_some() {
        return Err(arrow_unavailable(env_id, arrow_path));
    }

    let registry = native_registry()?;
    match canonical_env_id(&registry, env_id)?.as_str() {
        gymnasium::envs::CART_POLE_ID => {
            record_native_env::<gymnasium::envs::CartPoleEnv>(
                &registry,
                env_id,
                gymnasium::envs::CartPoleConfig::default()
                    .with_seed(seed)
                    .with_render_mode(render_mode),
                steps,
                seed,
                record_path,
                arrow_path,
            )
        }
        gymnasium::envs::MOUNTAIN_CAR_ID => {
            record_native_env::<gymnasium::envs::MountainCarEnv>(
                &registry,
                env_id,
                gymnasium::envs::MountainCarConfig::default()
                    .with_seed(seed)
                    .with_render_mode(render_mode),
                steps,
                seed,
                record_path,
                arrow_path,
            )
        }
        id => Err(CliError::unsupported(format!(
            "native environment '{id}' is registered but the CLI has no typed recorder adapter for it yet"
        ))),
    }
}

#[cfg(not(all(feature = "envs", feature = "dataset")))]
fn record_rollout(
    env_id: &str,
    _steps: u64,
    _seed: u64,
    _render_mode: RenderMode,
    record_path: Option<&PathBuf>,
    arrow_path: Option<&PathBuf>,
) -> CliResult<()> {
    if let Some(path) = record_path {
        Err(recording_unavailable(env_id, Some(path)))
    } else {
        Err(arrow_unavailable(env_id, arrow_path))
    }
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view(
    env_id: &str,
    count: usize,
    focus: Option<usize>,
    width: u16,
    height: u16,
    seed: u64,
) -> CliResult<()> {
    if count == 0 {
        return Err(CliError::unsupported(
            "view --count must be greater than zero for the terminal grid",
        ));
    }
    if let Some(focus) = focus {
        if focus >= count {
            return Err(CliError::unsupported(format!(
                "view --focus {focus} is outside the rendered grid of {count} tile(s)"
            )));
        }
    }
    if width == 0 || height == 0 {
        return Err(CliError::unsupported(
            "view --width and --height must both be greater than zero",
        ));
    }

    let registry = native_registry()?;
    let canonical_id = canonical_env_id(&registry, env_id)?;
    let spec = registry.spec(&canonical_id)?.clone();
    let frames = match canonical_id.as_str() {
        gymnasium::envs::CART_POLE_ID => view_native_env::<gymnasium::envs::CartPoleEnv, _>(
            &registry,
            env_id,
            count,
            seed,
            |seed| {
                gymnasium::envs::CartPoleConfig::default()
                    .with_seed(seed)
                    .with_render_mode(RenderMode::Text)
            },
        ),
        gymnasium::envs::MOUNTAIN_CAR_ID => {
            view_native_env::<gymnasium::envs::MountainCarEnv, _>(
                &registry,
                env_id,
                count,
                seed,
                |seed| {
                    gymnasium::envs::MountainCarConfig::default()
                        .with_seed(seed)
                        .with_render_mode(RenderMode::Text)
                },
            )
        }
        id => Err(CliError::unsupported(format!(
            "native environment '{id}' is registered but the CLI has no typed viewer adapter for it yet"
        ))),
    }?;

    let titles = (0..frames.len())
        .map(|index| format!("{} #{index}", spec.id()))
        .collect::<Vec<_>>();
    let tiles = titles
        .iter()
        .zip(frames.iter())
        .enumerate()
        .map(|(index, (title, text))| {
            gymnasium::envs::ratatui::EnvTile::new(title.as_str(), text.as_str())
                .focused(focus == Some(index))
        })
        .collect::<Vec<_>>();

    let area = Rect::new(0, 0, width, height);
    let mut buffer = Buffer::empty(area);
    gymnasium::envs::ratatui::EnvGrid::new(tiles)
        .focused_index(focus)
        .render(area, &mut buffer);
    print!("{}", buffer_to_string(&buffer));
    Ok(())
}

#[cfg(not(all(feature = "envs", feature = "ratatui")))]
fn view(
    env_id: &str,
    _count: usize,
    _focus: Option<usize>,
    _width: u16,
    _height: u16,
    _seed: u64,
) -> CliResult<()> {
    Err(CliError::unsupported(format!(
        "interactive terminal viewing for '{env_id}' requires the envs and ratatui features"
    )))
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn view_native_env<E, F>(
    registry: &gymnasium::Registry,
    env_id: &str,
    count: usize,
    seed: u64,
    cfg_for_seed: F,
) -> CliResult<Vec<String>>
where
    E: Env + 'static,
    E::ActionSpace: gymnasium::space::SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
    F: Fn(u64) -> E::Config,
{
    use rand::SeedableRng;

    let mut frames = Vec::with_capacity(count);

    for index in 0..count {
        let env_seed = seed.saturating_add(index as u64);
        let mut env = registry.make::<E>(env_id, cfg_for_seed(env_seed))?;
        let mut rng = rand::rngs::SmallRng::seed_from_u64(env_seed);

        env.reset()?;
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        let mut text = render_text(&mut env)?;
        if step.terminated || step.truncated {
            text.push_str("\n(done)");
        }
        env.close()?;
        frames.push(text);
    }

    Ok(frames)
}

#[cfg(all(feature = "envs", feature = "ratatui"))]
fn buffer_to_string(buffer: &Buffer) -> String {
    let area = *buffer.area();
    let mut lines = Vec::with_capacity(area.height as usize);

    for y in area.y..area.y + area.height {
        let mut line = String::new();
        for x in area.x..area.x + area.width {
            let symbol = buffer
                .cell((x, y))
                .map_or(" ", ratatui::buffer::Cell::symbol);
            line.push_str(symbol);
        }
        lines.push(line.trim_end().to_string());
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }

    lines.join("\n") + "\n"
}

#[cfg(feature = "envs")]
fn rollout_native_env<E>(
    registry: &gymnasium::Registry,
    env_id: &str,
    cfg: E::Config,
    steps: u64,
    seed: u64,
) -> CliResult<()>
where
    E: Env + 'static,
    E::DType: std::fmt::Debug,
    E::RewardType: Display,
    E::ActionSpace: gymnasium::space::SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

    let spec = registry.spec(env_id)?;
    let mut env = registry.make::<E>(env_id, cfg)?;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);

    let reset = env.reset()?;
    println!("env_id: {}", spec.id());
    println!(
        "reset: {}",
        summarize_tensor::<E::DType, E::TensorLike>(&reset.observation)
    );
    render_text_if_available(&mut env)?;

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action)?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<E::DType, E::TensorLike>(&step.observation)
        );
        render_text_if_available(&mut env)?;

        if step.terminated || step.truncated {
            break;
        }
    }

    env.close()?;
    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset"))]
fn record_native_env<E>(
    registry: &gymnasium::Registry,
    env_id: &str,
    cfg: E::Config,
    steps: u64,
    seed: u64,
    record_path: Option<&PathBuf>,
    arrow_path: Option<&PathBuf>,
) -> CliResult<()>
where
    E: Env<InfoType = gymnasium::Info> + 'static,
    E::DType: std::fmt::Debug + serde::Serialize,
    E::ActionDType: serde::Serialize,
    E::RewardType: Display + serde::Serialize + Into<f64>,
    E::ActionTensorLike: Clone,
    E::ActionSpace: gymnasium::space::SpaceSampleUniform<E::ActionDType, E::ActionTensorLike>,
{
    use rand::SeedableRng;

    let spec = registry.spec(env_id)?.clone();
    let mut env = registry.make::<E>(env_id, cfg)?;
    let mut rng = rand::rngs::SmallRng::seed_from_u64(seed);
    let mut recorder =
        gymnasium::ScalarTrajectoryRecorder::<E>::new(gymnasium::RecorderOptions::default());

    let reset = env.reset()?;
    recorder.record_reset(&reset.observation, &reset.info)?;
    println!("env_id: {}", spec.id());
    println!(
        "reset: {}",
        summarize_tensor::<E::DType, E::TensorLike>(&reset.observation)
    );
    render_text_if_available(&mut env)?;

    for step_index in 1..=steps {
        let action = env.action_space().sample(&mut rng)?;
        let step = env.step(action.clone())?;
        recorder.record_step(
            &action,
            &step.observation,
            step.reward,
            step.terminated,
            step.truncated,
            &step.info,
        )?;
        println!(
            "step={step_index} reward={} terminated={} truncated={} observation={}",
            step.reward,
            step.terminated,
            step.truncated,
            summarize_tensor::<E::DType, E::TensorLike>(&step.observation)
        );
        render_text_if_available(&mut env)?;

        if step.terminated || step.truncated {
            break;
        }
    }

    env.close()?;

    let metadata = gymnasium::DatasetMetadata::new("gymnasium_cli_rollout", spec.id()).with_tags([
        ("source", "gymnasium_cli"),
        ("schema", "experimental"),
        ("env_source", "rust"),
    ]);
    let metadata = if let Some(version) = spec.package_version() {
        metadata.with_package_version(version)
    } else {
        metadata
    };
    let batch = recorder.into_trajectory_batch(metadata);

    if let Some(path) = record_path {
        let mut writer = gymnasium::JsonlTrajectoryWriter::create(path)?;
        writer.write_batch(&batch)?;
        println!("recorded: {}", path.display());
    }

    if let Some(path) = arrow_path {
        write_arrow_batch(&batch, path)?;
        println!("arrow: {}", path.display());
    }

    Ok(())
}

#[cfg(all(feature = "envs", feature = "dataset", feature = "arrow"))]
fn write_arrow_batch<O, A, R>(
    batch: &gymnasium::TrajectoryBatch<O, A, R>,
    path: &PathBuf,
) -> CliResult<()>
where
    O: gymnasium::DType + serde::Serialize,
    A: gymnasium::DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    Ok(batch.write_arrow_ipc(path)?)
}

#[cfg(all(feature = "envs", feature = "dataset", not(feature = "arrow")))]
fn write_arrow_batch<O, A, R>(
    _batch: &gymnasium::TrajectoryBatch<O, A, R>,
    path: &PathBuf,
) -> CliResult<()>
where
    O: gymnasium::DType + serde::Serialize,
    A: gymnasium::DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    Err(arrow_unavailable("<native>", Some(path)))
}

#[cfg(feature = "envs")]
fn canonical_env_id(registry: &gymnasium::Registry, env_id: &str) -> CliResult<String> {
    match registry.spec(env_id) {
        Ok(spec) => Ok(spec.id().to_string()),
        Err(_) if !env_id.starts_with("rs/") => Err(CliError::unsupported(format!(
            "Python/Gymnasium environment IDs like '{env_id}' are not supported by this CLI slice yet; use a native rs/... ID"
        ))),
        Err(err) => Err(err.into()),
    }
}

#[cfg(feature = "envs")]
fn summarize_tensor<T, A>(tensor: &A) -> String
where
    T: gymnasium::DType + std::fmt::Debug,
    A: TensorLike<T>,
{
    let shape = tensor.shape();
    let values = tensor
        .as_slice()
        .map(|values| {
            let preview = values
                .iter()
                .take(6)
                .map(|value| format!("{value:?}"))
                .collect::<Vec<_>>()
                .join(", ");
            if values.len() > 6 {
                format!("[{preview}, ...]")
            } else {
                format!("[{preview}]")
            }
        })
        .unwrap_or_else(|| "<non-contiguous>".to_string());

    format!("shape={:?} values={values}", shape.as_ref())
}

#[cfg(feature = "envs")]
fn render_text_if_available<E>(env: &mut gymnasium::WrappedEnv<E>) -> GymnasiumResult<()>
where
    E: Env,
{
    let text = render_text(env)?;
    if !text.is_empty() {
        println!("{text}");
    }
    Ok(())
}

#[cfg(feature = "envs")]
fn render_text<E>(env: &mut gymnasium::WrappedEnv<E>) -> GymnasiumResult<String>
where
    E: Env,
{
    let output = env.render()?;
    Ok(output
        .as_any()
        .downcast_ref::<String>()
        .cloned()
        .unwrap_or_default())
}

#[cfg(not(feature = "envs"))]
fn native_envs_unavailable() -> CliError {
    CliError::unsupported(
        "native environments are not available; rebuild the CLI with the envs feature",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_python_style_render_mode_aliases() {
        assert_eq!(
            parse_render_mode("rgb_array").unwrap().to_string(),
            "rgb_array"
        );
        assert_eq!(parse_render_mode("text").unwrap(), RenderMode::Text);
    }
}
