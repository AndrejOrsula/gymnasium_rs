use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Read},
    path::Path,
    time::Duration,
};

use gymnasium::{JsonlTrajectoryReader, Scene, TensorRecord};
use gymnasium_tui::{
    rendering::{Buffer, Rect, Widget},
    runner::{
        run_stdout, validate_stdout_terminal, RunnerAction, RunnerConfig, RunnerMode, RunnerState,
        TerminalApp,
    },
    PushOutcome, ScalarSeries, SceneWidget, SeriesKey, TrendChart,
};
use serde_json::Value;

use crate::{CliError, CliResult, WatchFormat, WatchRequest};

const FORMAT_GUIDANCE: &str = "use --format trajectory|metrics|arrow to select it explicitly";
const REPLAY_INTERVAL: Duration = Duration::from_millis(250);
const METRIC_REDRAW_INTERVAL: Duration = Duration::from_secs(1);

type JsonTrajectoryReader<B> = JsonlTrajectoryReader<B>;

#[derive(Debug, serde::Deserialize)]
struct OniroMetricRow {
    step: u64,
    phase: String,
    name: String,
    values: BTreeMap<String, f64>,
}

struct TrajectoryFrame {
    batch_index: usize,
    episode_index: usize,
    transition_index: Option<usize>,
    transition_count: usize,
    env_id: String,
    scene: Scene,
    episode_return: f64,
}

struct TrajectoryWatch {
    frames: Vec<TrajectoryFrame>,
    episode_returns: ScalarSeries,
    episode_count: usize,
    cursor: usize,
}

impl TrajectoryWatch {
    fn from_reader<B>(reader: B) -> CliResult<Self>
    where
        B: BufRead,
    {
        let mut reader = JsonTrajectoryReader::new(reader);
        let mut frames = Vec::new();
        let mut episode_returns = ScalarSeries::new(
            SeriesKey::from_parts(["trajectory", "episode_return"]),
            "episode return",
        );
        let mut episode_count = 0_usize;
        let mut batch_index = 0_usize;

        while let Some(batch) = reader.next_batch::<Value, Value, f64>().map_err(|error| {
            CliError::unsupported(format!("failed to read trajectory JSONL: {error}"))
        })? {
            let env_id = batch.metadata().env_id();
            for episode in batch.episodes() {
                let episode_index = episode_count;
                episode_count = episode_count.saturating_add(1);
                let transition_count = episode.transitions().len();
                frames.push(TrajectoryFrame {
                    batch_index,
                    episode_index,
                    transition_index: None,
                    transition_count,
                    env_id: env_id.to_string(),
                    scene: scene_from_record(
                        env_id,
                        episode.reset().observation(),
                        batch_index,
                        episode_index,
                        None,
                    )?,
                    episode_return: 0.0,
                });

                let mut episode_return = 0.0_f64;
                for (transition_index, transition) in episode.transitions().iter().enumerate() {
                    episode_return += *transition.reward();
                    if !episode_return.is_finite() {
                        return Err(CliError::unsupported(format!(
                            "trajectory batch {batch_index} episode {episode_index} has a non-finite cumulative return at transition {transition_index}"
                        )));
                    }
                    let observation = transition
                        .final_observation()
                        .unwrap_or_else(|| transition.observation());
                    frames.push(TrajectoryFrame {
                        batch_index,
                        episode_index,
                        transition_index: Some(transition_index),
                        transition_count,
                        env_id: env_id.to_string(),
                        scene: scene_from_record(
                            env_id,
                            observation,
                            batch_index,
                            episode_index,
                            Some(transition_index),
                        )?,
                        episode_return,
                    });
                }

                let x = u64::try_from(episode_index).map_err(|_| {
                    CliError::unsupported(format!(
                        "trajectory episode index {episode_index} does not fit in u64"
                    ))
                })?;
                if episode_returns.push(x, episode_return) != PushOutcome::Accepted {
                    return Err(CliError::unsupported(format!(
                        "trajectory episode {episode_index} has an invalid return sample"
                    )));
                }
            }
            batch_index = batch_index.saturating_add(1);
        }

        if frames.is_empty() {
            return Err(CliError::unsupported(
                "trajectory contains no episodes to browse",
            ));
        }

        Ok(Self {
            frames,
            episode_returns,
            episode_count,
            cursor: 0,
        })
    }

    fn advance(&mut self) {
        self.cursor = (self.cursor + 1) % self.frames.len();
    }

    fn on_action(&mut self, action: RunnerAction) {
        match action {
            RunnerAction::FocusNext => self.advance(),
            RunnerAction::FocusPrevious => {
                self.cursor = if self.cursor == 0 {
                    self.frames.len() - 1
                } else {
                    self.cursor - 1
                };
            }
            RunnerAction::FocusFirst => self.cursor = 0,
            RunnerAction::FocusLast => self.cursor = self.frames.len() - 1,
            RunnerAction::Quit
            | RunnerAction::TogglePause
            | RunnerAction::StepOnce
            | RunnerAction::ToggleZoom
            | RunnerAction::IncreaseCount
            | RunnerAction::DecreaseCount
            | RunnerAction::Faster
            | RunnerAction::Slower
            | RunnerAction::ToggleHelp
            | RunnerAction::NextPanel
            | RunnerAction::Resize => {}
        }
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        clear_area(area, buffer);
        if area.is_empty() {
            return;
        }

        let frame_index = self.cursor;
        let frame = &self.frames[frame_index];
        let position = frame.transition_index.map_or_else(
            || "reset".to_string(),
            |index| format!("transition {}/{}", index + 1, frame.transition_count),
        );
        write_line(
            buffer,
            area,
            0,
            &format!(
                "trajectory {} frame {}/{} batch={} episode={}/{} {position}",
                if state.is_paused() { "scrub" } else { "replay" },
                frame_index + 1,
                self.frames.len(),
                frame.batch_index,
                frame.episode_index + 1,
                self.episode_count,
            ),
        );
        if area.height > 1 {
            write_line(
                buffer,
                area,
                1,
                &format!(
                    "env_id={} episode_return={:.6}",
                    frame.env_id, frame.episode_return
                ),
            );
        }

        let content = content_below(area, 2);
        if content.is_empty() {
            return;
        }
        let scene_height = if content.height >= 8 {
            content.height.saturating_mul(2) / 3
        } else {
            content.height
        };
        let scene_area = Rect::new(content.x, content.y, content.width, scene_height);
        SceneWidget::new(&frame.scene).render(scene_area, buffer);

        let chart_area = Rect::new(
            content.x,
            content.y.saturating_add(scene_height),
            content.width,
            content.height.saturating_sub(scene_height),
        );
        if !chart_area.is_empty() {
            TrendChart::new([&self.episode_returns]).render(chart_area, buffer);
        }
    }
}

#[derive(Debug)]
struct MetricsWatch {
    rows: usize,
    series: Vec<ScalarSeries>,
}

impl MetricsWatch {
    fn from_reader<B>(mut reader: B) -> CliResult<Self>
    where
        B: BufRead,
    {
        let mut series = BTreeMap::<SeriesKey, ScalarSeries>::new();
        let mut line = String::new();
        let mut line_number = 0_usize;
        let mut rows = 0_usize;

        loop {
            line.clear();
            if reader.read_line(&mut line)? == 0 {
                break;
            }
            line_number = line_number.saturating_add(1);
            if line.trim().is_empty() {
                continue;
            }
            let row: OniroMetricRow = serde_json::from_str(&line).map_err(|error| {
                CliError::unsupported(format!(
                    "failed to deserialize metrics record at line {line_number}: {error}"
                ))
            })?;
            rows = rows.saturating_add(1);

            for (value_key, value) in row.values {
                let key =
                    SeriesKey::from_parts([row.phase.clone(), row.name.clone(), value_key.clone()]);
                let label = format!("{}/{}/{}", row.phase, row.name, value_key);
                let scalar = series
                    .entry(key.clone())
                    .or_insert_with(|| ScalarSeries::new(key, label));
                let outcome = scalar.push(row.step, value);
                if outcome != PushOutcome::Accepted {
                    return Err(CliError::unsupported(format!(
                        "invalid metrics sample at line {line_number} for {}/{}/{}: {outcome:?}",
                        row.phase, row.name, value_key
                    )));
                }
            }
        }

        if rows == 0 {
            return Err(CliError::unsupported(
                "metrics JSONL contains no nonblank records",
            ));
        }
        if series.is_empty() {
            return Err(CliError::unsupported(
                "metrics JSONL contains no values to plot",
            ));
        }

        Ok(Self {
            rows,
            series: series.into_values().collect(),
        })
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        clear_area(area, buffer);
        if area.is_empty() {
            return;
        }
        let selected = state.focus().min(self.series.len().saturating_sub(1));
        write_line(
            buffer,
            area,
            0,
            &format!(
                "metrics rows={} series={} selected={}",
                self.rows,
                self.series.len(),
                self.series[selected].label()
            ),
        );
        let chart_area = content_below(area, 1);
        if !chart_area.is_empty() {
            TrendChart::new(self.series.iter()).render(chart_area, buffer);
        }
    }
}

enum WatchApp {
    Trajectory(TrajectoryWatch),
    Metrics(MetricsWatch),
}

impl TerminalApp for WatchApp {
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        match self {
            Self::Trajectory(trajectory) => trajectory.frames.len(),
            Self::Metrics(metrics) => metrics.series.len(),
        }
    }

    fn step_interval(&self) -> Duration {
        match self {
            Self::Trajectory(_) => REPLAY_INTERVAL,
            Self::Metrics(_) => METRIC_REDRAW_INTERVAL,
        }
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        match self {
            Self::Trajectory(trajectory) => trajectory.render(state, area, buffer),
            Self::Metrics(metrics) => metrics.render(state, area, buffer),
        }
    }

    fn step(&mut self) -> Result<(), Self::Error> {
        if let Self::Trajectory(trajectory) = self {
            trajectory.advance();
        }
        Ok(())
    }

    fn on_action(&mut self, action: RunnerAction, _state: &RunnerState) -> Result<(), Self::Error> {
        if let Self::Trajectory(trajectory) = self {
            trajectory.on_action(action);
        }
        Ok(())
    }

    fn add_tile(&mut self) -> Result<(), Self::Error> {
        Err(CliError::unsupported(
            "offline watch data has a fixed number of records",
        ))
    }

    fn remove_tile(&mut self) -> Result<(), Self::Error> {
        Err(CliError::unsupported(
            "offline watch data has a fixed number of records",
        ))
    }

    fn close(&mut self) -> Result<(), Self::Error> {
        Ok(())
    }
}

pub(super) fn watch(request: WatchRequest<'_>) -> CliResult<()> {
    let format = resolve_format(request.path, request.format)?;
    if format == WatchFormat::Arrow {
        return watch_arrow_summary(request.path);
    }

    let file = File::open(request.path)?;
    let reader = BufReader::new(file);
    let mut app = match format {
        WatchFormat::Trajectory => WatchApp::Trajectory(TrajectoryWatch::from_reader(reader)?),
        WatchFormat::Metrics => WatchApp::Metrics(MetricsWatch::from_reader(reader)?),
        WatchFormat::Arrow => unreachable!("Arrow returns before constructing a replay app"),
    };

    validate_stdout_terminal().map_err(|error| CliError::unsupported(error.to_string()))?;
    run_stdout(&mut app, RunnerConfig::default())
        .map_err(|error| CliError::unsupported(error.to_string()))
}

#[cfg(feature = "arrow")]
fn watch_arrow_summary(path: &Path) -> CliResult<()> {
    println!("watch mode: Arrow summary-only");
    crate::dataset::inspect_dataset(path)
}

#[cfg(not(feature = "arrow"))]
fn watch_arrow_summary(path: &Path) -> CliResult<()> {
    crate::dataset::inspect_dataset(path)
}

fn resolve_format(path: &Path, explicit: Option<WatchFormat>) -> CliResult<WatchFormat> {
    explicit.map_or_else(|| detect_format(path), Ok)
}

fn detect_format(path: &Path) -> CliResult<WatchFormat> {
    let mut prefix = Vec::with_capacity(6);
    File::open(path)?.take(6).read_to_end(&mut prefix)?;
    if prefix == b"ARROW1" {
        return Ok(WatchFormat::Arrow);
    }

    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    let mut line = String::new();
    let mut line_number = 0_usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            return Err(CliError::unsupported(format!(
                "cannot detect watch format at line 1 (EOF): input contains no nonblank record; {FORMAT_GUIDANCE}"
            )));
        }
        line_number = line_number.saturating_add(1);
        if !line.trim().is_empty() {
            return classify_json_record(&line, line_number);
        }
    }
}

fn classify_json_record(line: &str, line_number: usize) -> CliResult<WatchFormat> {
    let record: Value = serde_json::from_str(line).map_err(|error| {
        CliError::unsupported(format!(
            "cannot detect watch format at line {line_number}: invalid JSON object: {error}; {FORMAT_GUIDANCE}"
        ))
    })?;
    let Some(object) = record.as_object() else {
        return Err(CliError::unsupported(format!(
            "unknown watch format at line {line_number}: expected a JSON object; {FORMAT_GUIDANCE}"
        )));
    };

    let trajectory = object
        .get("type")
        .and_then(Value::as_str)
        .is_some_and(|kind| matches!(kind, "metadata" | "episode"))
        && object.contains_key("payload");
    let metrics = ["step", "phase", "name", "values"]
        .iter()
        .all(|field| object.contains_key(*field));

    match (trajectory, metrics) {
        (true, false) => Ok(WatchFormat::Trajectory),
        (false, true) => Ok(WatchFormat::Metrics),
        (true, true) => Err(CliError::unsupported(format!(
            "ambiguous watch format at line {line_number}: record matches trajectory and metrics schemas; {FORMAT_GUIDANCE}"
        ))),
        (false, false) => Err(CliError::unsupported(format!(
            "unknown watch format at line {line_number}: record matches neither trajectory nor metrics schema; {FORMAT_GUIDANCE}"
        ))),
    }
}

fn scene_from_record(
    env_id: &str,
    observation: &TensorRecord<Value>,
    batch_index: usize,
    episode_index: usize,
    transition_index: Option<usize>,
) -> CliResult<Scene> {
    let context = transition_index.map_or_else(
        || format!("batch {batch_index} episode {episode_index} reset"),
        |index| format!("batch {batch_index} episode {episode_index} transition {index}"),
    );
    let expected_len = observation
        .shape()
        .iter()
        .try_fold(1_usize, |size, dimension| size.checked_mul(*dimension))
        .ok_or_else(|| {
            CliError::unsupported(format!(
                "trajectory {context} observation shape {:?} overflows usize",
                observation.shape()
            ))
        })?;
    if expected_len != observation.values().len() {
        return Err(CliError::unsupported(format!(
            "trajectory {context} observation shape {:?} expects {expected_len} values but contains {}",
            observation.shape(),
            observation.values().len()
        )));
    }
    let values = observation
        .values()
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let value = value.as_f64().ok_or_else(|| {
                CliError::unsupported(format!(
                    "trajectory {context} observation value {index} is not numeric"
                ))
            })?;
            let value = value as f32;
            if !value.is_finite() {
                return Err(CliError::unsupported(format!(
                    "trajectory {context} observation value {index} is outside finite f32 range"
                )));
            }
            Ok(value)
        })
        .collect::<CliResult<Vec<_>>>()?;

    gymnasium::envs::scene_from_obs(env_id, &values).ok_or_else(|| {
        CliError::unsupported(format!(
            "trajectory {context} cannot reconstruct a supported scene for env ID '{env_id}' from observation shape {:?}",
            observation.shape()
        ))
    })
}

fn clear_area(area: Rect, buffer: &mut Buffer) {
    let area = area.intersection(*buffer.area());
    for y in area.top()..area.bottom() {
        for x in area.left()..area.right() {
            buffer[(x, y)].reset();
        }
    }
}

fn content_below(area: Rect, lines: u16) -> Rect {
    let skipped = lines.min(area.height);
    Rect::new(
        area.x,
        area.y.saturating_add(skipped),
        area.width,
        area.height.saturating_sub(skipped),
    )
}

fn write_line(buffer: &mut Buffer, area: Rect, row: u16, text: &str) {
    let area = area.intersection(*buffer.area());
    if row >= area.height {
        return;
    }
    let y = area.y.saturating_add(row);
    for (offset, character) in text.chars().take(usize::from(area.width)).enumerate() {
        let Ok(offset) = u16::try_from(offset) else {
            break;
        };
        let mut encoded = [0_u8; 4];
        buffer[(area.x.saturating_add(offset), y)].set_symbol(character.encode_utf8(&mut encoded));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium_tui::{apply_action, buffer_to_string};
    use std::io::Cursor;

    const TRAJECTORY_FIXTURE: &str =
        include_str!("../tests/fixtures/watch_trajectory_appended.jsonl");
    const METRICS_FIXTURE: &str = include_str!("../tests/fixtures/watch_oniro_metrics.jsonl");
    const AMBIGUOUS_FIXTURE: &str = include_str!("../tests/fixtures/watch_ambiguous.jsonl");
    const UNKNOWN_FIXTURE: &str = include_str!("../tests/fixtures/watch_unknown.jsonl");
    const UNKNOWN_ENV_FIXTURE: &str = include_str!("../tests/fixtures/watch_unknown_env.jsonl");
    const WRONG_OBSERVATION_SHAPE_FIXTURE: &str =
        include_str!("../tests/fixtures/watch_wrong_observation_shape.jsonl");

    #[test]
    fn watch_detection_classifies_complete_records_and_reports_exact_lines() {
        let trajectory = TRAJECTORY_FIXTURE.lines().next().unwrap();
        let metrics = METRICS_FIXTURE.lines().next().unwrap();
        assert_eq!(
            classify_json_record(trajectory, 4).unwrap(),
            WatchFormat::Trajectory
        );
        assert_eq!(
            classify_json_record(metrics, 7).unwrap(),
            WatchFormat::Metrics
        );

        let ambiguous = classify_json_record(AMBIGUOUS_FIXTURE, 3).unwrap_err();
        assert!(
            ambiguous
                .to_string()
                .contains("ambiguous watch format at line 3"),
            "{ambiguous}"
        );
        assert!(ambiguous.to_string().contains(FORMAT_GUIDANCE));

        let unknown = classify_json_record(UNKNOWN_FIXTURE, 5).unwrap_err();
        assert!(
            unknown
                .to_string()
                .contains("unknown watch format at line 5"),
            "{unknown}"
        );
        assert!(unknown.to_string().contains(FORMAT_GUIDANCE));
    }

    #[test]
    fn watch_detection_uses_magic_not_extension_and_honors_override() {
        let path = temp_path("watch-misleading", "arrow");
        std::fs::write(&path, METRICS_FIXTURE).unwrap();

        assert_eq!(detect_format(&path).unwrap(), WatchFormat::Metrics);
        assert_eq!(
            resolve_format(&path, Some(WatchFormat::Trajectory)).unwrap(),
            WatchFormat::Trajectory
        );

        std::fs::write(&path, b"ARROW1synthetic").unwrap();
        assert_eq!(detect_format(&path).unwrap(), WatchFormat::Arrow);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn watch_metrics_fixture_maps_every_value_to_structural_series_keys() {
        let metrics = MetricsWatch::from_reader(Cursor::new(METRICS_FIXTURE)).unwrap();
        assert_eq!(metrics.rows, 3);
        assert_eq!(metrics.series.len(), 3);

        let by_key = metrics
            .series
            .iter()
            .map(|series| (series.key().parts().to_vec(), series))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(
            by_key[&vec!["train".into(), "loss".into(), "actor".into()]]
                .points()
                .len(),
            2
        );
        assert_eq!(
            by_key[&vec!["train".into(), "loss".into(), "critic".into()]]
                .latest()
                .unwrap()
                .value,
            2.0
        );
        assert_eq!(
            by_key[&vec!["eval".into(), "return".into(), "mean".into()]]
                .latest()
                .unwrap()
                .value,
            42.0
        );
        assert_ne!(
            SeriesKey::from_parts(["train/loss", "actor"]),
            SeriesKey::from_parts(["train", "loss/actor"])
        );
    }

    #[test]
    fn watch_trajectory_fixture_browses_appended_scenes_and_replays_frames() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap();
        assert_eq!(trajectory.episode_count, 2);
        assert_eq!(trajectory.frames.len(), 4);
        assert_eq!(trajectory.frames[0].env_id, "rs/classic_control/cart_pole");
        assert_eq!(
            trajectory.frames[2].env_id,
            "rs/classic_control/mountain_car"
        );
        assert_eq!(trajectory.frames[3].transition_index, Some(0));
        assert_eq!(trajectory.frames[3].episode_return, -1.0);

        assert_eq!(trajectory.cursor, 0);
        trajectory.advance();
        assert_eq!(trajectory.cursor, 1);
    }

    #[test]
    fn watch_trajectory_cursor_owns_timed_replay_and_focus_actions_with_wrap() {
        let mut app = WatchApp::Trajectory(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        );
        let mut state = RunnerState::new(app.tile_count(), 0);

        app.step().unwrap();
        app.step().unwrap();
        apply_action(&mut app, &mut state, RunnerAction::TogglePause).unwrap();
        assert!(state.is_paused());

        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap();
        assert_eq!(trajectory_cursor(&app), 2);

        apply_action(&mut app, &mut state, RunnerAction::FocusFirst).unwrap();
        assert_eq!(trajectory_cursor(&app), 0);
        apply_action(&mut app, &mut state, RunnerAction::FocusPrevious).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);

        apply_action(&mut app, &mut state, RunnerAction::FocusLast).unwrap();
        assert_eq!(trajectory_cursor(&app), 3);
        apply_action(&mut app, &mut state, RunnerAction::FocusNext).unwrap();
        assert_eq!(trajectory_cursor(&app), 0);
    }

    #[test]
    fn watch_trajectory_rejects_unknown_env_with_reset_context() {
        let error = match TrajectoryWatch::from_reader(Cursor::new(UNKNOWN_ENV_FIXTURE)) {
            Ok(_) => panic!("unknown environment must be rejected"),
            Err(error) => error,
        };
        let error = error.to_string();

        assert!(
            error.contains("batch 0 episode 0 reset"),
            "missing reset context: {error}"
        );
        assert!(
            error.contains("env ID 'rs/classic_control/not_real'"),
            "missing environment ID: {error}"
        );
        assert!(
            error.contains("cannot reconstruct a supported scene"),
            "missing reconstruction error: {error}"
        );
    }

    #[test]
    fn watch_trajectory_rejects_wrong_shape_with_transition_context() {
        let error = match TrajectoryWatch::from_reader(Cursor::new(WRONG_OBSERVATION_SHAPE_FIXTURE))
        {
            Ok(_) => panic!("wrong observation shape must be rejected"),
            Err(error) => error,
        };
        let error = error.to_string();

        assert!(
            error.contains("batch 0 episode 0 transition 0"),
            "missing transition context: {error}"
        );
        assert!(
            error.contains("env ID 'rs/classic_control/cart_pole'"),
            "missing environment ID: {error}"
        );
        assert!(
            error.contains("observation shape [2]"),
            "missing observation shape: {error}"
        );
        assert!(
            error.contains("cannot reconstruct a supported scene"),
            "missing reconstruction error: {error}"
        );
    }

    #[test]
    fn watch_rendering_clips_tiny_areas_and_clears_reused_buffers() {
        let mut app = WatchApp::Trajectory(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        );
        let state = RunnerState::new(app.tile_count(), 0);

        let tiny_area = Rect::new(0, 0, 1, 1);
        let mut tiny = Buffer::empty(tiny_area);
        app.render(&state, tiny_area, &mut tiny);

        let area = Rect::new(0, 0, 80, 20);
        let mut buffer = Buffer::empty(area);
        app.render(&state, area, &mut buffer);
        assert!(buffer_to_string(&buffer).contains("reset"));

        app.step().unwrap();
        app.render(&state, area, &mut buffer);
        let rendered = buffer_to_string(&buffer);
        assert!(rendered.contains("transition 1/1"), "{rendered}");
        assert!(rendered.contains("episode_return=1.000000"), "{rendered}");
    }

    #[test]
    fn watch_metrics_rejects_nonmonotone_series_with_line_number() {
        let input = concat!(
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":1.0}}\n",
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":0.5}}\n",
        );
        let error = MetricsWatch::from_reader(Cursor::new(input)).unwrap_err();
        assert!(error.to_string().contains("line 2"), "{error}");
        assert!(error.to_string().contains("train/loss/actor"), "{error}");
    }

    fn temp_path(prefix: &str, extension: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "{prefix}-{}-{nanos}.{extension}",
            std::process::id()
        ))
    }

    fn trajectory_cursor(app: &WatchApp) -> usize {
        match app {
            WatchApp::Trajectory(trajectory) => trajectory.cursor,
            WatchApp::Metrics(_) => panic!("expected trajectory watch app"),
        }
    }
}
