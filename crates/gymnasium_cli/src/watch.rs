//! Offline TUI playback of recorded trajectory/metrics JSONL and Arrow summaries.
//!
//! `watch` is deliberately **eager and offline**: it consumes a completed file (lazily indexed,
//! decoding at most one episode on demand) and has **no follow/live-file mode** — it never tails
//! a file that a trainer is still appending to. A streaming follow mode is deliberately out of
//! scope until a real consumer needs it. Unsupported inputs fail with explicit errors (format
//! guidance, bounded-row/series rejections below), never by silently degrading.
//!
//! Ingress bounds are deliberately not uniform, so it is worth being precise about which path
//! protects what. Automatic format detection and the metrics parser read rows through the
//! `WATCH_JSONL_ROW_BYTE_LIMIT` byte bound, and metrics additionally enforce the
//! `METRIC_SERIES_LIMIT` cardinality cap at both parse and insert time, because metric labels
//! are arbitrary strings and cardinality alone cannot bound memory. Trajectory playback streams
//! through `JsonlTrajectoryReader`, whose documented contract is files written by this
//! workspace's own writer, and it applies no per-row byte bound — a legitimate episode record
//! carries tensor payloads with no useful fixed ceiling. Detection reads only the first nonblank
//! row, and an explicit `--format trajectory` skips detection altogether, so an oversized row in
//! a malformed or hostile trajectory file is read into memory in full. Point `watch` at
//! trajectory files you produced.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom},
    path::Path,
    time::Duration,
};

use gymnasium::{
    Episode, JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord, Scene, TensorRecord,
};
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
/// Upper bound on distinct metric series (phase/name/value-key triples) the
/// metrics watch will materialize before rejecting the input.
const METRIC_SERIES_LIMIT: usize = 256;
/// Upper bound on one physical JSONL row read by automatic detection or the
/// metrics parser. Cardinality alone cannot bound memory when labels are
/// attacker-controlled strings.
const WATCH_JSONL_ROW_BYTE_LIMIT: usize = 1024 * 1024;

#[derive(Debug, serde::Deserialize)]
struct OniroMetricRow {
    step: u64,
    phase: String,
    name: String,
    values: BoundedMetricValues,
}

#[derive(Debug)]
struct BoundedMetricValues(BTreeMap<String, f64>);

impl<'de> serde::Deserialize<'de> for BoundedMetricValues {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct MetricValuesVisitor;

        impl<'de> serde::de::Visitor<'de> for MetricValuesVisitor {
            type Value = BoundedMetricValues;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a bounded map of scalar metric values")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut values = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, f64>()? {
                    if !values.contains_key(&key) && values.len() >= METRIC_SERIES_LIMIT {
                        return Err(serde::de::Error::custom(format!(
                            "metrics values map exceeds the {METRIC_SERIES_LIMIT}-entry allocation limit"
                        )));
                    }
                    values.insert(key, value);
                }
                Ok(BoundedMetricValues(values))
            }
        }

        deserializer.deserialize_map(MetricValuesVisitor)
    }
}

/// Index entry for one episode record: physical location plus the summary
/// scalars needed for cursor math and charts. No tensor payloads are retained.
#[derive(Clone, Copy)]
struct EpisodeIndexEntry {
    batch_index: usize,
    env_id_index: usize,
    location: JsonlRecordLocation,
    transition_count: usize,
    frame_start: usize,
}

/// The one currently prepared frame (scene plus header facts).
struct CurrentFrame {
    episode_slot: usize,
    batch_index: usize,
    env_id_index: usize,
    transition_index: Option<usize>,
    transition_count: usize,
    scene: Scene,
    episode_return: f64,
}

/// Lazily-indexed trajectory replay.
///
/// Construction streams the input once through the record-level JSONL reader:
/// every record is validated at ingress (dataset-domain rules plus scene
/// reconstructability and finite returns), but only a per-episode index and
/// the per-episode return series are retained. Frames are decoded on demand
/// from the recorded byte locations, holding at most one decoded episode.
struct TrajectoryWatch<S> {
    source: S,
    env_ids: Vec<String>,
    episodes: Vec<EpisodeIndexEntry>,
    total_frames: usize,
    episode_returns: ScalarSeries,
    episode_count: usize,
    cursor: usize,
    /// At most one decoded episode, keyed by its episode slot.
    decoded: Option<(usize, Episode<Value, Value, f64>)>,
    /// Deterministic memory proxy: number of on-demand episode decodes.
    episode_loads: usize,
    current: Option<CurrentFrame>,
}

impl<S> TrajectoryWatch<S>
where
    S: BufRead + Seek,
{
    fn from_reader(source: S) -> CliResult<Self> {
        let mut reader = JsonlTrajectoryReader::new(source);
        let mut env_ids: Vec<String> = Vec::new();
        let mut episodes: Vec<EpisodeIndexEntry> = Vec::new();
        let mut episode_returns = ScalarSeries::new(
            SeriesKey::from_parts(["trajectory", "episode_return"]),
            "episode return",
        );
        let mut total_frames = 0_usize;

        loop {
            let record = reader.next_record::<Value, Value, f64>().map_err(|error| {
                CliError::unsupported(format!("failed to read trajectory JSONL: {error}"))
            })?;
            let Some((location, record)) = record else {
                break;
            };
            match record {
                JsonlTrajectoryRecord::Metadata(metadata) => {
                    env_ids.push(metadata.env_id().to_string());
                }
                JsonlTrajectoryRecord::Episode(episode) => {
                    let env_id_index = env_ids.len().checked_sub(1).ok_or_else(|| {
                        CliError::unsupported(
                            "trajectory episode appeared before metadata".to_string(),
                        )
                    })?;
                    let batch_index = env_id_index;
                    let env_id = &env_ids[env_id_index];
                    let episode_index = episodes.len();

                    scene_from_record(
                        env_id,
                        episode.reset().observation(),
                        batch_index,
                        episode_index,
                        None,
                    )?;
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
                        scene_from_record(
                            env_id,
                            observation,
                            batch_index,
                            episode_index,
                            Some(transition_index),
                        )?;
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

                    let transition_count = episode.transitions().len();
                    episodes.push(EpisodeIndexEntry {
                        batch_index,
                        env_id_index,
                        location,
                        transition_count,
                        frame_start: total_frames,
                    });
                    total_frames += 1 + transition_count;
                }
            }
        }

        if episodes.is_empty() {
            return Err(CliError::unsupported(
                "trajectory contains no episodes to browse",
            ));
        }

        let episode_count = episodes.len();
        let mut watch = Self {
            source: reader.into_inner(),
            env_ids,
            episodes,
            total_frames,
            episode_returns,
            episode_count,
            cursor: 0,
            decoded: None,
            episode_loads: 0,
            current: None,
        };
        watch.prepare_current()?;
        Ok(watch)
    }

    /// Maps a frame index to its episode slot and transition offset.
    fn frame_parts(&self, frame_index: usize) -> (usize, Option<usize>) {
        let slot = match self
            .episodes
            .binary_search_by(|entry| entry.frame_start.cmp(&frame_index))
        {
            Ok(slot) => slot,
            Err(insertion) => insertion.saturating_sub(1),
        };
        let offset = frame_index - self.episodes[slot].frame_start;
        (slot, offset.checked_sub(1))
    }

    /// Decodes the episode at `slot` from its byte location unless it is
    /// already the cached episode.
    fn load_episode(&mut self, slot: usize) -> CliResult<()> {
        if self
            .decoded
            .as_ref()
            .is_some_and(|(cached_slot, _)| *cached_slot == slot)
        {
            return Ok(());
        }

        let location = self.episodes[slot].location;
        self.source
            .seek(SeekFrom::Start(location.byte_offset()))
            .map_err(|error| {
                CliError::unsupported(format!(
                    "failed to seek to trajectory episode {slot}: {error}"
                ))
            })?;
        let mut line = String::with_capacity(location.byte_len());
        (&mut self.source)
            .take(location.byte_len() as u64)
            .read_to_string(&mut line)
            .map_err(|error| {
                CliError::unsupported(format!(
                    "failed to re-read trajectory episode {slot}: {error}"
                ))
            })?;
        let record =
            JsonlTrajectoryRecord::<Value, Value, f64>::parse_line(&line).map_err(|error| {
                CliError::unsupported(format!(
                    "failed to re-read trajectory episode {slot}: {error}"
                ))
            })?;
        let JsonlTrajectoryRecord::Episode(episode) = record else {
            return Err(CliError::unsupported(format!(
                "trajectory record for episode {slot} changed type on re-read"
            )));
        };
        self.episode_loads = self.episode_loads.saturating_add(1);
        self.decoded = Some((slot, episode));
        Ok(())
    }

    /// Prepares the frame under the cursor by lazily decoding its episode.
    fn prepare_current(&mut self) -> CliResult<()> {
        let (slot, transition_index) = self.frame_parts(self.cursor);
        let entry = self.episodes[slot];
        self.load_episode(slot)?;
        let episode = &self
            .decoded
            .as_ref()
            .expect("load_episode caches the decoded episode")
            .1;

        let mut episode_return = 0.0_f64;
        let mut scene_source = episode.reset().observation();
        if let Some(target) = transition_index {
            for (index, transition) in episode.transitions().iter().take(target + 1).enumerate() {
                episode_return += *transition.reward();
                if index == target {
                    scene_source = transition
                        .final_observation()
                        .unwrap_or_else(|| transition.observation());
                }
            }
        }

        let scene = scene_from_record(
            &self.env_ids[entry.env_id_index],
            scene_source,
            entry.batch_index,
            slot,
            transition_index,
        )?;
        self.current = Some(CurrentFrame {
            episode_slot: slot,
            batch_index: entry.batch_index,
            env_id_index: entry.env_id_index,
            transition_index,
            transition_count: entry.transition_count,
            scene,
            episode_return,
        });
        Ok(())
    }

    fn advance(&mut self) -> CliResult<()> {
        self.cursor = (self.cursor + 1) % self.total_frames;
        self.prepare_current()
    }

    fn on_action(&mut self, action: RunnerAction) -> CliResult<()> {
        match action {
            RunnerAction::FocusNext => return self.advance(),
            RunnerAction::FocusPrevious => {
                self.cursor = if self.cursor == 0 {
                    self.total_frames - 1
                } else {
                    self.cursor - 1
                };
            }
            RunnerAction::FocusFirst => self.cursor = 0,
            RunnerAction::FocusLast => self.cursor = self.total_frames - 1,
            RunnerAction::Quit
            | RunnerAction::TogglePause
            | RunnerAction::StepOnce
            | RunnerAction::ToggleZoom
            | RunnerAction::IncreaseCount
            | RunnerAction::DecreaseCount
            | RunnerAction::Faster
            | RunnerAction::Slower
            | RunnerAction::ToggleHelp
            | RunnerAction::Resize => return Ok(()),
        }
        self.prepare_current()
    }

    fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        clear_area(area, buffer);
        if area.is_empty() {
            return;
        }
        let Some(frame) = self.current.as_ref() else {
            return;
        };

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
                self.cursor + 1,
                self.total_frames,
                frame.batch_index,
                frame.episode_slot + 1,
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
                    self.env_ids[frame.env_id_index], frame.episode_return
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

enum BoundedLineRead {
    Eof,
    Complete,
    TooLong,
}

fn read_bounded_line<B: BufRead>(
    reader: &mut B,
    line: &mut Vec<u8>,
    limit: usize,
) -> std::io::Result<BoundedLineRead> {
    line.clear();
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return Ok(if line.is_empty() {
                BoundedLineRead::Eof
            } else {
                BoundedLineRead::Complete
            });
        }

        let newline = available.iter().position(|byte| *byte == b'\n');
        let content_len = newline.unwrap_or(available.len());
        if content_len > limit.saturating_sub(line.len()) {
            return Ok(BoundedLineRead::TooLong);
        }
        line.extend_from_slice(&available[..content_len]);
        reader.consume(content_len + usize::from(newline.is_some()));
        if newline.is_some() {
            return Ok(BoundedLineRead::Complete);
        }
    }
}

impl MetricsWatch {
    fn from_reader<B>(mut reader: B) -> CliResult<Self>
    where
        B: BufRead,
    {
        let mut series = BTreeMap::<SeriesKey, ScalarSeries>::new();
        let mut line = Vec::new();
        let mut line_number = 0_usize;
        let mut rows = 0_usize;

        loop {
            match read_bounded_line(&mut reader, &mut line, WATCH_JSONL_ROW_BYTE_LIMIT)? {
                BoundedLineRead::Eof => break,
                BoundedLineRead::Complete => {
                    line_number = line_number.saturating_add(1);
                }
                BoundedLineRead::TooLong => {
                    line_number = line_number.saturating_add(1);
                    return Err(CliError::unsupported(format!(
                        "metrics JSONL row at line {line_number} exceeds the \
                         {WATCH_JSONL_ROW_BYTE_LIMIT}-byte ingress limit; nothing was plotted"
                    )));
                }
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let row: OniroMetricRow = serde_json::from_slice(&line).map_err(|error| {
                CliError::unsupported(format!(
                    "failed to deserialize metrics record at line {line_number}: {error}"
                ))
            })?;
            rows = rows.saturating_add(1);

            for (value_key, value) in row.values.0 {
                let key =
                    SeriesKey::from_parts([row.phase.clone(), row.name.clone(), value_key.clone()]);
                if !series.contains_key(&key) && series.len() >= METRIC_SERIES_LIMIT {
                    return Err(CliError::unsupported(format!(
                        "metrics JSONL exceeds the {METRIC_SERIES_LIMIT}-series cardinality limit at line {line_number} (new series {}/{}/{}); nothing was plotted",
                        row.phase, row.name, value_key
                    )));
                }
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

enum WatchApp<S> {
    Trajectory(Box<TrajectoryWatch<S>>),
    Metrics(MetricsWatch),
}

impl<S> TerminalApp for WatchApp<S>
where
    S: BufRead + Seek,
{
    type Error = CliError;

    fn mode(&self) -> RunnerMode {
        RunnerMode::Vector
    }

    fn tile_count(&self) -> usize {
        match self {
            Self::Trajectory(trajectory) => trajectory.total_frames,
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
            trajectory.advance()?;
        }
        Ok(())
    }

    fn on_action(&mut self, action: RunnerAction, _state: &RunnerState) -> Result<(), Self::Error> {
        if let Self::Trajectory(trajectory) = self {
            trajectory.on_action(action)?;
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
        WatchFormat::Trajectory => {
            WatchApp::Trajectory(Box::new(TrajectoryWatch::from_reader(reader)?))
        }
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
    let mut line = Vec::new();
    let mut line_number = 0_usize;
    loop {
        match read_bounded_line(&mut reader, &mut line, WATCH_JSONL_ROW_BYTE_LIMIT)? {
            BoundedLineRead::Eof => {
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line 1 (EOF): input contains no nonblank record; {FORMAT_GUIDANCE}"
                )));
            }
            BoundedLineRead::Complete => {
                line_number = line_number.saturating_add(1);
            }
            BoundedLineRead::TooLong => {
                line_number = line_number.saturating_add(1);
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line {line_number}: record exceeds the \
                     {WATCH_JSONL_ROW_BYTE_LIMIT}-byte automatic-detection limit; {FORMAT_GUIDANCE}"
                )));
            }
        }
        let line = std::str::from_utf8(&line).map_err(|error| {
            CliError::unsupported(format!(
                "cannot detect watch format at line {line_number}: record is not UTF-8: \
                 {error}; {FORMAT_GUIDANCE}"
            ))
        })?;
        if !line.trim().is_empty() {
            return classify_json_record(line, line_number);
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
    const NON_NUMERIC_OBSERVATION_FIXTURE: &str =
        include_str!("../tests/fixtures/watch_non_numeric_observation.jsonl");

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
    fn watch_detection_rejects_an_oversized_first_record_before_classification() {
        let path = temp_path("watch-oversized-detection", "jsonl");
        let oversized_name = "x".repeat(WATCH_JSONL_ROW_BYTE_LIMIT);
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"{oversized_name}\",\"values\":{{\"v\":1.0}}}}\n"
        );
        std::fs::write(&path, input).unwrap();

        let result = detect_format(&path);
        std::fs::remove_file(path).unwrap();
        let error = result.expect_err("automatic detection must bound its first-record buffer");
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(error.to_string().contains("1048576-byte"), "{error}");
        assert!(error.to_string().contains(FORMAT_GUIDANCE), "{error}");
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
        assert_eq!(trajectory.total_frames, 4);
        assert_eq!(
            trajectory.env_ids,
            vec![
                "rs/classic_control/cart_pole".to_string(),
                "rs/classic_control/mountain_car".to_string()
            ]
        );
        assert_eq!(trajectory.episodes[1].env_id_index, 1);

        assert_eq!(trajectory.cursor, 0);
        let frame = trajectory.current.as_ref().unwrap();
        assert_eq!(frame.transition_index, None);
        assert_eq!(frame.batch_index, 0);

        trajectory.advance().unwrap();
        assert_eq!(trajectory.cursor, 1);
        trajectory.advance().unwrap();
        trajectory.advance().unwrap();
        let frame = trajectory.current.as_ref().unwrap();
        assert_eq!(frame.episode_slot, 1);
        assert_eq!(frame.transition_index, Some(0));
        assert_eq!(frame.episode_return, -1.0);
    }

    #[test]
    fn watch_trajectory_indexes_lazily_and_caches_one_decoded_episode() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap();

        assert_eq!(
            trajectory.episode_loads, 1,
            "construction decodes only the first frame's episode"
        );
        assert!(trajectory
            .decoded
            .as_ref()
            .is_some_and(|(slot, _)| *slot == 0));

        trajectory.advance().unwrap();
        assert_eq!(
            trajectory.episode_loads, 1,
            "frames within the cached episode must not re-decode"
        );

        trajectory.advance().unwrap();
        assert_eq!(
            trajectory.episode_loads, 2,
            "crossing episodes decodes once"
        );
        assert!(
            trajectory
                .decoded
                .as_ref()
                .is_some_and(|(slot, _)| *slot == 1),
            "at most one decoded episode stays cached"
        );

        trajectory.advance().unwrap();
        assert_eq!(trajectory.episode_loads, 2);

        trajectory.advance().unwrap();
        assert_eq!(
            trajectory.episode_loads, 3,
            "wrapping back to the first episode re-decodes it"
        );
    }

    #[test]
    fn watch_trajectory_cursor_owns_timed_replay_and_focus_actions_with_wrap() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        ));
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
    fn watch_trajectory_rejects_shape_discontinuity_at_ingress_with_line_context() {
        let error = match TrajectoryWatch::from_reader(Cursor::new(WRONG_OBSERVATION_SHAPE_FIXTURE))
        {
            Ok(_) => panic!("wrong observation shape must be rejected"),
            Err(error) => error,
        };
        let error = error.to_string();

        assert!(
            error.contains("failed to read trajectory JSONL"),
            "must fail at format ingress: {error}"
        );
        assert!(error.contains("line 2"), "missing line context: {error}");
        assert!(
            error.contains("observation shape"),
            "missing shape diagnosis: {error}"
        );
    }

    #[test]
    fn watch_trajectory_rejects_non_numeric_values_with_transition_context() {
        let error = match TrajectoryWatch::from_reader(Cursor::new(NON_NUMERIC_OBSERVATION_FIXTURE))
        {
            Ok(_) => panic!("non-numeric observation values must be rejected"),
            Err(error) => error,
        };
        let error = error.to_string();

        assert!(
            error.contains("batch 0 episode 0 transition 0"),
            "missing transition context: {error}"
        );
        assert!(
            error.contains("observation value 2 is not numeric"),
            "missing value diagnosis: {error}"
        );
    }

    #[test]
    fn watch_rendering_clips_tiny_areas_and_clears_reused_buffers() {
        let mut app = WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap(),
        ));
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
    fn watch_metrics_rejects_series_cardinality_above_the_limit_before_allocation() {
        let mut at_limit = String::new();
        for index in 0..METRIC_SERIES_LIMIT {
            at_limit.push_str(&format!(
                "{{\"step\":1,\"phase\":\"train\",\"name\":\"metric{index}\",\"values\":{{\"v\":1.0}}}}\n"
            ));
        }
        let metrics = MetricsWatch::from_reader(Cursor::new(at_limit.clone())).unwrap();
        assert_eq!(metrics.series.len(), METRIC_SERIES_LIMIT);

        let mut above_limit = at_limit;
        above_limit.push_str(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"overflow\",\"values\":{\"v\":1.0}}\n",
        );
        let error = MetricsWatch::from_reader(Cursor::new(above_limit)).unwrap_err();
        assert!(error.to_string().contains("cardinality limit"), "{error}");
        assert!(
            error
                .to_string()
                .contains(&format!("line {}", METRIC_SERIES_LIMIT + 1)),
            "{error}"
        );
        assert!(error.to_string().contains("train/overflow/v"), "{error}");
    }

    #[test]
    fn watch_metrics_rejects_rows_above_the_one_mibibyte_ingress_limit() {
        let oversized_name = "x".repeat(1024 * 1024);
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"{oversized_name}\",\"values\":{{\"v\":1.0}}}}\n"
        );

        let error = MetricsWatch::from_reader(Cursor::new(input)).unwrap_err();
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(error.to_string().contains("1048576-byte"), "{error}");
    }

    #[test]
    fn watch_metrics_rejects_one_oversized_values_map_before_materializing_it() {
        let mut values = String::new();
        for index in 0..=METRIC_SERIES_LIMIT {
            if index != 0 {
                values.push(',');
            }
            values.push_str(&format!("\"v{index}\":1.0"));
        }
        let input = format!(
            "{{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{{{values}}}}}\n"
        );

        let error = MetricsWatch::from_reader(Cursor::new(input)).unwrap_err();
        assert!(error.to_string().contains("line 1"), "{error}");
        assert!(
            error
                .to_string()
                .contains("values map exceeds the 256-entry allocation limit"),
            "{error}"
        );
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

    fn trajectory_cursor<S>(app: &WatchApp<S>) -> usize {
        match app {
            WatchApp::Trajectory(trajectory) => trajectory.cursor,
            WatchApp::Metrics(_) => panic!("expected trajectory watch app"),
        }
    }
}
