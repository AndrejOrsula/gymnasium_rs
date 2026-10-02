//! Offline TUI playback of recorded trajectory/metrics JSONL and Arrow summaries.
//!
//! `watch` is deliberately **completed-file and offline**: it lazily indexes a completed file,
//! decodes at most one episode on demand, and has **no follow/live-file mode** — it never tails
//! a file that a trainer is still appending to. A streaming follow mode is deliberately out of
//! scope until a real consumer needs it. Unsupported inputs fail with explicit errors (format
//! guidance, bounded-row/series rejections below), never by silently degrading.
//!
//! Every watch path has a finite admission budget. Trajectory playback forwards the configured
//! structural limits to `JsonlTrajectoryReader`; a physical preflight narrows row admission when
//! the cache budget is smaller than the row budget, and each decoded episode is checked against a
//! deterministic serialized-byte accounting. That accounting is a logical payload bound, not a
//! claim about total process memory; temporary deserialization staging remains bounded by the
//! physical row limit. Arrow summaries forward the same budget to the bounded core Arrow reader.
//! Metrics and automatic format detection use the same physical row and total-byte limits plus
//! bounded JSON structure, strings, series, and points. The explicit `--format` override changes
//! schema selection only; it does not disable limits.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufRead, BufReader, Read, Seek, SeekFrom, Write},
    path::Path,
    time::Duration,
};

use gymnasium::{
    DatasetLimits, Episode, JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord,
    Scene, TensorRecord,
};
use gymnasium_tui::{
    PushOutcome, ScalarSeries, SceneWidget, SeriesKey, TrendChart,
    rendering::{Buffer, Rect, Widget},
    runner::{
        RunnerAction, RunnerConfig, RunnerMode, RunnerState, TerminalApp, run_stdout,
        validate_stdout_terminal,
    },
};
use serde_json::Value;

use crate::{CliError, CliResult, WatchFormat, WatchRequest, formatting::escape_terminal_text};

const FORMAT_GUIDANCE: &str = "use --format trajectory|metrics|arrow to select it explicitly";
const REPLAY_INTERVAL: Duration = Duration::from_millis(250);
const METRIC_REDRAW_INTERVAL: Duration = Duration::from_secs(1);
/// Default upper bound on distinct metric series (phase/name/value-key triples).
#[cfg(test)]
const METRIC_SERIES_LIMIT: usize = crate::DEFAULT_WATCH_METRIC_SERIES;
/// Default upper bound on one physical JSONL row read by automatic detection or the metrics
/// parser. Cardinality alone cannot bound memory when labels are attacker-controlled strings.
#[cfg(test)]
const WATCH_JSONL_ROW_BYTE_LIMIT: usize = crate::DEFAULT_WATCH_RECORD_BYTES;

#[derive(Clone, Copy, Debug)]
#[allow(clippy::struct_field_names)]
struct MetricsLimits {
    max_record_bytes: usize,
    max_total_bytes: u64,
    max_records: usize,
    max_series: usize,
    max_values_per_row: usize,
    max_points_per_series: usize,
    max_total_points: usize,
    max_json_depth: usize,
    max_json_elements: usize,
    max_string_bytes: usize,
}

#[derive(Clone, Copy, Debug)]
struct WatchLimits {
    trajectory: DatasetLimits,
    metrics: MetricsLimits,
    max_cache_bytes: usize,
    max_indexed_frames: usize,
    max_total_bytes: u64,
}

impl WatchLimits {
    fn from_args(args: &crate::WatchLimitArgs) -> Self {
        let trajectory = DatasetLimits::default()
            .with_max_record_bytes(args.max_record_bytes)
            .with_max_total_bytes(args.max_total_bytes)
            .with_max_records(args.max_records)
            .with_max_batches(args.max_batches)
            .with_max_rows(args.max_rows)
            .with_max_episodes(args.max_episodes)
            .with_max_transitions_per_episode(args.max_transitions_per_episode)
            .with_max_json_depth(args.max_json_depth)
            .with_max_json_elements(args.max_json_elements)
            .with_max_tensor_elements(args.max_tensor_elements)
            .with_max_string_bytes(args.max_string_bytes);
        Self {
            trajectory,
            metrics: MetricsLimits {
                max_record_bytes: args.max_record_bytes,
                max_total_bytes: args.max_total_bytes,
                max_records: args.max_records,
                max_series: args.max_series,
                max_values_per_row: args.max_values_per_row,
                max_points_per_series: args.max_points_per_series,
                max_total_points: args.max_total_points,
                max_json_depth: args.max_json_depth,
                max_json_elements: args.max_json_elements,
                max_string_bytes: args.max_string_bytes,
            },
            max_cache_bytes: args.max_cache_bytes,
            max_indexed_frames: args.max_indexed_frames,
            max_total_bytes: args.max_total_bytes,
        }
    }
}

impl Default for WatchLimits {
    fn default() -> Self {
        Self::from_args(&crate::WatchLimitArgs::default())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WatchLimit {
    CacheBytes,
    IndexedEpisodes,
    IndexedFrames,
    MetricRecords,
    MetricPointsPerSeries,
    MetricTotalPoints,
    MetricJsonDepth,
    MetricJsonElements,
    MetricStringBytes,
    TotalBytes,
}

impl std::fmt::Display for WatchLimit {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::CacheBytes => "cache bytes",
            Self::IndexedEpisodes => "indexed episode count",
            Self::IndexedFrames => "indexed frame count",
            Self::MetricRecords => "metrics record count",
            Self::MetricPointsPerSeries => "metrics points per series",
            Self::MetricTotalPoints => "metrics total point count",
            Self::MetricJsonDepth => "metrics JSON depth",
            Self::MetricJsonElements => "metrics JSON element count",
            Self::MetricStringBytes => "metrics JSON string bytes",
            Self::TotalBytes => "total bytes",
        })
    }
}

fn watch_limit_error(
    resource: WatchLimit,
    limit: usize,
    observed: usize,
    line_number: Option<usize>,
) -> CliError {
    let location = line_number.map_or_else(String::new, |line| format!(" at line {line}"));
    CliError::unsupported(format!(
        "watch {resource} limit exceeded: observed {observed}, limit {limit}{location}"
    ))
}

fn total_bytes_error(limit: u64, observed: u64) -> CliError {
    CliError::unsupported(format!(
        "watch {} limit exceeded: observed {observed}, limit {limit}",
        WatchLimit::TotalBytes
    ))
}

#[derive(Debug, serde::Deserialize)]
struct OniroMetricRow {
    step: u64,
    phase: String,
    name: String,
    values: BoundedMetricValues,
}

#[derive(Debug, serde::Deserialize)]
#[serde(transparent)]
struct BoundedMetricValues(BTreeMap<String, f64>);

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

/// Returns the physical row budget after admitting the remaining input budget.
///
/// The boolean identifies a total-byte admission, so callers can preserve the
/// stable resource name when a row exceeds both budgets. The reader receives
/// the smaller bound and therefore never copies the byte that proves the
/// total-byte rejection into its staging buffer.
fn line_limit_with_total(row_limit: usize, total_remaining: u64) -> (usize, bool) {
    let row_limit_u64 = u64::try_from(row_limit).unwrap_or(u64::MAX);
    let total_limited = total_remaining < row_limit_u64;
    let total_limit = usize::try_from(total_remaining).unwrap_or(usize::MAX);
    (row_limit.min(total_limit), total_limited)
}

/// Preflights physical trajectory rows when the cache budget is narrower than
/// the JSONL reader's row budget. This keeps an oversized episode from reaching
/// typed deserialization. The conservative all-record admission also covers
/// metadata rows, whose bytes are part of the same trajectory input.
fn preflight_trajectory_physical_lines<S>(source: &mut S, limits: WatchLimits) -> CliResult<()>
where
    S: BufRead + Seek,
{
    if limits.max_cache_bytes >= limits.trajectory.max_record_bytes() {
        return Ok(());
    }

    let start = source.stream_position().map_err(|error| {
        CliError::unsupported(format!(
            "failed to position trajectory JSONL for physical preflight: {error}"
        ))
    })?;
    let mut line = Vec::new();
    let mut line_number = 0_usize;
    let mut total_bytes = 0_u64;
    loop {
        let total_remaining = limits.max_total_bytes.saturating_sub(total_bytes);
        let (line_limit, total_limited) =
            line_limit_with_total(limits.max_cache_bytes, total_remaining);
        match read_bounded_line(source, &mut line, line_limit)? {
            BoundedLineRead::Eof => break,
            BoundedLineRead::Complete { byte_len } => {
                line_number = line_number.saturating_add(1);
                total_bytes = total_bytes
                    .checked_add(u64::try_from(byte_len).unwrap_or(u64::MAX))
                    .ok_or_else(|| total_bytes_error(limits.max_total_bytes, u64::MAX))?;
                if total_bytes > limits.max_total_bytes {
                    return Err(total_bytes_error(limits.max_total_bytes, total_bytes));
                }
            }
            BoundedLineRead::TooLong { observed } => {
                line_number = line_number.saturating_add(1);
                if total_limited {
                    let observed_total =
                        total_bytes.saturating_add(u64::try_from(observed).unwrap_or(u64::MAX));
                    return Err(total_bytes_error(limits.max_total_bytes, observed_total));
                }
                return Err(watch_limit_error(
                    WatchLimit::CacheBytes,
                    limits.max_cache_bytes,
                    observed,
                    Some(line_number),
                ));
            }
        }
    }

    source.seek(SeekFrom::Start(start)).map_err(|error| {
        CliError::unsupported(format!(
            "failed to rewind trajectory JSONL after physical preflight: {error}"
        ))
    })?;
    Ok(())
}

/// Counts the deterministic JSON representation without allocating a second
/// serialized episode-sized buffer. This is a logical retained-payload metric,
/// not an estimate of allocator or process memory.
struct LogicalByteCounter {
    bytes: usize,
}

impl Write for LogicalByteCounter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.bytes = self.bytes.saturating_add(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn decoded_episode_logical_bytes(episode: &Episode<Value, Value, f64>) -> CliResult<usize> {
    let mut counter = LogicalByteCounter { bytes: 0 };
    serde_json::to_writer(&mut counter, episode).map_err(|error| {
        CliError::unsupported(format!(
            "failed to measure decoded trajectory episode logical bytes: {error}"
        ))
    })?;
    Ok(counter.bytes)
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

/// The one decoded episode of a [`TrajectoryWatch`], keyed by its episode slot.
struct DecodedEpisode {
    slot: usize,
    episode: Episode<Value, Value, f64>,
    /// `returns[i]` is the return through transition `i`, summed left to right from `0.0` as
    /// ingress sums it, so each frame reads its return instead of re-summing the episode.
    returns: Vec<f64>,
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
    limits: WatchLimits,
    env_ids: Vec<String>,
    episodes: Vec<EpisodeIndexEntry>,
    total_frames: usize,
    episode_returns: ScalarSeries,
    episode_count: usize,
    cursor: usize,
    /// At most one decoded episode.
    decoded: Option<DecodedEpisode>,
    /// Deterministic memory proxy: number of on-demand episode decodes.
    episode_loads: usize,
    current: Option<CurrentFrame>,
}

impl<S> TrajectoryWatch<S>
where
    S: BufRead + Seek,
{
    #[cfg(test)]
    fn from_reader(source: S) -> CliResult<Self> {
        Self::from_reader_with_limits(source, WatchLimits::default())
    }

    fn from_reader_with_limits(mut source: S, limits: WatchLimits) -> CliResult<Self> {
        preflight_trajectory_physical_lines(&mut source, limits)?;
        let mut reader = JsonlTrajectoryReader::new_with_limits(source, limits.trajectory);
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
                    let logical_bytes = decoded_episode_logical_bytes(&episode)?;
                    if logical_bytes > limits.max_cache_bytes {
                        return Err(watch_limit_error(
                            WatchLimit::CacheBytes,
                            limits.max_cache_bytes,
                            logical_bytes,
                            Some(location.line_number()),
                        ));
                    }
                    let env_id_index = env_ids.len().checked_sub(1).ok_or_else(|| {
                        CliError::unsupported(
                            "trajectory episode appeared before metadata".to_string(),
                        )
                    })?;
                    let batch_index = env_id_index;
                    let env_id = &env_ids[env_id_index];
                    let episode_index = episodes.len();
                    if episode_index >= limits.trajectory.max_episodes() {
                        return Err(watch_limit_error(
                            WatchLimit::IndexedEpisodes,
                            limits.trajectory.max_episodes(),
                            episode_index.saturating_add(1),
                            Some(location.line_number()),
                        ));
                    }
                    let transition_count = episode.transitions().len();
                    let frame_count = transition_count.checked_add(1).ok_or_else(|| {
                        watch_limit_error(
                            WatchLimit::IndexedFrames,
                            limits.max_indexed_frames,
                            usize::MAX,
                            Some(location.line_number()),
                        )
                    })?;
                    let next_total_frames =
                        total_frames.checked_add(frame_count).ok_or_else(|| {
                            watch_limit_error(
                                WatchLimit::IndexedFrames,
                                limits.max_indexed_frames,
                                usize::MAX,
                                Some(location.line_number()),
                            )
                        })?;
                    if next_total_frames > limits.max_indexed_frames {
                        return Err(watch_limit_error(
                            WatchLimit::IndexedFrames,
                            limits.max_indexed_frames,
                            next_total_frames,
                            Some(location.line_number()),
                        ));
                    }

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

                    episodes.push(EpisodeIndexEntry {
                        batch_index,
                        env_id_index,
                        location,
                        transition_count,
                        frame_start: total_frames,
                    });
                    total_frames = next_total_frames;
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
            limits,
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
            .is_some_and(|decoded| decoded.slot == slot)
        {
            return Ok(());
        }

        let location = self.episodes[slot].location;
        if location.byte_len() > self.limits.max_cache_bytes {
            return Err(watch_limit_error(
                WatchLimit::CacheBytes,
                self.limits.max_cache_bytes,
                location.byte_len(),
                Some(location.line_number()),
            ));
        }
        // Drop the prior episode before reading the next one. This keeps the active cache at one
        // decoded episode even during a cross-episode seek; a failed re-read leaves no stale cache.
        self.decoded = None;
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
        let record = JsonlTrajectoryRecord::<Value, Value, f64>::parse_line_with_limits(
            &line,
            self.limits.trajectory,
        )
        .map_err(|error| {
            CliError::unsupported(format!(
                "failed to re-read trajectory episode {slot}: {error}"
            ))
        })?;
        let JsonlTrajectoryRecord::Episode(episode) = record else {
            return Err(CliError::unsupported(format!(
                "trajectory record for episode {slot} changed type on re-read"
            )));
        };
        let logical_bytes = decoded_episode_logical_bytes(&episode)?;
        if logical_bytes > self.limits.max_cache_bytes {
            return Err(watch_limit_error(
                WatchLimit::CacheBytes,
                self.limits.max_cache_bytes,
                logical_bytes,
                Some(location.line_number()),
            ));
        }
        // Do not retain the physical staging copy alongside the decoded cache.
        drop(line);
        self.episode_loads = self.episode_loads.saturating_add(1);
        let returns = episode
            .transitions()
            .iter()
            .scan(0.0_f64, |episode_return, transition| {
                *episode_return += *transition.reward();
                Some(*episode_return)
            })
            .collect();
        self.decoded = Some(DecodedEpisode {
            slot,
            episode,
            returns,
        });
        Ok(())
    }

    /// Prepares the frame under the cursor by lazily decoding its episode.
    fn prepare_current(&mut self) -> CliResult<()> {
        let (slot, transition_index) = self.frame_parts(self.cursor);
        let entry = self.episodes[slot];
        self.load_episode(slot)?;
        let decoded = self
            .decoded
            .as_ref()
            .expect("load_episode caches the decoded episode");

        let mut episode_return = 0.0_f64;
        let mut scene_source = decoded.episode.reset().observation();
        if let Some(target) = transition_index {
            // A re-read episode shorter than its index entry keeps the reset scene and its whole
            // return.
            if let Some(transition) = decoded.episode.transitions().get(target) {
                scene_source = transition
                    .final_observation()
                    .unwrap_or_else(|| transition.observation());
            }
            episode_return = decoded
                .returns
                .get(target)
                .or_else(|| decoded.returns.last())
                .copied()
                .unwrap_or(0.0);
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
        self.cursor = self.cursor.saturating_add(1) % self.total_frames;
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
            |index| {
                format!(
                    "transition {}/{}",
                    index.saturating_add(1),
                    frame.transition_count
                )
            },
        );
        write_line(
            buffer,
            area,
            0,
            &format!(
                "trajectory {} frame {}/{} batch={} episode={}/{} {position}",
                if state.is_paused() { "scrub" } else { "replay" },
                self.cursor.saturating_add(1),
                self.total_frames,
                frame.batch_index,
                frame.episode_slot.saturating_add(1),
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
    Complete { byte_len: usize },
    TooLong { observed: usize },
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
                BoundedLineRead::Complete {
                    byte_len: line.len(),
                }
            });
        }

        let newline = available.iter().position(|byte| *byte == b'\n');
        let content_len = newline.unwrap_or(available.len());
        let physical_len = content_len
            .checked_add(usize::from(newline.is_some()))
            .ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "JSONL row length overflow")
            })?;
        if physical_len > limit.saturating_sub(line.len()) {
            return Ok(BoundedLineRead::TooLong {
                observed: line.len().saturating_add(physical_len),
            });
        }
        line.extend_from_slice(&available[..content_len]);
        reader.consume(physical_len);
        if newline.is_some() {
            let byte_len = line.len().checked_add(1).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "JSONL row length overflow")
            })?;
            return Ok(BoundedLineRead::Complete { byte_len });
        }
    }
}

impl MetricsWatch {
    #[cfg(test)]
    fn from_reader<B>(reader: B) -> CliResult<Self>
    where
        B: BufRead,
    {
        Self::from_reader_with_limits(reader, WatchLimits::default().metrics)
    }

    fn from_reader_with_limits<B>(mut reader: B, limits: MetricsLimits) -> CliResult<Self>
    where
        B: BufRead,
    {
        let mut series = BTreeMap::<SeriesKey, ScalarSeries>::new();
        let mut series_points = BTreeMap::<SeriesKey, usize>::new();
        let mut line = Vec::new();
        let mut line_number = 0_usize;
        let mut rows = 0_usize;
        let mut total_bytes = 0_u64;
        let mut total_points = 0_usize;

        loop {
            let total_remaining = limits.max_total_bytes.saturating_sub(total_bytes);
            let (line_limit, total_limited) =
                line_limit_with_total(limits.max_record_bytes, total_remaining);
            let byte_len = match read_bounded_line(&mut reader, &mut line, line_limit)? {
                BoundedLineRead::Eof => break,
                BoundedLineRead::Complete { byte_len } => {
                    line_number = line_number.saturating_add(1);
                    byte_len
                }
                BoundedLineRead::TooLong { observed } => {
                    line_number = line_number.saturating_add(1);
                    if total_limited {
                        let observed_total =
                            total_bytes.saturating_add(u64::try_from(observed).unwrap_or(u64::MAX));
                        return Err(total_bytes_error(limits.max_total_bytes, observed_total));
                    }
                    return Err(CliError::unsupported(format!(
                        "metrics JSONL row at line {line_number} exceeds the \
                         {}-byte ingress limit (observed {observed}); nothing was plotted",
                        limits.max_record_bytes
                    )));
                }
            };
            total_bytes = total_bytes
                .checked_add(u64::try_from(byte_len).unwrap_or(u64::MAX))
                .ok_or_else(|| total_bytes_error(limits.max_total_bytes, u64::MAX))?;
            if total_bytes > limits.max_total_bytes {
                return Err(total_bytes_error(limits.max_total_bytes, total_bytes));
            }
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            if rows >= limits.max_records {
                return Err(watch_limit_error(
                    WatchLimit::MetricRecords,
                    limits.max_records,
                    rows.saturating_add(1),
                    Some(line_number),
                ));
            }
            scan_metrics_json(&line, &limits, line_number)?;
            let row: OniroMetricRow = serde_json::from_slice(&line).map_err(|error| {
                CliError::unsupported(format!(
                    "failed to deserialize metrics record at line {line_number}: {error}"
                ))
            })?;
            rows = rows.saturating_add(1);

            for (value_key, value) in row.values.0 {
                for (field, field_value) in [
                    ("phase", row.phase.as_str()),
                    ("name", row.name.as_str()),
                    ("value key", value_key.as_str()),
                ] {
                    if field_value.len() > limits.max_string_bytes {
                        return Err(CliError::unsupported(format!(
                            "metrics {field} at line {line_number} exceeds the {}-byte string limit (observed {}); nothing was plotted",
                            limits.max_string_bytes,
                            field_value.len(),
                        )));
                    }
                }
                let key =
                    SeriesKey::from_parts([row.phase.clone(), row.name.clone(), value_key.clone()]);
                if !series.contains_key(&key) && series.len() >= limits.max_series {
                    return Err(CliError::unsupported(escape_terminal_text(&format!(
                        "metrics JSONL exceeds the {}-series cardinality limit at line {line_number} (new series {}/{}/{}); nothing was plotted",
                        limits.max_series, row.phase, row.name, value_key
                    ))));
                }
                let points = series_points.get(&key).copied().unwrap_or(0);
                if points >= limits.max_points_per_series {
                    return Err(watch_limit_error(
                        WatchLimit::MetricPointsPerSeries,
                        limits.max_points_per_series,
                        points.saturating_add(1),
                        Some(line_number),
                    ));
                }
                if total_points >= limits.max_total_points {
                    return Err(watch_limit_error(
                        WatchLimit::MetricTotalPoints,
                        limits.max_total_points,
                        total_points.saturating_add(1),
                        Some(line_number),
                    ));
                }
                // Chart legends render labels directly, so sanitize before
                // retaining this untrusted metadata in the series. The label is
                // built inside the closure because only a newly inserted series
                // consumes it.
                let scalar = series.entry(key.clone()).or_insert_with(|| {
                    let label =
                        escape_terminal_text(&format!("{}/{}/{}", row.phase, row.name, value_key));
                    ScalarSeries::new(key.clone(), label)
                });
                let outcome = scalar.push(row.step, value);
                if outcome != PushOutcome::Accepted {
                    return Err(CliError::unsupported(escape_terminal_text(&format!(
                        "invalid metrics sample at line {line_number} for {}/{}/{}: {outcome:?}",
                        row.phase, row.name, value_key
                    ))));
                }
                series_points.insert(key, points.saturating_add(1));
                total_points = total_points.saturating_add(1);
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

/// Performs a non-materializing structural pass over one metrics record. The final typed
/// deserializer still owns schema validation; this pass exists to keep unknown fields and deeply
/// nested malformed values from reaching an unbounded recursive parser.
fn scan_metrics_json(line: &[u8], limits: &MetricsLimits, line_number: usize) -> CliResult<()> {
    let mut scanner = MetricsJsonScanner {
        bytes: line,
        position: 0,
        elements: 0,
        limits,
        line_number,
    };
    scanner.skip_whitespace();
    scanner.value(0, false)?;
    scanner.skip_whitespace();
    if scanner.position != scanner.bytes.len() {
        return Err(CliError::unsupported(format!(
            "failed to scan metrics record at line {line_number}: trailing JSON data"
        )));
    }
    Ok(())
}

struct MetricsJsonScanner<'a> {
    bytes: &'a [u8],
    position: usize,
    elements: usize,
    limits: &'a MetricsLimits,
    line_number: usize,
}

impl MetricsJsonScanner<'_> {
    fn value(&mut self, parent_depth: usize, values_map: bool) -> CliResult<()> {
        self.skip_whitespace();
        let Some(byte) = self.bytes.get(self.position).copied() else {
            return self.invalid("unexpected end of input");
        };
        match byte {
            b'{' => {
                let depth = parent_depth.checked_add(1).ok_or_else(|| {
                    watch_limit_error(
                        WatchLimit::MetricJsonDepth,
                        self.limits.max_json_depth,
                        usize::MAX,
                        Some(self.line_number),
                    )
                })?;
                self.object(depth, values_map)
            }
            b'[' => {
                let depth = parent_depth.checked_add(1).ok_or_else(|| {
                    watch_limit_error(
                        WatchLimit::MetricJsonDepth,
                        self.limits.max_json_depth,
                        usize::MAX,
                        Some(self.line_number),
                    )
                })?;
                self.array(depth)
            }
            b'"' => self.string().map(|_| ()),
            b't' => self.literal(b"true"),
            b'f' => self.literal(b"false"),
            b'n' => self.literal(b"null"),
            b'-' | b'0'..=b'9' => self.number(),
            _ => self.invalid("unexpected JSON value"),
        }
    }

    fn object(&mut self, depth: usize, values_map: bool) -> CliResult<()> {
        self.check_depth(depth)?;
        self.position = self.position.saturating_add(1);
        self.skip_whitespace();
        if self.consume_if(b'}') {
            return Ok(());
        }

        let mut values = 0_usize;
        loop {
            self.skip_whitespace();
            if self.bytes.get(self.position) != Some(&b'"') {
                return self.invalid("object member key must be a string");
            }
            let key = self.string()?;
            self.bump_elements()?;
            if values_map {
                values = values.saturating_add(1);
                if values > self.limits.max_values_per_row {
                    return Err(CliError::unsupported(format!(
                        "metrics values map exceeds the {}-entry allocation limit at line {}; nothing was plotted",
                        self.limits.max_values_per_row, self.line_number
                    )));
                }
            }
            self.skip_whitespace();
            if !self.consume_if(b':') {
                return self.invalid("object member is missing a colon");
            }
            self.value(depth, depth == 1 && key == "values")?;
            self.skip_whitespace();
            if self.consume_if(b'}') {
                return Ok(());
            }
            if !self.consume_if(b',') {
                return self.invalid("object member is missing a comma");
            }
        }
    }

    fn array(&mut self, depth: usize) -> CliResult<()> {
        self.check_depth(depth)?;
        self.position = self.position.saturating_add(1);
        self.skip_whitespace();
        if self.consume_if(b']') {
            return Ok(());
        }
        loop {
            self.bump_elements()?;
            self.value(depth, false)?;
            self.skip_whitespace();
            if self.consume_if(b']') {
                return Ok(());
            }
            if !self.consume_if(b',') {
                return self.invalid("array value is missing a comma");
            }
        }
    }

    fn string(&mut self) -> CliResult<String> {
        let start = self.position;
        self.position = self.position.saturating_add(1);
        while let Some(byte) = self.bytes.get(self.position).copied() {
            match byte {
                b'"' => {
                    self.position = self.position.saturating_add(1);
                    let value = serde_json::from_slice::<String>(&self.bytes[start..self.position])
                        .map_err(|error| {
                            CliError::unsupported(format!(
                                "failed to scan metrics string at line {}: {error}",
                                self.line_number
                            ))
                        })?;
                    if value.len() > self.limits.max_string_bytes {
                        return Err(watch_limit_error(
                            WatchLimit::MetricStringBytes,
                            self.limits.max_string_bytes,
                            value.len(),
                            Some(self.line_number),
                        ));
                    }
                    return Ok(value);
                }
                b'\\' => {
                    self.position = self.position.saturating_add(1);
                    match self.bytes.get(self.position).copied() {
                        Some(b'u') => {
                            let end = self.position.saturating_add(5);
                            if end > self.bytes.len() {
                                return self.invalid("incomplete unicode string escape");
                            }
                            self.position = end;
                        }
                        Some(_) => {
                            self.position = self.position.saturating_add(1);
                        }
                        None => return self.invalid("unterminated string escape"),
                    }
                }
                0..=0x1f => return self.invalid("unescaped control in string"),
                _ => self.position = self.position.saturating_add(1),
            }
        }
        self.invalid("unterminated string")
    }

    fn literal(&mut self, literal: &[u8]) -> CliResult<()> {
        let end = self.position.saturating_add(literal.len());
        if self.bytes.get(self.position..end) == Some(literal) {
            self.position = end;
            Ok(())
        } else {
            self.invalid("invalid JSON literal")
        }
    }

    fn number(&mut self) -> CliResult<()> {
        let start = self.position;
        while let Some(byte) = self.bytes.get(self.position).copied() {
            if matches!(byte, b' ' | b'\t' | b'\r' | b'\n' | b',' | b']' | b'}') {
                break;
            }
            self.position = self.position.saturating_add(1);
        }
        if self.position == start {
            self.invalid("empty JSON number")
        } else {
            Ok(())
        }
    }

    fn check_depth(&self, depth: usize) -> CliResult<()> {
        if depth > self.limits.max_json_depth {
            return Err(watch_limit_error(
                WatchLimit::MetricJsonDepth,
                self.limits.max_json_depth,
                depth,
                Some(self.line_number),
            ));
        }
        Ok(())
    }

    fn bump_elements(&mut self) -> CliResult<()> {
        self.elements = self.elements.checked_add(1).ok_or_else(|| {
            watch_limit_error(
                WatchLimit::MetricJsonElements,
                self.limits.max_json_elements,
                usize::MAX,
                Some(self.line_number),
            )
        })?;
        if self.elements > self.limits.max_json_elements {
            return Err(watch_limit_error(
                WatchLimit::MetricJsonElements,
                self.limits.max_json_elements,
                self.elements,
                Some(self.line_number),
            ));
        }
        Ok(())
    }

    fn skip_whitespace(&mut self) {
        while self
            .bytes
            .get(self.position)
            .is_some_and(|byte| byte.is_ascii_whitespace())
        {
            self.position = self.position.saturating_add(1);
        }
    }

    fn consume_if(&mut self, expected: u8) -> bool {
        if self.bytes.get(self.position) == Some(&expected) {
            self.position = self.position.saturating_add(1);
            true
        } else {
            false
        }
    }

    fn invalid<T>(&self, reason: &str) -> CliResult<T> {
        Err(CliError::unsupported(format!(
            "failed to scan metrics record at line {}: {reason}",
            self.line_number
        )))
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
    let limits = WatchLimits::from_args(&request.limits);
    let format = resolve_format_with_limits(request.path, request.format, limits)?;
    if format == WatchFormat::Arrow {
        return watch_arrow_summary(request.path, limits);
    }

    let file = File::open(request.path)?;
    let reader = BufReader::new(file);
    let mut app = match format {
        WatchFormat::Trajectory => WatchApp::Trajectory(Box::new(
            TrajectoryWatch::from_reader_with_limits(reader, limits)?,
        )),
        WatchFormat::Metrics => WatchApp::Metrics(MetricsWatch::from_reader_with_limits(
            reader,
            limits.metrics,
        )?),
        WatchFormat::Arrow => unreachable!("Arrow returns before constructing a replay app"),
    };

    validate_stdout_terminal().map_err(|error| CliError::unsupported(error.to_string()))?;
    run_stdout(&mut app, RunnerConfig::default())
        .map_err(|error| CliError::unsupported(error.to_string()))
}

#[cfg(feature = "arrow")]
fn watch_arrow_summary(path: &Path, limits: WatchLimits) -> CliResult<()> {
    let summary = gymnasium::summarize_arrow_ipc_with_limits(path, limits.trajectory).map_err(
        |error| {
            CliError::unsupported(escape_terminal_text(&format!(
                "failed to inspect Arrow IPC dataset '{}': {error}; expected gymnasium_rs.arrow_schema=experimental",
                path.display()
            )))
        },
    )?;
    println!("watch mode: Arrow summary-only");
    print!(
        "{}",
        crate::formatting::format_arrow_summary(path, &summary)
    );
    Ok(())
}

#[cfg(not(feature = "arrow"))]
fn watch_arrow_summary(path: &Path, _limits: WatchLimits) -> CliResult<()> {
    crate::dataset::inspect_dataset(path)
}

#[cfg(test)]
fn resolve_format(path: &Path, explicit: Option<WatchFormat>) -> CliResult<WatchFormat> {
    resolve_format_with_limits(path, explicit, WatchLimits::default())
}

fn resolve_format_with_limits(
    path: &Path,
    explicit: Option<WatchFormat>,
    limits: WatchLimits,
) -> CliResult<WatchFormat> {
    explicit.map_or_else(|| detect_format_with_limits(path, limits), Ok)
}

#[cfg(test)]
fn detect_format(path: &Path) -> CliResult<WatchFormat> {
    detect_format_with_limits(path, WatchLimits::default())
}

fn detect_format_with_limits(path: &Path, limits: WatchLimits) -> CliResult<WatchFormat> {
    check_file_total_bytes(path, limits.max_total_bytes)?;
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
        match read_bounded_line(&mut reader, &mut line, limits.metrics.max_record_bytes)? {
            BoundedLineRead::Eof => {
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line 1 (EOF): input contains no nonblank record; {FORMAT_GUIDANCE}"
                )));
            }
            BoundedLineRead::Complete { .. } => {
                line_number = line_number.saturating_add(1);
            }
            BoundedLineRead::TooLong { .. } => {
                line_number = line_number.saturating_add(1);
                return Err(CliError::unsupported(format!(
                    "cannot detect watch format at line {line_number}: record exceeds the \
                     {}-byte automatic-detection limit; {FORMAT_GUIDANCE}",
                    limits.metrics.max_record_bytes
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
            scan_metrics_json(line.as_bytes(), &limits.metrics, line_number)?;
            return classify_json_record(line, line_number);
        }
    }
}

fn check_file_total_bytes(path: &Path, limit: u64) -> CliResult<()> {
    let observed = File::open(path)?.metadata()?.len();
    if observed > limit {
        return Err(total_bytes_error(limit, observed));
    }
    Ok(())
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
    // Only refusals name the frame, so the label is built on the error paths alone.
    let context = || {
        transition_index.map_or_else(
            || format!("batch {batch_index} episode {episode_index} reset"),
            |index| format!("batch {batch_index} episode {episode_index} transition {index}"),
        )
    };
    let expected_len = observation
        .shape()
        .iter()
        .try_fold(1_usize, |size, dimension| size.checked_mul(*dimension))
        .ok_or_else(|| {
            CliError::unsupported(format!(
                "trajectory {} observation shape {:?} overflows usize",
                context(),
                observation.shape()
            ))
        })?;
    if expected_len != observation.values().len() {
        return Err(CliError::unsupported(format!(
            "trajectory {} observation shape {:?} expects {expected_len} values but contains {}",
            context(),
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
                    "trajectory {} observation value {index} is not numeric",
                    context()
                ))
            })?;
            let value = value as f32;
            if !value.is_finite() {
                return Err(CliError::unsupported(format!(
                    "trajectory {} observation value {index} is outside finite f32 range",
                    context()
                )));
            }
            Ok(value)
        })
        .collect::<CliResult<Vec<_>>>()?;

    gymnasium::envs::scene_from_obs(env_id, &values).ok_or_else(|| {
        CliError::unsupported(escape_terminal_text(&format!(
            "trajectory {} cannot reconstruct a supported scene for env ID '{env_id}' from observation shape {:?}",
            context(),
            observation.shape()
        )))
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
    let text = escape_terminal_text(text);
    buffer.set_line(area.x, y, &text.as_str().into(), area.width);
}

#[cfg(test)]
mod tests {
    use super::*;
    use gymnasium_tui::{apply_action, buffer_to_string};
    use std::io::Cursor;

    #[test]
    fn watch_header_preserves_graphemes_and_wide_cell_boundaries() {
        let area = Rect::new(5, 7, 10, 2);
        let mut buffer = Buffer::empty(area);
        write_line(&mut buffer, area, 0, "A中e\u{301}界Z");
        assert_eq!(buffer[(5, 7)].symbol(), "A");
        assert_eq!(buffer[(6, 7)].symbol(), "中");
        assert_eq!(buffer[(7, 7)].symbol(), " ");
        assert_eq!(buffer[(8, 7)].symbol(), "e\u{301}");
        assert_eq!(buffer[(9, 7)].symbol(), "界");
        assert_eq!(buffer[(10, 7)].symbol(), " ");
        assert_eq!(buffer[(11, 7)].symbol(), "Z");
        write_line(&mut buffer, Rect::new(5, 8, 3, 1), 0, "ab界");
        assert_eq!(buffer[(5, 8)].symbol(), "a");
        assert_eq!(buffer[(6, 8)].symbol(), "b");
        assert_eq!(buffer[(7, 8)].symbol(), " ");
        assert_eq!(buffer[(8, 8)].symbol(), " ");
        println!(
            "CAPTURE unicode_header\n{}END_CAPTURE",
            buffer_to_string(&buffer)
        );
    }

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
        assert!(
            trajectory
                .decoded
                .as_ref()
                .is_some_and(|decoded| decoded.slot == 0)
        );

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
                .is_some_and(|decoded| decoded.slot == 1),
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

    /// Each frame's return is bit-identical to summing the episode's rewards from the first
    /// transition through the frame's, in either browsing direction.
    #[test]
    fn watch_trajectory_frame_returns_match_the_left_to_right_reward_sum() {
        // Rewards whose sum depends on the order of addition.
        let rewards = [0.1, 0.2, 0.3, 1e16, 1.0, -1e16, 0.7];
        let transitions = rewards
            .iter()
            .map(|reward| {
                format!(
                    r#"{{"action":{{"shape":[],"values":[0]}},"observation":{{"shape":[4],"values":[0.0,0.0,0.0,0.0]}},"reward":{reward:?},"terminated":false,"truncated":false,"final_observation":null,"info":{{"values":{{}}}}}}"#
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let metadata = TRAJECTORY_FIXTURE.lines().next().unwrap();
        let episode = format!(
            r#"{{"type":"episode","payload":{{"worker_index":null,"auto_reset_mode":"none","reset":{{"observation":{{"shape":[4],"values":[0.0,0.0,0.0,0.0]}},"info":{{"values":{{}}}}}},"transitions":[{transitions}]}}}}"#
        );
        let input = format!("{metadata}\n{episode}\n{episode}\n");
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(input)).unwrap();
        let frames_per_episode = rewards.len() + 1;
        assert_eq!(trajectory.total_frames, 2 * frames_per_episode);

        let expected = |cursor: usize| {
            let mut episode_return = 0.0_f64;
            for reward in &rewards[..cursor % frames_per_episode] {
                episode_return += reward;
            }
            episode_return
        };
        for step in 0..=trajectory.total_frames {
            let frame = trajectory.current.as_ref().unwrap();
            assert_eq!(
                frame.episode_return.to_bits(),
                expected(trajectory.cursor).to_bits(),
                "frame {step}"
            );
            trajectory.advance().unwrap();
        }
        for step in 0..=trajectory.total_frames {
            trajectory.on_action(RunnerAction::FocusPrevious).unwrap();
            let frame = trajectory.current.as_ref().unwrap();
            assert_eq!(
                frame.episode_return.to_bits(),
                expected(trajectory.cursor).to_bits(),
                "frame {step} backwards"
            );
        }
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
    fn watch_trajectory_render_escapes_metadata_environment_ids() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE)).unwrap();
        trajectory.env_ids[0].push('\u{1b}');
        let app = WatchApp::Trajectory(Box::new(trajectory));
        let state = RunnerState::new(app.tile_count(), 0);
        let area = Rect::new(0, 0, 120, 20);
        let mut buffer = Buffer::empty(area);

        app.render(&state, area, &mut buffer);

        let rendered = buffer_to_string(&buffer);
        assert!(
            rendered.contains(r"\u{1b}"),
            "ESC must be visible: {rendered}"
        );
        assert_buffer_symbols_are_control_free(&buffer);
    }

    #[test]
    fn watch_metrics_render_escapes_untrusted_series_labels() {
        let phase = "train\u{1b}[31m";
        let name = "loss\nInjected";
        let value_key = "actor\u{85}";
        let input = format!(
            "{{\"step\":1,\"phase\":{},\"name\":{},\"values\":{{{}:1.0}}}}\n",
            serde_json::to_string(phase).unwrap(),
            serde_json::to_string(name).unwrap(),
            serde_json::to_string(value_key).unwrap(),
        );
        let metrics = MetricsWatch::from_reader(Cursor::new(input)).unwrap();
        let expected_label = r"train\u{1b}[31m/loss\nInjected/actor\u{85}";
        assert_eq!(metrics.series[0].label(), expected_label);

        let state = RunnerState::new(metrics.series.len(), 0);
        let area = Rect::new(0, 0, 160, 20);
        let mut buffer = Buffer::empty(area);
        metrics.render(&state, area, &mut buffer);

        let rendered = buffer_to_string(&buffer);
        assert!(
            rendered.contains(r"\u{1b}"),
            "ESC must be visible: {rendered}"
        );
        assert!(
            rendered.contains(r"\u{85}"),
            "C1 must be visible: {rendered}"
        );
        assert_buffer_symbols_are_control_free(&buffer);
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

    #[test]
    fn watch_metrics_limits_total_bytes_and_record_count_before_growth() {
        let input = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":1.0}}\n",
            "{\"step\":2,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"actor\":2.0}}\n",
        );
        let first_line_bytes = input.lines().next().unwrap().len() + 1;
        let args = crate::WatchLimitArgs {
            max_total_bytes: first_line_bytes as u64,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("total bytes limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_records: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics record count limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");
    }

    #[test]
    fn watch_metrics_total_budget_narrows_the_next_physical_read() {
        let (line_limit, total_limited) = line_limit_with_total(1024 * 1024, 7);
        assert_eq!(line_limit, 7);
        assert!(total_limited);

        let mut reader = Cursor::new("xxxxxxxxxxxxxxxxxxxxxxxx\n");
        let mut line = Vec::new();
        let result = read_bounded_line(&mut reader, &mut line, line_limit).unwrap();
        assert!(matches!(result, BoundedLineRead::TooLong { observed } if observed > 7));
        assert!(line.len() <= 7, "staging exceeded remaining total budget");
    }

    #[test]
    fn watch_metrics_uses_configured_physical_row_limit() {
        let input = "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"v\":1.0}}\n";
        let args = crate::WatchLimitArgs {
            max_record_bytes: input.len() - 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics JSONL row at line 1 exceeds the"),
            "{error}"
        );
        assert!(error.to_string().contains("-byte ingress limit"), "{error}");
    }

    #[test]
    fn watch_metrics_limits_points_series_and_strings() {
        let args = crate::WatchLimitArgs {
            max_points_per_series: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics points per series limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");

        let args = crate::WatchLimitArgs {
            max_total_points: 3,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics total point count limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_string_bytes: 4,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error.to_string().contains("metrics JSON string bytes"),
            "{error}"
        );
        assert!(error.to_string().contains("line 1"), "{error}");
    }

    #[test]
    fn watch_metrics_limits_json_depth_elements_and_values_map() {
        let nested = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{\"v\":1.0},",
            "\"extra\":{\"nested\":{}}}\n",
        );
        let args = crate::WatchLimitArgs {
            max_json_depth: 2,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(nested),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics JSON depth limit exceeded"),
            "{error}"
        );

        let args = crate::WatchLimitArgs {
            max_json_elements: 3,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(METRICS_FIXTURE),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("metrics JSON element count limit exceeded"),
            "{error}"
        );

        let values = concat!(
            "{\"step\":1,\"phase\":\"train\",\"name\":\"loss\",\"values\":{",
            "\"a\":1.0,\"b\":2.0}}\n",
        );
        let args = crate::WatchLimitArgs {
            max_values_per_row: 1,
            ..Default::default()
        };
        let error = MetricsWatch::from_reader_with_limits(
            Cursor::new(values),
            WatchLimits::from_args(&args).metrics,
        )
        .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("values map exceeds the 1-entry allocation limit"),
            "{error}"
        );
    }

    #[test]
    fn watch_trajectory_limits_total_bytes_cache_and_indexed_frames() {
        let first_line_bytes = TRAJECTORY_FIXTURE.lines().next().unwrap().len() + 1;
        let args = crate::WatchLimitArgs {
            max_total_bytes: first_line_bytes as u64,
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("total-byte limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("total bytes"), "{error}");

        let episode_line_bytes = TRAJECTORY_FIXTURE.lines().nth(1).unwrap().len() + 1;
        let args = crate::WatchLimitArgs {
            max_cache_bytes: episode_line_bytes.saturating_sub(1),
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("cache-byte limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("cache bytes limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");

        let args = crate::WatchLimitArgs {
            max_indexed_frames: 3,
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("frame-count limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("indexed frame count limit exceeded"),
            "{error}"
        );
    }

    #[test]
    fn watch_trajectory_cache_preflight_rejects_an_oversized_row_before_decode() {
        let metadata = TRAJECTORY_FIXTURE.lines().next().unwrap();
        let malformed_episode = format!(
            "{{\"type\":\"episode\",\"payload\":{{\"malformed\":\"{}\"",
            "x".repeat(1024)
        );
        let input = format!("{metadata}\n{malformed_episode}\n");
        let args = crate::WatchLimitArgs {
            max_record_bytes: input.len(),
            max_cache_bytes: metadata.len() + 1,
            ..Default::default()
        };

        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("physical cache admission must reject the oversized row"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("cache bytes limit exceeded"),
            "{error}"
        );
        assert!(error.to_string().contains("line 2"), "{error}");
        assert!(
            !error
                .to_string()
                .contains("failed to read trajectory JSONL"),
            "physical admission must precede typed JSON decoding: {error}"
        );
    }

    #[test]
    fn watch_trajectory_forwards_record_episode_transition_limits() {
        let args = crate::WatchLimitArgs {
            max_records: 1,
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("record-count limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("record count"), "{error}");

        let args = crate::WatchLimitArgs {
            max_episodes: 1,
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("episode-count limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(error.to_string().contains("episode count"), "{error}");

        let args = crate::WatchLimitArgs {
            max_transitions_per_episode: 0,
            ..Default::default()
        };
        let error = match TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) {
            Ok(_) => panic!("transition-count limit must reject the fixture"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("transitions per episode"),
            "{error}"
        );
    }

    fn assert_buffer_symbols_are_control_free(buffer: &Buffer) {
        let area = *buffer.area();
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                let symbol = buffer.cell((x, y)).map_or("", |cell| cell.symbol());
                assert!(
                    !symbol.chars().any(char::is_control),
                    "buffer cell at ({x}, {y}) contains a terminal control: {symbol:?}"
                );
            }
        }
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
