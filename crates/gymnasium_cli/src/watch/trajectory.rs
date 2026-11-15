//! Lazily-indexed trajectory replay: a physical preflight, one validating ingress pass that keeps
//! only a per-episode index, and on-demand decoding of at most one episode.

use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Seek, SeekFrom, Write};

use gymnasium::envs;
use gymnasium::{
    Episode, JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord, Scene, TensorRecord,
};
use gymnasium_tui::rendering::{Buffer, Rect, Widget};
use gymnasium_tui::runner::{RunnerAction, RunnerState};
use gymnasium_tui::{
    ColorMode, ImageView, ImageWidget, PixelMode, PushOutcome, ScalarSeries, SceneWidget,
    SeriesKey, TrendChart,
};
use serde_json::Value;

use super::limits::{BoundedLineRead, WatchLimit, WatchLimits};
use super::{limits, rendering};
use crate::{CliError, CliResult, formatting, picture};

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
        CliError::context(
            format!("failed to position trajectory JSONL for physical preflight: {error}"),
            error,
        )
    })?;
    let mut line = Vec::new();
    let mut line_number = 0_usize;
    let mut total_bytes = 0_u64;
    loop {
        let total_remaining = limits.max_total_bytes.saturating_sub(total_bytes);
        let (line_limit, total_limited) =
            limits::line_limit_with_total(limits.max_cache_bytes, total_remaining);
        match limits::read_bounded_line(source, &mut line, line_limit)? {
            BoundedLineRead::Eof => break,
            BoundedLineRead::Complete { byte_len } => {
                line_number = line_number.saturating_add(1);
                total_bytes = total_bytes
                    .checked_add(u64::try_from(byte_len).unwrap_or(u64::MAX))
                    .ok_or_else(|| limits::total_bytes_error(limits.max_total_bytes, u64::MAX))?;
                if total_bytes > limits.max_total_bytes {
                    return Err(limits::total_bytes_error(
                        limits.max_total_bytes,
                        total_bytes,
                    ));
                }
            }
            BoundedLineRead::TooLong { observed } => {
                line_number = line_number.saturating_add(1);
                if total_limited {
                    let observed_total =
                        total_bytes.saturating_add(u64::try_from(observed).unwrap_or(u64::MAX));
                    return Err(limits::total_bytes_error(
                        limits.max_total_bytes,
                        observed_total,
                    ));
                }
                return Err(limits::watch_limit_error(
                    WatchLimit::CacheBytes,
                    limits.max_cache_bytes,
                    observed,
                    Some(line_number),
                ));
            }
        }
    }

    source.seek(SeekFrom::Start(start)).map_err(|error| {
        CliError::context(
            format!("failed to rewind trajectory JSONL after physical preflight: {error}"),
            error,
        )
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
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.bytes = self.bytes.saturating_add(bytes.len());
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn decoded_episode_logical_bytes(episode: &Episode<Value, Value, f64>) -> CliResult<usize> {
    let mut counter = LogicalByteCounter { bytes: 0 };
    serde_json::to_writer(&mut counter, episode).map_err(|error| {
        CliError::context(
            format!("failed to measure decoded trajectory episode logical bytes: {error}"),
            error,
        )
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

/// How replayed frames become terminal pictures (`watch --render`, `--pixels`, `--color`).
/// The default draws scenes with automatic pixels in truecolor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ReplayPicture {
    /// Rasterize each scene and draw the RGB frame through the image widget.
    pub(super) rgb: bool,
    pub(super) pixels: PixelMode,
    pub(super) color: ColorMode,
}

/// Lazily-indexed trajectory replay.
///
/// Construction streams the input once through the record-level JSONL reader:
/// every record is validated at ingress (dataset-domain rules plus scene
/// reconstructability and finite returns), but only a per-episode index and
/// the per-episode return series are retained. Frames are decoded on demand
/// from the recorded byte locations, holding at most one decoded episode.
pub(super) struct TrajectoryWatch<S> {
    source: S,
    limits: WatchLimits,
    pub(super) env_ids: Vec<String>,
    env_options: Vec<BTreeMap<String, String>>,
    episodes: Vec<EpisodeIndexEntry>,
    pub(super) total_frames: usize,
    episode_returns: ScalarSeries,
    episode_count: usize,
    pub(super) cursor: usize,
    /// At most one decoded episode.
    decoded: Option<DecodedEpisode>,
    /// Deterministic memory proxy: number of on-demand episode decodes.
    episode_loads: usize,
    current: Option<CurrentFrame>,
    picture: ReplayPicture,
}

impl<S> TrajectoryWatch<S>
where
    S: BufRead + Seek,
{
    #[cfg(test)]
    pub(super) fn from_reader(source: S) -> CliResult<Self> {
        Self::from_reader_with_limits(source, WatchLimits::default())
    }

    pub(super) fn from_reader_with_limits(mut source: S, limits: WatchLimits) -> CliResult<Self> {
        preflight_trajectory_physical_lines(&mut source, limits)?;
        let mut reader = JsonlTrajectoryReader::new_with_limits(source, limits.trajectory);
        let mut env_ids: Vec<String> = Vec::new();
        let mut env_options = Vec::new();
        let mut episodes: Vec<EpisodeIndexEntry> = Vec::new();
        let mut episode_returns = ScalarSeries::new(
            SeriesKey::from_parts(["trajectory", "episode_return"]),
            "episode return",
        );
        let mut total_frames = 0_usize;

        loop {
            let record = reader.next_record::<Value, Value, f64>().map_err(|error| {
                CliError::context(format!("failed to read trajectory JSONL: {error}"), error)
            })?;
            let Some((location, record)) = record else {
                break;
            };
            match record {
                JsonlTrajectoryRecord::Metadata(metadata) => {
                    env_ids.push(metadata.env_id().to_string());
                    env_options.push(metadata.options().clone());
                }
                JsonlTrajectoryRecord::Episode(episode) => {
                    let logical_bytes = decoded_episode_logical_bytes(&episode)?;
                    if logical_bytes > limits.max_cache_bytes {
                        return Err(limits::watch_limit_error(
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
                        return Err(limits::watch_limit_error(
                            WatchLimit::IndexedEpisodes,
                            limits.trajectory.max_episodes(),
                            episode_index.saturating_add(1),
                            Some(location.line_number()),
                        ));
                    }
                    let transition_count = episode.transitions().len();
                    let frame_count = transition_count.checked_add(1).ok_or_else(|| {
                        limits::watch_limit_error(
                            WatchLimit::IndexedFrames,
                            limits.max_indexed_frames,
                            usize::MAX,
                            Some(location.line_number()),
                        )
                    })?;
                    let next_total_frames =
                        total_frames.checked_add(frame_count).ok_or_else(|| {
                            limits::watch_limit_error(
                                WatchLimit::IndexedFrames,
                                limits.max_indexed_frames,
                                usize::MAX,
                                Some(location.line_number()),
                            )
                        })?;
                    if next_total_frames > limits.max_indexed_frames {
                        return Err(limits::watch_limit_error(
                            WatchLimit::IndexedFrames,
                            limits.max_indexed_frames,
                            next_total_frames,
                            Some(location.line_number()),
                        ));
                    }

                    scene_from_record(
                        env_id,
                        &env_options[env_id_index],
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
                            &env_options[env_id_index],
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
            env_options,
            episodes,
            total_frames,
            episode_returns,
            episode_count,
            cursor: 0,
            decoded: None,
            episode_loads: 0,
            current: None,
            picture: ReplayPicture::default(),
        };
        watch.prepare_current()?;
        Ok(watch)
    }

    pub(super) const fn with_picture(mut self, picture: ReplayPicture) -> Self {
        self.picture = picture;
        self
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
            return Err(limits::watch_limit_error(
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
                CliError::context(
                    format!("failed to seek to trajectory episode {slot}: {error}"),
                    error,
                )
            })?;
        let mut line = String::with_capacity(location.byte_len());
        (&mut self.source)
            .take(location.byte_len() as u64)
            .read_to_string(&mut line)
            .map_err(|error| {
                CliError::context(
                    format!("failed to re-read trajectory episode {slot}: {error}"),
                    error,
                )
            })?;
        let record = JsonlTrajectoryRecord::<Value, Value, f64>::parse_line_with_limits(
            &line,
            self.limits.trajectory,
        )
        .map_err(|error| {
            CliError::context(
                format!("failed to re-read trajectory episode {slot}: {error}"),
                error,
            )
        })?;
        let JsonlTrajectoryRecord::Episode(episode) = record else {
            return Err(CliError::unsupported(format!(
                "trajectory record for episode {slot} changed type on re-read"
            )));
        };
        let logical_bytes = decoded_episode_logical_bytes(&episode)?;
        if logical_bytes > self.limits.max_cache_bytes {
            return Err(limits::watch_limit_error(
                WatchLimit::CacheBytes,
                self.limits.max_cache_bytes,
                logical_bytes,
                Some(location.line_number()),
            ));
        }
        // Do not retain the physical staging copy alongside the decoded cache.
        drop(line);
        self.episode_loads = self.episode_loads.saturating_add(1);
        let returns: Vec<f64> = episode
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
            &self.env_options[entry.env_id_index],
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

    pub(super) fn advance(&mut self) -> CliResult<()> {
        self.cursor = self.cursor.saturating_add(1) % self.total_frames;
        self.prepare_current()
    }

    pub(super) fn on_action(&mut self, action: RunnerAction) -> CliResult<()> {
        match action {
            RunnerAction::FocusNext => return self.advance(),
            RunnerAction::FocusPrevious => {
                self.cursor = self
                    .cursor
                    .checked_sub(1)
                    .unwrap_or_else(|| self.total_frames - 1);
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

    pub(super) fn render(&self, state: &RunnerState, area: Rect, buffer: &mut Buffer) {
        rendering::clear_area(area, buffer);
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
        rendering::write_line(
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
            rendering::write_line(
                buffer,
                area,
                1,
                &format!(
                    "env_id={} episode_return={:.6} options={}",
                    self.env_ids[frame.env_id_index],
                    frame.episode_return,
                    formatting::option_text(&self.env_options[frame.env_id_index])
                ),
            );
        }

        let content = rendering::content_below(area, 2);
        if content.is_empty() {
            return;
        }
        let scene_height = if content.height >= 8 {
            content.height.saturating_mul(2) / 3
        } else {
            content.height
        };
        let scene_area = Rect::new(content.x, content.y, content.width, scene_height);
        self.render_picture(&frame.scene, scene_area, buffer);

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

    /// Draws one replayed scene through the shared terminal picture path. A scene that cannot
    /// be rasterized (a zero-sized or unallocatable frame) leaves the area blank.
    fn render_picture(&self, scene: &Scene, area: Rect, buffer: &mut Buffer) {
        let picture = self.picture;
        if !picture.rgb {
            SceneWidget::new(scene)
                .pixel_mode(picture.pixels)
                .color_mode(picture.color)
                .render(area, buffer);
            return;
        }
        if let Ok(frame) = picture::rasterize_scene(scene)
            && let Ok(image) = ImageView::try_from_render_frame(&frame)
        {
            ImageWidget::new(image)
                .pixel_mode(picture.pixels)
                .color_mode(picture.color)
                .render(area, buffer);
        }
    }
}

fn scene_from_record(
    env_id: &str,
    options: &BTreeMap<String, String>,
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

    envs::scene_from_identity(&gymnasium::EnvIdentity::new(env_id, options.clone()), &values, None).ok_or_else(|| {
        CliError::unsupported(format!(
            "trajectory {} cannot reconstruct a supported scene for env ID '{env_id}' from observation shape {:?}",
            context(),
            observation.shape()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::watch::test_support::TRAJECTORY_FIXTURE;
    use gymnasium_tui::rendering::Cell;
    use std::io::Cursor;

    const UNKNOWN_ENV_FIXTURE: &str = include_str!("../../tests/fixtures/watch_unknown_env.jsonl");
    const WRONG_OBSERVATION_SHAPE_FIXTURE: &str =
        include_str!("../../tests/fixtures/watch_wrong_observation_shape.jsonl");
    const NON_NUMERIC_OBSERVATION_FIXTURE: &str =
        include_str!("../../tests/fixtures/watch_non_numeric_observation.jsonl");

    #[test]
    fn watch_replay_picture_switches_scene_pixels_colour_and_rgb() {
        let trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
            .expect("trajectory fixture must load for picture rendering");
        let scene = trajectory
            .current
            .as_ref()
            .expect("trajectory fixture must have a current frame")
            .scene
            .clone();
        let area = Rect::new(0, 0, 40, 12);
        let draw = |picture: ReplayPicture| {
            let trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
                .expect("trajectory fixture must load for picture rendering")
                .with_picture(picture);
            let mut buffer = Buffer::empty(area);
            trajectory.render_picture(&scene, area, &mut buffer);
            buffer
        };
        let symbols =
            |buffer: &Buffer| -> String { buffer.content().iter().map(Cell::symbol).collect() };

        // The default matches the scene widget's own defaults.
        let default = draw(ReplayPicture::default());
        let mut expected = Buffer::empty(area);
        SceneWidget::new(&scene).render(area, &mut expected);
        assert_eq!(default, expected);

        let ascii = draw(ReplayPicture {
            pixels: PixelMode::Ascii,
            color: ColorMode::Monochrome,
            ..ReplayPicture::default()
        });
        assert!(symbols(&ascii).is_ascii());
        assert_ne!(symbols(&ascii), symbols(&default));

        let half_block = draw(ReplayPicture {
            pixels: PixelMode::HalfBlock,
            ..ReplayPicture::default()
        });
        assert!(
            symbols(&half_block)
                .chars()
                .any(|c| matches!(c, '▀' | '▄' | '█'))
        );

        // RGB rasterizes the scene and draws it through the image widget.
        let rgb = draw(ReplayPicture {
            rgb: true,
            ..ReplayPicture::default()
        });
        let frame = picture::rasterize_scene(&scene)
            .expect("trajectory scene must rasterize for RGB rendering");
        let mut expected = Buffer::empty(area);
        ImageWidget::new(
            ImageView::try_from_render_frame(&frame)
                .expect("rasterized scene must form an image view"),
        )
        .render(area, &mut expected);
        assert_eq!(rgb, expected);
        assert_ne!(rgb, default);
    }

    #[test]
    fn watch_trajectory_fixture_browses_appended_scenes_and_replays_frames() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
            .expect("trajectory fixture must load for browsing");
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
        let frame = trajectory
            .current
            .as_ref()
            .expect("initial trajectory frame must be available");
        assert_eq!(frame.transition_index, None);
        assert_eq!(frame.batch_index, 0);

        trajectory.advance().expect("valid replay must advance");
        assert_eq!(trajectory.cursor, 1);
        trajectory.advance().expect("valid replay must advance");
        trajectory.advance().expect("valid replay must advance");
        let frame = trajectory
            .current
            .as_ref()
            .expect("replayed trajectory frame must be available");
        assert_eq!(frame.episode_slot, 1);
        assert_eq!(frame.transition_index, Some(0));
        assert_eq!(frame.episode_return, -1.0);
    }

    #[test]
    fn watch_trajectory_indexes_lazily_and_caches_one_decoded_episode() {
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(TRAJECTORY_FIXTURE))
            .expect("trajectory fixture must load for lazy indexing");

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

        trajectory.advance().expect("valid replay must advance");
        assert_eq!(
            trajectory.episode_loads, 1,
            "frames within the cached episode must not re-decode"
        );

        trajectory.advance().expect("valid replay must advance");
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

        trajectory.advance().expect("valid replay must advance");
        assert_eq!(trajectory.episode_loads, 2);

        trajectory.advance().expect("valid replay must advance");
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
        let metadata = TRAJECTORY_FIXTURE
            .lines()
            .next()
            .expect("trajectory fixture must contain metadata");
        let episode = format!(
            r#"{{"type":"episode","payload":{{"worker_index":null,"auto_reset_mode":"none","reset":{{"observation":{{"shape":[4],"values":[0.0,0.0,0.0,0.0]}},"info":{{"values":{{}}}}}},"transitions":[{transitions}]}}}}"#
        );
        let input = format!("{metadata}\n{episode}\n{episode}\n");
        let mut trajectory = TrajectoryWatch::from_reader(Cursor::new(input))
            .expect("generated trajectory records must load");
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
            let frame = trajectory
                .current
                .as_ref()
                .expect("current trajectory frame must be available");
            assert_eq!(
                frame.episode_return.to_bits(),
                expected(trajectory.cursor).to_bits(),
                "frame {step}"
            );
            trajectory.advance().expect("valid replay must advance");
        }
        for step in 0..=trajectory.total_frames {
            trajectory
                .on_action(RunnerAction::FocusPrevious)
                .expect("valid replay must move to the previous frame");
            let frame = trajectory
                .current
                .as_ref()
                .expect("current trajectory frame must be available");
            assert_eq!(
                frame.episode_return.to_bits(),
                expected(trajectory.cursor).to_bits(),
                "frame {step} backwards"
            );
        }
    }

    #[test]
    fn watch_trajectory_rejects_unknown_env_with_reset_context() {
        let Err(error) = TrajectoryWatch::from_reader(Cursor::new(UNKNOWN_ENV_FIXTURE)) else {
            panic!("unknown environment must be rejected")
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
        let Err(error) = TrajectoryWatch::from_reader(Cursor::new(WRONG_OBSERVATION_SHAPE_FIXTURE))
        else {
            panic!("wrong observation shape must be rejected")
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
        let Err(error) = TrajectoryWatch::from_reader(Cursor::new(NON_NUMERIC_OBSERVATION_FIXTURE))
        else {
            panic!("non-numeric observation values must be rejected")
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
    fn watch_trajectory_limits_total_bytes_cache_and_indexed_frames() {
        let first_line_bytes = TRAJECTORY_FIXTURE
            .lines()
            .next()
            .expect("trajectory fixture must contain metadata")
            .len()
            + 1;
        let args = crate::WatchLimitArgs {
            max_total_bytes: first_line_bytes as u64,
            ..Default::default()
        };
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("total-byte limit must reject the fixture")
        };
        assert!(error.to_string().contains("total bytes"), "{error}");

        let episode_line_bytes = TRAJECTORY_FIXTURE
            .lines()
            .nth(1)
            .expect("trajectory fixture must contain an episode")
            .len()
            + 1;
        let args = crate::WatchLimitArgs {
            max_cache_bytes: episode_line_bytes.saturating_sub(1),
            ..Default::default()
        };
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("cache-byte limit must reject the fixture")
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
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("frame-count limit must reject the fixture")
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
        let metadata = TRAJECTORY_FIXTURE
            .lines()
            .next()
            .expect("trajectory fixture must contain metadata");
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

        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(input),
            WatchLimits::from_args(&args),
        ) else {
            panic!("physical cache admission must reject the oversized row")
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
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("record-count limit must reject the fixture")
        };
        assert!(error.to_string().contains("record count"), "{error}");

        let args = crate::WatchLimitArgs {
            max_episodes: 1,
            ..Default::default()
        };
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("episode-count limit must reject the fixture")
        };
        assert!(error.to_string().contains("episode count"), "{error}");

        let args = crate::WatchLimitArgs {
            max_transitions_per_episode: 0,
            ..Default::default()
        };
        let Err(error) = TrajectoryWatch::from_reader_with_limits(
            Cursor::new(TRAJECTORY_FIXTURE),
            WatchLimits::from_args(&args),
        ) else {
            panic!("transition-count limit must reject the fixture")
        };
        assert!(
            error.to_string().contains("transitions per episode"),
            "{error}"
        );
    }
}
