//! Versioned temporal features extracted only from Flappy's public pixel frames.

use gymnasium_core::{GymnasiumError, GymnasiumResult};
use std::array;

use super::flappy_params::{BIRD_COLUMN, BIRD_HALF_EXTENT, WORLD_HEIGHT};

/// Identity of this public pixel-to-feature contract.
pub const FLAPPY_FEATURES_V1_ID: &str = "gymnasium.flappy_pixels_v1";

const SIDE: usize = WORLD_HEIGHT as usize;
const PIXELS: usize = SIDE * SIDE;

/// Stateful, allocation-free temporal adapter for one Flappy episode stream.
///
/// Input frames are row-major `[1, 16, 16]` data flattened to 256 values. Features are
/// `[bird row / 16, observed row displacement / 4, pipe center offset from bird column / 16,
/// gap top / 16, gap bottom / 16, bird visible]`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FlappyFeaturesV1 {
    last_bird_row: Option<f32>,
    last_gap: Option<(f32, f32)>,
    previous_sighting: bool,
}

impl FlappyFeaturesV1 {
    /// Creates an adapter with no observations from a prior frame.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            last_bird_row: None,
            last_gap: None,
            previous_sighting: false,
        }
    }

    /// Forget all observations from the current episode.
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    /// Start an episode from its reset frame, with zero temporal displacement.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `frame` does not hold exactly 256 values or if any
    /// value is non-finite or outside `[0, 1]`. On error the adapter's history is unchanged.
    pub fn reset(&mut self, frame: &[f32]) -> GymnasiumResult<[f32; 6]> {
        let parsed = ParsedFrame::parse(frame, None)?;
        self.clear();
        let features = self.features_for(parsed, 0.0);
        self.previous_sighting = parsed.bird_row.is_some();
        Ok(features)
    }

    /// Extract one frame and update temporal history only after full input validation.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `frame` does not hold exactly 256 values or if any
    /// value is non-finite or outside `[0, 1]`. On error the adapter's history is unchanged.
    pub fn observe(&mut self, frame: &[f32]) -> GymnasiumResult<[f32; 6]> {
        let parsed = ParsedFrame::parse(frame, self.last_gap)?;
        let displacement = match (self.previous_sighting, parsed.bird_row, self.last_bird_row) {
            (true, Some(row), Some(previous)) => row - previous,
            _ => 0.0,
        };
        let features = self.features_for(parsed, displacement);
        self.previous_sighting = parsed.bird_row.is_some();
        Ok(features)
    }

    fn features_for(&mut self, parsed: ParsedFrame, displacement: f32) -> [f32; 6] {
        self.last_bird_row = parsed.bird_row.or(self.last_bird_row);
        self.last_gap = parsed.gap.or(self.last_gap);
        let bird_row = self.last_bird_row.unwrap_or(0.0);
        let (gap_top, gap_bottom) = self.last_gap.unwrap_or((0.0, 0.0));
        let pipe_offset = parsed
            .pipe_center
            .map_or(0.0, |center| center - BIRD_COLUMN as f32);
        [
            bird_row / 16.0,
            displacement / 4.0,
            pipe_offset / 16.0,
            gap_top / 16.0,
            gap_bottom / 16.0,
            if parsed.bird_row.is_some() { 1.0 } else { 0.0 },
        ]
    }
}

#[derive(Clone, Copy)]
struct ParsedFrame {
    bird_row: Option<f32>,
    pipe_center: Option<f32>,
    gap: Option<(f32, f32)>,
}

impl ParsedFrame {
    fn parse(frame: &[f32], gap_hint: Option<(f32, f32)>) -> GymnasiumResult<Self> {
        if frame.len() != PIXELS {
            return Err(GymnasiumError::ValueError(format!(
                "Flappy pixel frame must contain {PIXELS} values, got {}",
                frame.len()
            )));
        }
        let mut lit = [[false; SIDE]; SIDE];
        for (index, value) in frame.iter().copied().enumerate() {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(GymnasiumError::ValueError(format!(
                    "Flappy pixel frame value at index {index} must be finite and in [0, 1]"
                )));
            }
            lit[index / SIDE][index % SIDE] = value > 0.5;
        }

        // A pipe column has a tall profile inside the bird's columns, or any lit pixels outside
        // them. The outside-column rule also catches narrow visible pipe bands.
        let pipe_column: [bool; SIDE] = array::from_fn(|col| {
            let rows = (0..SIDE).filter(|&row| lit[row][col]).count();
            rows > 3 || (rows > 0 && !is_bird_column(col))
        });
        let pipe_start = pipe_column.iter().position(|&pipe| pipe);
        let pipe_end = pipe_column.iter().rposition(|&pipe| pipe);
        let pipe_center = match (pipe_start, pipe_end) {
            (Some(start), Some(end)) if end == SIDE - 1 => Some(start as f32 + 1.0),
            (Some(0), Some(end)) => Some(end as f32 - 1.0),
            (Some(start), Some(end)) => Some((start + end) as f32 / 2.0),
            _ => None,
        };

        // Read gap rows from a pipe column outside the bird footprint. If the pipe covers every
        // bird column, keep the last visible gap from this episode.
        let gap_column = (0..SIDE).find(|&col| pipe_column[col] && !is_bird_column(col));
        let gap = if let Some(col) = gap_column {
            let top = (0..SIDE).take_while(|&row| lit[row][col]).count();
            let bottom = (0..SIDE).rev().take_while(|&row| lit[row][col]).count();
            Some((top as f32, (SIDE - 1) as f32 - bottom as f32))
        } else if pipe_column.contains(&true) {
            gap_hint
        } else {
            None
        };

        // Read the bird through a free bird column, or from lit center-column pixels inside the
        // known gap when the pipe covers all three bird columns.
        let free_bird_column = (3..=5).find(|&col| !pipe_column[col]);
        let mut hinted_bird_rows = [false; SIDE];
        if free_bird_column.is_none()
            && let Some((top, bottom)) = gap
        {
            for (row, is_bird) in hinted_bird_rows.iter_mut().enumerate() {
                *is_bird = (top..=bottom).contains(&(row as f32)) && lit[row][4];
            }
            let first = hinted_bird_rows.iter().position(|&is_bird| is_bird);
            let last = hinted_bird_rows.iter().rposition(|&is_bird| is_bird);
            let count = hinted_bird_rows.iter().filter(|&&is_bird| is_bird).count();
            // A rasterized bird contributes at most three consecutive rows. A longer run means
            // the remembered gap has shifted under an otherwise solid pipe; it is not evidence
            // of a visible bird.
            let valid_run = matches!((first, last), (Some(first), Some(last))
                if count <= 3 && last - first + 1 == count);
            if !valid_run {
                hinted_bird_rows.fill(false);
            }
        }
        let mut bird_rows = [false; SIDE];
        for (row, is_bird) in bird_rows.iter_mut().enumerate() {
            *is_bird = match free_bird_column {
                Some(col) => lit[row][col],
                None => hinted_bird_rows[row],
            };
        }
        let (row_sum, row_count) = bird_rows
            .iter()
            .enumerate()
            .filter(|(_, is_bird)| **is_bird)
            .fold((0usize, 0usize), |(sum, count), (row, _)| {
                (sum + row, count + 1)
            });
        let bird_row = (row_count > 0).then(|| row_sum as f32 / row_count as f32);

        Ok(Self {
            bird_row,
            pipe_center,
            gap,
        })
    }
}

fn is_bird_column(col: usize) -> bool {
    (col as f64 - BIRD_COLUMN).abs() < BIRD_HALF_EXTENT
}

#[cfg(test)]
mod tests {
    use super::{FLAPPY_FEATURES_V1_ID, FlappyFeaturesV1};
    use crate::classic_control::FlappyState;
    use crate::classic_control::flappy_params::FlappyParams;
    use gymnasium_core::GymnasiumError;

    fn frame(state: FlappyState, params: &FlappyParams) -> Vec<f32> {
        state.pixels(params)
    }

    #[test]
    fn defaults_have_a_golden_feature_vector() {
        assert_eq!(FLAPPY_FEATURES_V1_ID, "gymnasium.flappy_pixels_v1");
        let params = FlappyParams::default();
        let pixels = frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params);
        let mut adapter = FlappyFeaturesV1::new();
        assert_eq!(
            adapter
                .reset(&pixels)
                .expect("reset accepts a valid pixel frame"),
            [0.5, 0.0, 0.75, 0.3125, 0.6875, 1.0]
        );
    }

    #[test]
    fn observed_displacement_uses_visible_pixel_rows() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(5.2, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        assert_eq!(
            adapter
                .observe(&frame(FlappyState::new(7.2, 0.0, 16.0, 8.0), &params))
                .expect("observe accepts a valid pixel frame"),
            [0.4375, 0.5, 0.75, 0.3125, 0.6875, 1.0]
        );
    }

    #[test]
    fn full_pipe_overlap_marks_bird_occluded_and_keeps_history() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        let overlap = frame(FlappyState::new(2.0, 0.0, 4.0, 12.0), &params);
        let features = adapter
            .observe(&overlap)
            .expect("observe accepts a valid overlapping pixel frame");
        assert_eq!(features[0], 0.5);
        assert_eq!(features[1], 0.0);
        assert_eq!(features[5], 0.0);
        // All pipe columns overlap the bird, so the changed gap cannot be observed in this frame;
        // retain the reset frame's rows 5–11.
        assert_eq!(features[3..5], [0.3125, 0.6875]);
    }

    #[test]
    fn bird_inside_overlapping_pipe_gap_stays_visible() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        let features = adapter
            .observe(&frame(FlappyState::new(8.0, 0.0, 4.0, 8.0), &params))
            .expect("observe accepts a valid overlapping pixel frame");
        assert_eq!(features, [0.5, 0.0, 0.0, 0.3125, 0.6875, 1.0]);
    }

    #[test]
    fn each_pipe_column_position_preserves_the_observed_bird_and_pipe_center() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(10.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");

        for pipe_x in 0..=16 {
            assert_eq!(
                adapter
                    .observe(&frame(
                        FlappyState::new(10.0, 0.0, f64::from(pipe_x), 8.0),
                        &params
                    ))
                    .unwrap_or_else(|error| {
                        panic!("observe accepts valid pixel frame at pipe_x {pipe_x}: {error:?}")
                    }),
                [
                    0.625,
                    0.0,
                    (pipe_x as f32 - 4.0) / 16.0,
                    0.3125,
                    0.6875,
                    1.0
                ],
                "pipe center {pipe_x}"
            );
        }
    }

    #[test]
    fn previous_gap_hint_reads_a_bird_touching_the_gap_edge() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(10.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");

        // Bird rows 3–5 overlap the pipe; only row 5 is visible at the prior gap's top edge.
        assert_eq!(
            adapter
                .observe(&frame(FlappyState::new(4.0, 0.0, 4.0, 8.0), &params))
                .expect("observe accepts a valid pixel frame at the gap edge"),
            [0.3125, -1.25, 0.0, 0.3125, 0.6875, 1.0]
        );
    }

    #[test]
    fn clipped_bird_rows_and_new_pipe_gap_are_visible() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        let top = adapter
            .reset(&frame(FlappyState::new(0.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid clipped pixel frame");
        assert_eq!(top, [0.03125, 0.0, 0.75, 0.3125, 0.6875, 1.0]);
        let next = adapter
            .observe(&frame(FlappyState::new(15.0, 0.0, 12.0, 4.0), &params))
            .expect("observe accepts a valid clipped pixel frame");
        // The clipped raster row centers move from 0.5 to 14.5, a 14-pixel shift / 4.
        assert_eq!(next, [0.90625, 3.5, 0.5, 0.0625, 0.4375, 1.0]);
    }

    #[test]
    fn reset_clears_previous_episode_history() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(12.0, 0.0, 4.0, 4.0), &params))
            .expect("reset accepts a valid pixel frame");
        assert_eq!(
            adapter
                .reset(&frame(FlappyState::new(3.0, 0.0, 16.0, 8.0), &params))
                .expect("reset accepts a valid pixel frame"),
            [0.1875, 0.0, 0.75, 0.3125, 0.6875, 1.0]
        );
    }

    #[test]
    fn reset_without_visible_features_drops_old_history() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        // With the pipe covering all bird columns and no previous gap, those pixels cannot
        // distinguish bird from pipe. Reset clears the hint and reports both as unknown.
        assert_eq!(
            adapter
                .reset(&frame(FlappyState::new(8.0, 0.0, 4.0, 8.0), &params))
                .expect("reset accepts a valid fully overlapped pixel frame"),
            [0.0; 6]
        );
        assert_eq!(
            adapter
                .reset(&[0.0; 256])
                .expect("reset accepts a valid all-zero pixel frame"),
            [0.0; 6]
        );
    }

    #[test]
    fn invalid_input_leaves_history_unchanged() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        let before = adapter.clone();
        let mut malformed = vec![0.0; 255];
        assert!(matches!(
            adapter.observe(&malformed),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(adapter, before);
        malformed.resize(256, 0.0);
        malformed[17] = f32::NAN;
        assert!(matches!(
            adapter.observe(&malformed),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(adapter, before);
        malformed[17] = 1.5;
        assert!(matches!(
            adapter.reset(&malformed),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(adapter, before);
    }

    #[test]
    fn missing_sighting_breaks_displacement_pair() {
        let params = FlappyParams::default();
        let mut adapter = FlappyFeaturesV1::new();
        adapter
            .reset(&frame(FlappyState::new(8.0, 0.0, 16.0, 8.0), &params))
            .expect("reset accepts a valid pixel frame");
        let occluded = frame(FlappyState::new(2.0, 0.0, 4.0, 12.0), &params);
        assert_eq!(
            adapter
                .observe(&occluded)
                .expect("observe accepts a valid occluded pixel frame")[5],
            0.0
        );
        assert_eq!(
            adapter
                .observe(&frame(FlappyState::new(10.0, 0.0, 16.0, 8.0), &params))
                .expect("observe accepts a valid pixel frame after occlusion")[1],
            0.0
        );
    }
}
