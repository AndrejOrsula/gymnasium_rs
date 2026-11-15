//! Owned live-tile state: per-episode footer bookkeeping and the current visual.
//!
//! [`EnvTile`](crate::EnvTile) borrows everything it draws, so a live view
//! needs somewhere to keep each environment's latest visual and episode
//! counters between redraws. [`EpisodeProgress`] and [`TileVisual`] are that
//! state, so every live view (scalar, vector, or device-resident) applies the
//! same footer and reset rules.

use gymnasium::{RenderFrame, RenderOutput, Scene};
use thiserror::Error;

use crate::{Gray8Image, ImageView, ImageViewError, TileContent, TileStatus, text};

/// Episode counters behind one tile's [`TileStatus`] footer.
///
/// A terminal or truncated transition stays visible until the next reset: it
/// marks the episode as awaiting a reset instead of clearing the counters, so
/// the final step's outcome is what the operator sees for that frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EpisodeProgress {
    status: TileStatus,
    pending_reset: bool,
}

impl EpisodeProgress {
    /// Starts a fresh episode with zeroed counters.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            status: TileStatus::new(0.0, 0, 0.0, false, false),
            pending_reset: false,
        }
    }

    /// Records one environment transition.
    ///
    /// The step counter saturates, and the episode awaits a reset once either
    /// `terminated` or `truncated` is set.
    pub fn on_transition(&mut self, reward: f64, terminated: bool, truncated: bool) {
        self.status.reward = reward;
        self.status.step = self.status.step.saturating_add(1);
        self.status.episode_return += reward;
        self.status.terminated = terminated;
        self.status.truncated = truncated;
        self.pending_reset = terminated || truncated;
    }

    /// Records an environment reset, starting a fresh episode.
    pub fn on_reset(&mut self) {
        *self = Self::new();
    }

    /// Returns the footer values for the current episode.
    #[must_use]
    pub const fn status(&self) -> TileStatus {
        self.status
    }

    /// Reports whether the latest transition ended the episode and the next
    /// environment update is expected to be a reset.
    #[must_use]
    pub const fn pending_reset(&self) -> bool {
        self.pending_reset
    }
}

/// Owned content for one live tile, borrowed as [`TileContent`] at render time.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TileVisual {
    /// Plain terminal text.
    Text(String),
    /// A normalized vector scene.
    Scene(Scene),
    /// A packed RGB render frame, boxed because frames dwarf the other variants.
    Frame(Box<RenderFrame>),
    /// An owned grayscale image converted from normalized float pixels.
    Gray8(Gray8Image),
}

impl TileVisual {
    /// Converts normalized grayscale pixels into an owned tile visual.
    ///
    /// # Errors
    ///
    /// Propagates every [`ImageViewError`] from
    /// [`ImageView::gray8_from_f32`](crate::ImageView::gray8_from_f32): zero,
    /// overflowing, or unsupported dimensions, or a `values` length other than
    /// `width * height`.
    pub fn gray8_from_f32(
        values: &[f32],
        width: usize,
        height: usize,
    ) -> Result<Self, ImageViewError> {
        Ok(Self::Gray8(ImageView::gray8_from_f32(
            values, width, height,
        )?))
    }
    /// Lowers an environment render result into tile content.
    ///
    /// Render text is environment-controlled, so it is made terminal-safe with
    /// [`text::escape_terminal_text_preserving_newlines`]; construct
    /// [`Self::Text`] directly to keep text verbatim. RGB bytes are carried
    /// unvalidated, matching [`TileContent::Frame`]: a malformed frame renders
    /// as a blank tile rather than failing the view.
    ///
    /// # Errors
    ///
    /// Returns an error when the output carries nothing a tile can draw.
    pub fn from_render_output(output: RenderOutput) -> Result<Self, TileVisualError> {
        match output {
            RenderOutput::Scene(scene) => Ok(Self::Scene(scene)),
            RenderOutput::Text(text) => Ok(Self::Text(
                text::escape_terminal_text_preserving_newlines(&text),
            )),
            RenderOutput::RgbArray {
                data,
                width,
                height,
            } => Ok(Self::Frame(Box::new(RenderFrame::RgbArray {
                data,
                width,
                height,
            }))),
            RenderOutput::None => Err(TileVisualError::NoOutput),
            RenderOutput::Opaque(output) => Err(TileVisualError::Opaque {
                type_name: output.type_name(),
            }),
            _ => Err(TileVisualError::Unsupported),
        }
    }

    /// Borrows the visual for an [`EnvTile`](crate::EnvTile).
    #[must_use]
    pub fn content(&self) -> TileContent<'_> {
        match self {
            Self::Text(text) => TileContent::Text(text),
            Self::Scene(scene) => TileContent::Scene(scene),
            Self::Frame(frame) => TileContent::Frame(frame),
            Self::Gray8(image) => TileContent::Image(image.view()),
        }
    }
}

/// A render result that [`TileVisual::from_render_output`] cannot draw.
#[must_use]
#[derive(Clone, Copy, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum TileVisualError {
    /// The environment produced no render output.
    #[error("render output is empty")]
    NoOutput,
    /// The environment produced a provider-specific value.
    #[error("unsupported opaque render output '{type_name}'")]
    Opaque {
        /// Rust type name reported by the provider.
        type_name: &'static str,
    },
    /// The environment produced a render variant newer than this crate.
    #[error("unsupported render output variant")]
    Unsupported,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn episode_progress_holds_terminal_outcome_until_reset() {
        let mut progress = EpisodeProgress::new();
        assert_eq!(progress, EpisodeProgress::default());

        progress.on_transition(1.5, false, false);
        progress.on_transition(-0.5, false, true);

        assert_eq!(
            progress.status(),
            TileStatus::new(-0.5, 2, 1.0, false, true)
        );
        assert!(progress.pending_reset());

        progress.on_reset();

        assert_eq!(progress.status(), TileStatus::default());
        assert!(!progress.pending_reset());
    }

    #[test]
    fn episode_progress_keeps_termination_and_truncation_independent() {
        let mut terminated = EpisodeProgress::new();
        terminated.on_transition(1.0, true, false);
        let mut both = EpisodeProgress::new();
        both.on_transition(1.0, true, true);

        assert_eq!(
            terminated.status(),
            TileStatus::new(1.0, 1, 1.0, true, false)
        );
        assert!(terminated.pending_reset());
        assert_eq!(both.status(), TileStatus::new(1.0, 1, 1.0, true, true));
        assert!(both.pending_reset());
    }

    #[test]
    fn tile_visual_lowers_drawable_outputs_and_escapes_text() {
        let scene = Scene {
            primitives: Vec::new(),
            aspect_ratio: 2.0,
        };

        assert_eq!(
            TileVisual::from_render_output(RenderOutput::Scene(scene.clone())),
            Ok(TileVisual::Scene(scene.clone()))
        );
        assert_eq!(
            TileVisual::from_render_output(RenderOutput::text("a\nb\r\u{1b}[31m")),
            Ok(TileVisual::Text("a\nb\\r\\u{1b}[31m".to_string()))
        );
        let frame = TileVisual::from_render_output(RenderOutput::RgbArray {
            data: vec![1, 2, 3],
            width: 1,
            height: 1,
        })
        .expect("a valid one-pixel RGB output should convert to a frame");
        assert_eq!(
            frame,
            TileVisual::Frame(Box::new(RenderFrame::RgbArray {
                data: vec![1, 2, 3],
                width: 1,
                height: 1,
            }))
        );
        assert_eq!(
            TileVisual::Scene(scene.clone()).content(),
            TileContent::Scene(&scene)
        );
        assert_eq!(
            TileVisual::Text("t".to_string()).content(),
            TileContent::Text("t")
        );
        assert_eq!(frame.content().scene_aspect_ratio(), Some(1.0));
    }

    #[test]
    fn tile_visual_rejects_outputs_without_a_drawable_value() {
        assert_eq!(
            TileVisual::from_render_output(RenderOutput::None),
            Err(TileVisualError::NoOutput)
        );
        assert_eq!(
            TileVisual::from_render_output(RenderOutput::opaque(7_u8)),
            Err(TileVisualError::Opaque { type_name: "u8" })
        );
    }
}
