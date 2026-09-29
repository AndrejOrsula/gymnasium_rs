//! Host-side owner of the resident pixel lease's conversion into
//! [`gymnasium_core::RenderFrame::RgbArray`] frames, one per lane.
//!
//! A resident environment draws its pixels on the device as an `[N, C, H, W]`
//! `f32` buffer in `[0, 1]`. A terminal wants packed `height x width x 3` bytes
//! per lane. That conversion is pure arithmetic over an already-read host
//! slice, so it lives here rather than in either device backend: it is testable
//! in every feature profile, including profiles with no GPU at all, and both
//! resident environments share exactly one definition of what a channel means.
//!
//! Channel policy, which is the part worth pinning:
//!
//! - `C = 1` is grayscale: the single channel is replicated into all three
//!   output components, so a one-channel environment reads as a plain
//!   luminance image rather than as an arbitrary hue.
//! - `C = 2` is luminance plus tint: channel 0 is the luminance of every
//!   component and channel 1 is added to the red component only. Resident
//!   CartPole draws "now" into channel 0 and "ahead" into channel 1, so the
//!   look-ahead reads as a red overlay on the grayscale present without
//!   changing what the present looks like where the overlay is absent.
//! - `C = 3` is taken as RGB directly.
//!
//! Values outside `[0, 1]` are clamped rather than rejected: a render kernel's
//! output is a picture, and a slightly out-of-range pixel is a display detail,
//! not a contract violation. A wrong BUFFER LENGTH is a contract violation and
//! is refused.

use gymnasium_core::{GymnasiumError, GymnasiumResult, RenderFrame};

/// Pure layout admission shared with resident helpers before they ask a provider to render.
pub(crate) struct LeaseLayout {
    plane: usize,
    per_lane: usize,
    elements: usize,
    rgb_bytes: usize,
}

impl LeaseLayout {
    pub(crate) fn try_new(
        num_envs: usize,
        channels: usize,
        height: usize,
        width: usize,
    ) -> GymnasiumResult<Self> {
        if num_envs == 0 || channels == 0 || height == 0 || width == 0 {
            return Err(GymnasiumError::ValueError(format!(
                "resident pixel lease needs a non-degenerate [N, C, H, W] shape, got \
                 [{num_envs}, {channels}, {height}, {width}]"
            )));
        }
        if !matches!(channels, 1..=3) {
            return Err(GymnasiumError::ValueError(format!(
                "resident pixel lease has no component mapping for {channels} channels; 1 \
                 (grayscale), 2 (luminance plus tint), and 3 (rgb) are defined"
            )));
        }
        let plane = height.checked_mul(width).ok_or_else(|| {
            GymnasiumError::ValueError("resident pixel lease plane size overflows".to_string())
        })?;
        let per_lane = plane.checked_mul(channels).ok_or_else(|| {
            GymnasiumError::ValueError("resident pixel lease lane size overflows".to_string())
        })?;
        let elements = per_lane.checked_mul(num_envs).ok_or_else(|| {
            GymnasiumError::ValueError("resident pixel lease length overflows".to_string())
        })?;
        let rgb_bytes = plane.checked_mul(3).ok_or_else(|| {
            GymnasiumError::ValueError("resident pixel RGB frame size overflows".to_string())
        })?;
        Ok(Self {
            plane,
            per_lane,
            elements,
            rgb_bytes,
        })
    }
}

/// Convert one already-read `[N, C, H, W]` pixel lease into one frame per lane.
///
/// # Errors
///
/// Returns an error when the shape is degenerate, when it overflows, when the
/// value count does not match `num_envs * channels * height * width`, or when
/// the channel count has no defined component mapping.
pub fn lease_frames(
    values: &[f32],
    num_envs: usize,
    channels: usize,
    height: usize,
    width: usize,
) -> GymnasiumResult<Vec<RenderFrame>> {
    let LeaseLayout {
        plane,
        per_lane,
        elements: expected,
        rgb_bytes,
    } = LeaseLayout::try_new(num_envs, channels, height, width)?;
    if values.len() != expected {
        return Err(GymnasiumError::ValueError(format!(
            "resident pixel lease length mismatch: expected {expected} values for \
             [{num_envs}, {channels}, {height}, {width}], got {}",
            values.len()
        )));
    }

    let mut frames = Vec::with_capacity(num_envs);
    for lane in 0..num_envs {
        let lane_values = &values[lane * per_lane..(lane + 1) * per_lane];
        let mut data = Vec::with_capacity(rgb_bytes);
        for pixel in 0..plane {
            let first = lane_values[pixel];
            let (r, g, b) = match channels {
                1 => (first, first, first),
                2 => (first + lane_values[plane + pixel], first, first),
                _ => (
                    first,
                    lane_values[plane + pixel],
                    lane_values[2 * plane + pixel],
                ),
            };
            data.push(to_byte(r));
            data.push(to_byte(g));
            data.push(to_byte(b));
        }
        frames.push(RenderFrame::rgb_array(data, width, height)?);
    }
    Ok(frames)
}

/// Clamp one `[0, 1]` component and quantize it to a display byte.
fn to_byte(value: f32) -> u8 {
    if !value.is_finite() {
        return 0;
    }
    let clamped = value.clamp(0.0, 1.0);
    // `round` before the cast so 1.0 maps to 255 and 0.5 maps to 128 rather than 127: the
    // truncating cast would make every value except an exact 1.0 one step darker.
    (clamped * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame_parts(frame: &RenderFrame) -> (&[u8], usize, usize) {
        match frame {
            RenderFrame::RgbArray {
                data,
                width,
                height,
            } => (data, *width, *height),
            other => panic!("expected an RGB frame, got {other:?}"),
        }
    }

    #[test]
    fn one_channel_is_replicated_into_every_component() {
        let values = [0.0_f32, 1.0, 0.5, 0.25];
        let frames = lease_frames(&values, 1, 1, 2, 2).expect("well-formed lease");
        assert_eq!(frames.len(), 1);
        let (data, width, height) = frame_parts(&frames[0]);
        assert_eq!((width, height), (2, 2));
        assert_eq!(
            data,
            [0, 0, 0, 255, 255, 255, 128, 128, 128, 64, 64, 64].as_slice()
        );
    }

    #[test]
    fn two_channels_tint_the_red_component_only() {
        // Channel 0 (luminance) is 0.5 everywhere; channel 1 (tint) is set on the second pixel.
        let values = [0.5_f32, 0.5, 0.0, 0.5];
        let frames = lease_frames(&values, 1, 2, 1, 2).expect("well-formed lease");
        let (data, _, _) = frame_parts(&frames[0]);
        assert_eq!(data, [128, 128, 128, 255, 128, 128].as_slice());
    }

    #[test]
    fn three_channels_map_straight_to_rgb() {
        let values = [1.0_f32, 0.0, 0.0];
        let frames = lease_frames(&values, 1, 3, 1, 1).expect("well-formed lease");
        let (data, _, _) = frame_parts(&frames[0]);
        assert_eq!(data, [255, 0, 0].as_slice());
    }

    #[test]
    fn each_lane_becomes_its_own_frame_in_lane_order() {
        let values = [0.0_f32, 0.0, 1.0, 1.0];
        let frames = lease_frames(&values, 2, 1, 1, 2).expect("well-formed lease");
        assert_eq!(frames.len(), 2);
        assert_eq!(frame_parts(&frames[0]).0, [0, 0, 0, 0, 0, 0].as_slice());
        assert_eq!(
            frame_parts(&frames[1]).0,
            [255, 255, 255, 255, 255, 255].as_slice()
        );
    }

    #[test]
    fn out_of_range_and_non_finite_values_are_clamped_not_rejected() {
        let values = [-1.0_f32, 2.0, f32::NAN, 0.5];
        let frames = lease_frames(&values, 1, 1, 2, 2).expect("a picture is not a contract");
        let (data, _, _) = frame_parts(&frames[0]);
        assert_eq!(
            data,
            [0, 0, 0, 255, 255, 255, 0, 0, 0, 128, 128, 128].as_slice()
        );
    }

    #[test]
    fn a_wrong_length_or_undefined_channel_count_is_refused() {
        let short = lease_frames(&[0.0_f32; 3], 1, 1, 2, 2).expect_err("length mismatch");
        assert!(short.to_string().contains("expected 4 values"), "{short}");

        let channels = lease_frames(&[0.0_f32; 4], 1, 4, 1, 1).expect_err("undefined mapping");
        assert!(
            channels.to_string().contains("no component mapping"),
            "{channels}"
        );

        let degenerate = lease_frames(&[], 0, 1, 1, 1).expect_err("degenerate shape");
        assert!(
            degenerate.to_string().contains("non-degenerate"),
            "{degenerate}"
        );
    }
}
