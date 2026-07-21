//! Frame-pacing helpers shared by the native and Python rollout render loops.

use std::time::{Duration, Instant};

use gymnasium::RenderMode;

/// The per-frame sleep interval for an interactive [`RenderMode::Human`] rollout, derived from
/// the env's own `Env::render_fps()`. `None` outside `Human` mode (e.g. `Text`, where a caller
/// dumping a rollout for inspection should run at full speed) or when the env reports no known
/// rate.
pub(crate) fn frame_interval(
    render_fps: Option<u32>,
    render_mode: &RenderMode,
) -> Option<Duration> {
    if *render_mode != RenderMode::Human {
        return None;
    }
    render_fps
        .filter(|fps| *fps > 0)
        .map(|fps| Duration::from_secs_f64(1.0 / f64::from(fps)))
}

/// Sleep out the remainder of `interval` not already spent since `frame_started`, so the loop
/// paces to `interval` instead of always sleeping the full frame.
pub(crate) fn pace_frame(interval: Option<Duration>, frame_started: Instant) {
    if let Some(interval) = interval {
        if let Some(remaining) = interval.checked_sub(frame_started.elapsed()) {
            std::thread::sleep(remaining);
        }
    }
}
