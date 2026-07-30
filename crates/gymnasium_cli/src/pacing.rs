//! CLI render-mode policy for the shared absolute-deadline pacer.

use std::time::Duration;

pub(crate) use gymnasium::Pacer;
use gymnasium::RenderMode;

/// Derives the per-frame interval for a human-mode rollout.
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn pacing_policy_only_enables_human_mode_with_positive_fps() {
        assert_eq!(
            frame_interval(Some(20), &RenderMode::Human),
            Some(Duration::from_millis(50))
        );
        assert_eq!(frame_interval(None, &RenderMode::Human), None);
        assert_eq!(frame_interval(Some(0), &RenderMode::Human), None);
        assert_eq!(frame_interval(Some(20), &RenderMode::Text), None);
    }

    #[test]
    fn pacing_reexport_preserves_absolute_deadline_engine() {
        let start = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), start);

        assert_eq!(
            pacer.schedule(start + Duration::from_millis(5)),
            Some(start + interval)
        );
        assert_eq!(pacer.next_deadline(), Some(start + interval * 2));

        let overrun = start + interval * 3;
        assert_eq!(pacer.schedule(overrun), None);
        assert_eq!(pacer.next_deadline(), Some(overrun + interval));
    }
}
