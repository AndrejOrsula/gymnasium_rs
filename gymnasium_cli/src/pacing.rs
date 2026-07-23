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

/// Drift-free, absolute-deadline frame pacer for interactive rollout loops.
///
/// Re-deriving `Instant::now()` fresh at the start of every frame and sleeping the remainder of
/// `interval` (the old approach) accumulates drift: `thread::sleep` only guarantees sleeping *at
/// least* the requested duration, and there is always a small scheduling gap between `sleep`
/// returning and the next `Instant::now()` call. Every frame silently discards that overshoot, so
/// over a long rollout the observed frame period is always `>= interval` and playback drifts
/// slower than the target FPS.
///
/// `Pacer` instead tracks a single continuously advancing deadline: an on-time frame advances the
/// schedule by exactly `interval` from the *previous target*, never from the current wall clock,
/// so overshoot/scheduling gaps never accumulate.
pub(crate) struct Pacer {
    interval: Option<Duration>,
    next_deadline: Option<Instant>,
}

impl Pacer {
    /// Creates a pacer for the given per-frame `interval` (`None` disables pacing entirely),
    /// anchoring the schedule at `Instant::now()`. Construction time is therefore the loop-start
    /// anchor -- callers must construct the `Pacer` *before* the (potentially costly) reset/print
    /// work that precedes the first [`Self::pace`] call, mirroring the old code's pre-reset
    /// `frame_started` capture. Anchoring later (e.g. lazily on the first `pace()`) would let that
    /// reset-frame work stack on top of a full `interval` sleep instead of being absorbed by it.
    pub(crate) fn new(interval: Option<Duration>) -> Self {
        Self::with_start(interval, Instant::now())
    }

    /// Test seam for [`Self::new`]: anchors the schedule at `start` instead of `Instant::now()`,
    /// so unit tests can drive the arithmetic with synthetic instants without controlling the
    /// real clock at construction time.
    fn with_start(interval: Option<Duration>, start: Instant) -> Self {
        Self {
            interval,
            next_deadline: interval.map(|p| start + p),
        }
    }

    /// Pure scheduling arithmetic: given the current time `now`, returns the instant to sleep
    /// until (or `None` for "don't sleep"), advancing the internal deadline as a side effect.
    /// Kept separate from [`Self::pace`] so the drift-free arithmetic is unit-testable without
    /// real sleeps.
    fn schedule(&mut self, now: Instant) -> Option<Instant> {
        let interval = self.interval?;
        // Invariant: once `interval` is `Some`, `next_deadline` is always `Some` too -- it is set
        // at construction and every branch below re-sets it. The `?` is defensive, not a live path.
        let target = self.next_deadline?;

        if target > now {
            // The frame finished early. Advance the schedule by exactly `interval` from the
            // deadline that was just targeted (not from `now`), so a fast frame's slack -- or
            // a previous frame's sleep overshoot -- never accumulates into drift.
            self.next_deadline = Some(target + interval);
            Some(target)
        } else {
            // Overrun: the frame took longer than `interval`, so there is nothing left to sleep
            // for. Re-anchor to `now + interval` rather than `target + interval` -- the latter
            // would schedule a burst of zero-length catch-up frames right after a single slow
            // one, which is wrong for interactive playback.
            self.next_deadline = Some(now + interval);
            None
        }
    }

    /// Sleeps out the remainder of the current schedule, if any.
    pub(crate) fn pace(&mut self) {
        let now = Instant::now();
        if let Some(deadline) = self.schedule(now) {
            std::thread::sleep(deadline.saturating_duration_since(now));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn with_start_anchors_next_deadline_to_start_plus_interval() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);

        let pacer = Pacer::with_start(Some(interval), base);

        assert_eq!(pacer.next_deadline, Some(base + interval));
    }

    #[test]
    fn with_start_without_interval_has_no_deadline() {
        let base = Instant::now();

        let pacer = Pacer::with_start(None, base);

        assert_eq!(pacer.next_deadline, None);
    }

    /// Regression test for a review finding: the first `pace()` of a rollout happens *after*
    /// `env.reset()` + the reset `println!`/render, which can take a non-trivial amount of real
    /// time. The very first `schedule` call must still target `start + interval` (the loop-start
    /// anchor from construction) -- i.e. sleep only the remainder of one interval since loop
    /// start -- and NOT a fresh `now + interval`, which would stack a full interval's sleep on
    /// top of the reset work and produce a one-time stutter.
    #[test]
    fn first_pace_after_construction_targets_start_plus_interval_not_now_plus_interval() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base);

        // Simulate env.reset() + println! + render consuming `work` (0 < work < interval) before
        // the very first pace() of the rollout.
        let work = Duration::from_millis(10);
        let deadline = pacer.schedule(base + work);

        assert_eq!(deadline, Some(base + interval));
        assert_ne!(deadline, Some(base + work + interval));
    }

    #[test]
    fn schedule_early_finish_advances_by_exactly_interval_not_now() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base); // next_deadline = base + interval

        // Frame finishes well before its deadline.
        let now = base + Duration::from_millis(5);
        let deadline = pacer.schedule(now);

        assert_eq!(deadline, Some(base + interval));
        // The *next* deadline is exactly one interval past the target just reached, not derived
        // from `now` -- proving overshoot/slack isn't lost across frames.
        assert_eq!(pacer.next_deadline, Some(base + interval * 2));
    }

    #[test]
    fn schedule_overrun_returns_none_and_reanchors_to_now_plus_interval() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base); // next_deadline = base + interval

        // Frame takes longer than `interval`.
        let now = base + interval + Duration::from_millis(30);
        let deadline = pacer.schedule(now);

        assert_eq!(deadline, None);
        assert_eq!(pacer.next_deadline, Some(now + interval));
        assert_ne!(pacer.next_deadline, Some(base + interval * 2));
    }

    #[test]
    fn schedule_without_interval_always_returns_none() {
        let base = Instant::now();
        let mut pacer = Pacer::new(None);

        assert_eq!(pacer.schedule(base), None);
        assert_eq!(pacer.schedule(base + Duration::from_secs(1)), None);
    }
}
