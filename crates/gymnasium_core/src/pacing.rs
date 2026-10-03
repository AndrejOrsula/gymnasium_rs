//! Drift-free, absolute-deadline pacing independent of any terminal backend.

use std::time::{Duration, Instant};

/// Drift-free absolute-deadline frame pacer.
///
/// On-time work advances from the previous target, so scheduler overshoot does
/// not accumulate. Work that overruns its target reanchors at `now + interval`
/// instead of scheduling a burst of catch-up frames.
///
/// The pacer reads [`Instant::now`], which panics on `wasm32-unknown-unknown`; browser
/// callers pace with the host's animation clock instead.
#[derive(Clone, Debug)]
pub struct Pacer {
    interval: Option<Duration>,
    next_deadline: Option<Instant>,
}

impl Pacer {
    /// Creates a pacer anchored at the current instant.
    #[must_use]
    pub fn new(interval: Option<Duration>) -> Self {
        Self::with_start(interval, Instant::now())
    }

    /// Creates a pacer anchored at an explicit instant.
    ///
    /// A zero interval or an interval that cannot be represented as an
    /// `Instant` deadline disables pacing. This prevents busy loops and
    /// overflow panics at untrusted configuration boundaries.
    #[must_use]
    pub fn with_start(interval: Option<Duration>, start: Instant) -> Self {
        let Some(interval) = interval.filter(|duration| !duration.is_zero()) else {
            return Self {
                interval: None,
                next_deadline: None,
            };
        };
        let Some(next_deadline) = start.checked_add(interval) else {
            return Self {
                interval: None,
                next_deadline: None,
            };
        };
        Self {
            interval: Some(interval),
            next_deadline: Some(next_deadline),
        }
    }

    /// Returns the configured interval.
    #[must_use]
    pub const fn interval(&self) -> Option<Duration> {
        self.interval
    }

    /// Returns the next absolute deadline without blocking or advancing it.
    #[must_use]
    pub const fn next_deadline(&self) -> Option<Instant> {
        self.next_deadline
    }

    /// Returns the non-blocking wait remaining until the current deadline.
    #[must_use]
    pub fn wait_duration(&self, now: Instant) -> Option<Duration> {
        self.next_deadline
            .map(|deadline| deadline.saturating_duration_since(now))
    }

    /// Reconfigures and reanchors the schedule at `now`.
    pub fn set_interval(&mut self, interval: Option<Duration>, now: Instant) {
        *self = Self::with_start(interval, now);
    }

    /// Advances the schedule after work completed at `now`.
    ///
    /// Returns the deadline the caller may wait for, or `None` when pacing is
    /// disabled or work already overran the target.
    pub fn schedule(&mut self, now: Instant) -> Option<Instant> {
        let interval = self.interval?;
        let target = self.next_deadline?;

        if target > now {
            if let Some(next) = target.checked_add(interval) {
                self.next_deadline = Some(next);
            } else {
                self.interval = None;
                self.next_deadline = None;
            }
            Some(target)
        } else {
            if let Some(next) = now.checked_add(interval) {
                self.next_deadline = Some(next);
            } else {
                self.interval = None;
                self.next_deadline = None;
            }
            None
        }
    }

    /// Sleeps out the remainder of the current schedule, if any.
    pub fn pace(&mut self) {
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
    fn pacing_with_start_anchors_next_deadline() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let pacer = Pacer::with_start(Some(interval), base);

        assert_eq!(pacer.interval(), Some(interval));
        assert_eq!(pacer.next_deadline(), Some(base + interval));
        assert_eq!(pacer.wait_duration(base), Some(interval));
    }

    #[test]
    fn pacing_without_interval_has_no_deadline() {
        let base = Instant::now();
        let pacer = Pacer::with_start(None, base);

        assert_eq!(pacer.interval(), None);
        assert_eq!(pacer.next_deadline(), None);
        assert_eq!(pacer.wait_duration(base), None);
    }

    #[test]
    fn pacing_first_schedule_absorbs_reset_work() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base);
        let work = Duration::from_millis(10);

        let deadline = pacer.schedule(base + work);

        assert_eq!(deadline, Some(base + interval));
        assert_ne!(deadline, Some(base + work + interval));
    }

    #[test]
    fn pacing_early_finish_advances_from_previous_target() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base);

        assert_eq!(
            pacer.schedule(base + Duration::from_millis(5)),
            Some(base + interval)
        );
        assert_eq!(pacer.next_deadline(), Some(base + interval * 2));
    }

    #[test]
    fn pacing_overrun_reanchors_without_catch_up_burst() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let mut pacer = Pacer::with_start(Some(interval), base);
        let now = base + interval + Duration::from_millis(30);

        assert_eq!(pacer.schedule(now), None);
        assert_eq!(pacer.next_deadline(), Some(now + interval));
        assert_ne!(pacer.next_deadline(), Some(base + interval * 2));
    }

    #[test]
    fn pacing_disabled_schedule_remains_disabled() {
        let base = Instant::now();
        let mut pacer = Pacer::with_start(None, base);

        assert_eq!(pacer.schedule(base), None);
        assert_eq!(pacer.schedule(base + Duration::from_secs(1)), None);
    }

    #[test]
    fn pacing_wait_duration_is_zero_after_deadline_without_mutation() {
        let base = Instant::now();
        let interval = Duration::from_millis(50);
        let pacer = Pacer::with_start(Some(interval), base);

        assert_eq!(
            pacer.wait_duration(base + Duration::from_millis(75)),
            Some(Duration::ZERO)
        );
        assert_eq!(pacer.next_deadline(), Some(base + interval));
    }

    #[test]
    fn pacing_set_interval_reanchors_and_can_disable() {
        let base = Instant::now();
        let mut pacer = Pacer::with_start(Some(Duration::from_millis(50)), base);
        let reanchor = base + Duration::from_secs(1);

        pacer.set_interval(Some(Duration::from_millis(25)), reanchor);
        assert_eq!(pacer.interval(), Some(Duration::from_millis(25)));
        assert_eq!(
            pacer.next_deadline(),
            Some(reanchor + Duration::from_millis(25))
        );

        pacer.set_interval(None, reanchor);
        assert_eq!(pacer.interval(), None);
        assert_eq!(pacer.next_deadline(), None);
    }

    #[test]
    fn pacing_zero_interval_is_disabled_instead_of_busy_spinning() {
        let base = Instant::now();
        let mut pacer = Pacer::with_start(Some(Duration::ZERO), base);

        assert_eq!(pacer.interval(), None);
        assert_eq!(pacer.wait_duration(base), None);
        assert_eq!(pacer.schedule(base), None);
    }

    #[test]
    fn pacing_unrepresentable_interval_disables_without_panicking() {
        let base = Instant::now();
        let pacer = Pacer::with_start(Some(Duration::MAX), base);

        assert_eq!(pacer.interval(), None);
        assert_eq!(pacer.next_deadline(), None);
    }
}
