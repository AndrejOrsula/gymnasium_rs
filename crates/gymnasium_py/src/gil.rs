//! When a native call releases the GIL.
//!
//! Releasing the GIL lets other Python threads run during a native call, but reattaching after
//! it waits until the thread then holding the GIL gives it up, which a thread running Python
//! bytecode does only at its switch interval (`sys.getswitchinterval()`, 5 ms by default). A
//! native call much shorter than that gains other threads little and can cost its own thread up
//! to a whole interval per call: on the reference host, a scalar CartPole step that released the
//! GIL took 1.6 ms beside a busy Python thread against 0.7 µs alone, and a 1,024-lane vector step
//! 22 times its time alone. An attached native call shorter than the interval holds the GIL no
//! longer than Python bytecode itself may, so it is no less fair.
//!
//! [`GilRelease`] therefore releases the GIL for one kind of call on one owner only when that
//! owner's previous call of the kind ran natively for at least the switch interval read when the
//! owner was built. It times only the native work, never the wait to reattach, so contention
//! cannot keep a short call detached. Calls that block on other threads (asynchronous waits,
//! close) release unconditionally instead; releasing changes no result.

use std::time::{Duration, Instant};

use pyo3::marker::Ungil;
use pyo3::prelude::*;

/// CPython's default switch interval, used when the interpreter's cannot be read.
const DEFAULT_SWITCH_INTERVAL: Duration = Duration::from_millis(5);

/// The release decision for one kind of native call on one owner.
#[derive(Clone, Copy, Debug)]
pub(crate) struct GilRelease {
    /// The interpreter's switch interval when the owner was built.
    threshold: Duration,
    /// Native time of the previous call of this kind; zero before the first.
    last: Duration,
}

impl GilRelease {
    /// A decision that keeps the first call attached and then follows each call's native time,
    /// against the interpreter's current switch interval.
    pub(crate) fn new(py: Python<'_>) -> Self {
        let threshold = py
            .import("sys")
            .and_then(|sys| sys.call_method0("getswitchinterval"))
            .and_then(|interval| interval.extract::<f64>())
            .ok()
            .and_then(|seconds| Duration::try_from_secs_f64(seconds).ok())
            .unwrap_or(DEFAULT_SWITCH_INTERVAL);
        Self::new_with_threshold(threshold)
    }

    const fn new_with_threshold(threshold: Duration) -> Self {
        Self {
            threshold,
            last: Duration::ZERO,
        }
    }

    /// Whether the next call releases the GIL.
    #[must_use]
    pub(crate) fn releases(&self) -> bool {
        self.last >= self.threshold
    }

    /// Run `native`, detached from the interpreter when [`Self::releases`], and record its
    /// native time for the next call.
    pub(crate) fn run<T, F>(&mut self, py: Python<'_>, native: F) -> T
    where
        // `Send` as well as `Ungil`: the timed closure and its `(T, Duration)` output must be
        // `Ungil` too, which follows from `Send` on stable and from the auto trait on nightly.
        F: Ungil + Send + FnOnce() -> T,
        T: Ungil + Send,
    {
        let timed = move || {
            let started = Instant::now();
            let output = native();
            (output, started.elapsed())
        };
        let (output, elapsed) = if self.releases() {
            py.detach(timed)
        } else {
            timed()
        };
        self.last = elapsed;
        output
    }
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use pyo3::prelude::*;

    use super::GilRelease;

    #[test]
    fn a_call_releases_only_after_one_that_outlasted_the_threshold() {
        Python::initialize();
        Python::attach(|py| {
            let mut release = GilRelease::new_with_threshold(Duration::from_millis(2));
            assert!(!release.releases(), "the first call stays attached");
            release.run(py, || ());
            assert!(!release.releases());
            release.run(py, || thread::sleep(Duration::from_millis(3)));
            assert!(release.releases());
            // The released call's own native time decides the next one, not its reattach.
            release.run(py, || ());
            assert!(!release.releases());
        });
    }

    #[test]
    fn the_threshold_is_the_interpreters_switch_interval() {
        Python::initialize();
        Python::attach(|py| {
            let interval: f64 = py
                .import("sys")
                .and_then(|sys| sys.call_method0("getswitchinterval"))
                .and_then(|interval| interval.extract())
                .unwrap();
            let release = GilRelease::new(py);
            assert_eq!(release.threshold, Duration::from_secs_f64(interval));
        });
    }
}
