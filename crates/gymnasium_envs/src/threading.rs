//! How many threads a lane-parallel step splits into.
//!
//! The classic-control host batch's dynamics pass and the Rapier rows' threaded vector step both
//! spawn their scoped workers per call, one after another on the calling thread. With `w` workers
//! a step whose lanes take `S` serially costs about `S / w + w · SPAWN_NS`, which is least at
//! `w = sqrt(S / SPAWN_NS)`. A split also pays a fixed start cost, which on a hybrid host left to
//! its default scheduling is several spawns' worth: workers can land on slower or busy cores, and
//! the slowest chunk sets the step.
//! [`split_workers`] therefore uses that root, at most the host's available parallelism, only when
//! the root reaches [`MIN_SPLIT_WORKERS`]; below it the calling thread steps alone. `S` is the
//! lane count times the row's nominal serial cost per lane-step.
//!
//! The nominal costs, [`SPAWN_NS`] and [`MIN_SPLIT_WORKERS`] were measured on the reference host
//! (a desktop CPU with 8 performance and 16 efficiency cores, release build). One
//! worker per 512 lanes made the cheapest classic rows 0.38 to 0.88 times as fast as one thread
//! for 1,024 to 4,096 lanes, and every available thread made the eight-lane lander 0.42 to 0.67
//! times as fast. On all 32 CPUs two workers still lost on 270 µs of serial work and three on 110
//! µs, while four won from about 160 µs (MountainCar at 16,384 lanes). The costs only size the
//! split: every output, draw and error is identical for every worker count, so a host where the
//! estimate is off loses speed, never correctness.

use std::num::NonZeroUsize;
use std::sync::OnceLock;
use std::thread;

/// The calling thread's cost of spawning and joining one scoped worker, in nanoseconds.
pub(crate) const SPAWN_NS: u64 = 10_000;

/// The fewest workers worth a split: smaller roots mean too little work to repay its fixed start
/// cost, so the calling thread steps alone.
pub(crate) const MIN_SPLIT_WORKERS: usize = 4;

/// Workers for a step of `lanes` lanes that each take about `lane_step_ns` nanoseconds serially:
/// `sqrt(lanes · lane_step_ns / SPAWN_NS)`, at most the available parallelism, and 1 below
/// [`MIN_SPLIT_WORKERS`] or on targets without threads.
#[must_use]
pub(crate) fn split_workers(lanes: usize, lane_step_ns: u64) -> usize {
    if cfg!(target_family = "wasm") {
        return 1;
    }
    let work = u64::try_from(lanes)
        .unwrap_or(u64::MAX)
        .saturating_mul(lane_step_ns);
    let wanted = usize::try_from((work / SPAWN_NS).isqrt()).unwrap_or(usize::MAX);
    if wanted < MIN_SPLIT_WORKERS {
        1
    } else {
        available_threads().min(wanted)
    }
}

/// The host's available parallelism, read once per process.
#[must_use]
pub(crate) fn available_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| thread::available_parallelism().map_or(1, NonZeroUsize::get))
}

#[cfg(test)]
mod tests {
    use super::{MIN_SPLIT_WORKERS, SPAWN_NS};

    #[test]
    fn workers_follow_the_square_root_of_the_serial_work() {
        let available = super::available_threads();
        assert_eq!(super::split_workers(0, 1_000), 1);
        assert_eq!(super::split_workers(1, u64::MAX), available);
        // Below sixteen spawn costs of work the root is under four: no thread.
        assert_eq!(MIN_SPLIT_WORKERS, 4);
        assert_eq!(super::split_workers(15, SPAWN_NS), 1);
        assert_eq!(super::split_workers(16, SPAWN_NS), available.min(4));
        assert_eq!(super::split_workers(100, SPAWN_NS), available.min(10));
        // CartPole's 19 ns lane-steps: serial below 8,422 lanes, then the root of the work.
        assert_eq!(super::split_workers(8_421, 19), 1);
        assert_eq!(super::split_workers(8_422, 19), available.min(4));
        assert_eq!(super::split_workers(16_384, 19), available.min(5));
        assert_eq!(super::split_workers(65_536, 19), available.min(11));
        // The eight-world lander stays serial; the eight-world reacher splits.
        assert_eq!(super::split_workers(8, 6_400), 1);
        assert_eq!(super::split_workers(8, 31_500), available.min(5));
        assert_eq!(super::split_workers(usize::MAX, u64::MAX), available);
    }
}
