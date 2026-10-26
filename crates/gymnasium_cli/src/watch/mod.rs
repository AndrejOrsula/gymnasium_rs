//! Offline TUI playback of recorded trajectory/metrics JSONL and Arrow summaries.
//!
//! `watch` is deliberately **completed-file and offline**: it lazily indexes a completed file,
//! decodes at most one episode on demand, and has **no follow/live-file mode** — it never tails
//! a file that a trainer is still appending to. Unsupported inputs fail with explicit errors
//! (format guidance, bounded-row/series rejections below), never by silently degrading.
//!
//! Every watch path has a finite admission budget. Trajectory playback forwards the configured
//! structural limits to `JsonlTrajectoryReader`; a physical preflight narrows row admission when
//! the cache budget is smaller than the row budget, and each decoded episode is checked against a
//! deterministic serialized-byte accounting. That accounting is a logical payload bound, not a
//! claim about total process memory; temporary deserialization staging remains bounded by the
//! physical row limit. Arrow summaries forward the same budget to the bounded core Arrow reader.
//! Metrics and automatic format detection use the same physical row and total-byte limits plus
//! bounded JSON structure, strings, series, and points. The explicit `--format` override changes
//! schema selection only; it does not disable limits.

mod arrow;
mod command;
mod format;
mod limits;
mod metrics;
mod rendering;
#[cfg(test)]
mod test_support;
mod trajectory;

pub(crate) use command::watch;
