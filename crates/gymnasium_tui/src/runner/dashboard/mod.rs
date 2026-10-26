//! The CartPole telemetry dashboard, the crate's reference terminal app.
//!
//! One producer thread steps a native CartPole under a seeded random policy
//! and publishes latest-wins frames and progress plus lossy telemetry events;
//! `DashboardApp` drains the telemetry within a fixed budget per service call
//! and renders the scene, progress, trend, sparkline, and episode panes. The
//! `dashboard` example and its PTY test drive it through the public runner
//! API.
//!
//! - `dashboard_app` — the dashboard model, event handling, rendering,
//!   service, and terminal lifecycle implementation.
//! - `producer` — the producer thread and the handle owning it: spawn, panic
//!   containment, the stop signal, the bounded join policy, and
//!   environment-close verification.
//! - `cart_pole` — the catalog CartPole adapter behind the producer's
//!   environment seam.

mod cart_pole;
mod dashboard_app;
mod producer;
#[cfg(test)]
mod tests;

pub use dashboard_app::{DashboardApp, DashboardError};
use dashboard_app::{DashboardFrame, WORKER};
#[cfg(test)]
use dashboard_app::{EPISODE_CAPACITY, SPARKLINE_CAPACITY, TELEMETRY_CAPACITY};
