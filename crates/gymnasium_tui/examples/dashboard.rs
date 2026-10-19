//! Live CartPole telemetry dashboard: a producer thread steps the catalog
//! CartPole under a seeded random policy while the terminal runner drains its
//! frames, progress, and lossy telemetry. Press `q` to quit; closing stops the
//! producer and joins it within a bounded policy.

use std::error::Error;

use gymnasium_tui::{
    RunnerConfig, run_stdout,
    runner::{DashboardApp, validate_stdout_terminal},
};

fn main() -> Result<(), Box<dyn Error>> {
    // Check the terminal first so a redirected run never spawns the producer.
    validate_stdout_terminal()?;
    let mut app = DashboardApp::new()?;
    run_stdout(&mut app, RunnerConfig::default())?;
    Ok(())
}
