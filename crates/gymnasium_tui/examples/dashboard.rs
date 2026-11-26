//! Seeded CartPole dashboard with random actions. Press `q` to quit.
//! Shutdown requests stop, waits up to five seconds, then detaches a stalled
//! producer.

use std::error::Error;

use gymnasium_tui::runner::DashboardApp;
use gymnasium_tui::{RunnerConfig, runner};

fn main() -> Result<(), Box<dyn Error>> {
    // Check the terminal first so a redirected run never spawns the producer.
    runner::validate_stdout_terminal()?;
    let mut app = DashboardApp::new()?;
    gymnasium_tui::run_stdout(&mut app, RunnerConfig::default())?;
    Ok(())
}
