use std::io::{self, IsTerminal};

use tracing_subscriber::EnvFilter;

/// Installs the CLI's stderr subscriber.
///
/// Libraries only emit tracing events; the process boundary owns filtering and
/// formatting. `RUST_LOG` controls verbosity and defaults to warnings so
/// successful command output remains stable for scripts.
pub(crate) fn init() -> Result<(), String> {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("warn"));
    tracing_subscriber::fmt()
        .compact()
        .with_ansi(io::stderr().is_terminal())
        .with_env_filter(filter)
        .with_target(true)
        .with_writer(io::stderr)
        .try_init()
        .map_err(|error| format!("failed to initialize structured telemetry: {error}"))
}
