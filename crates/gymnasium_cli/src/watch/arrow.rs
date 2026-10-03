//! Arrow IPC input is summary-only in watch and never opens a replay. With the arrow feature it
//! prints the bounded core summary; without it, the `dataset inspect` path reports the missing
//! feature.

use std::path::Path;

use super::limits::WatchLimits;
use crate::CliResult;
#[cfg(feature = "arrow")]
use crate::{CliError, formatting::escape_terminal_text};

#[cfg(feature = "arrow")]
pub(super) fn watch_arrow_summary(path: &Path, limits: WatchLimits) -> CliResult<()> {
    let summary = gymnasium::summarize_arrow_ipc_with_limits(path, limits.trajectory).map_err(
        |error| {
            CliError::unsupported(escape_terminal_text(&format!(
                "failed to inspect Arrow IPC dataset '{}': {error}; expected gymnasium_rs.arrow_schema=experimental",
                path.display()
            )))
        },
    )?;
    println!("watch mode: Arrow summary-only");
    print!(
        "{}",
        crate::formatting::format_arrow_summary(path, &summary)
    );
    Ok(())
}

#[cfg(not(feature = "arrow"))]
pub(super) fn watch_arrow_summary(path: &Path, _limits: WatchLimits) -> CliResult<()> {
    crate::dataset::inspect_dataset(path)
}
