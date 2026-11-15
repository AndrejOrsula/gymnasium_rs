//! Arrow IPC input is summary-only in watch and never opens a replay. With the arrow feature it
//! prints the bounded core summary; without it, the `dataset inspect` path reports the missing
//! feature.

use std::path::Path;

use super::limits::WatchLimits;
#[cfg(feature = "arrow")]
use crate::CliError;
use crate::CliResult;
#[cfg(not(feature = "arrow"))]
use crate::dataset;
#[cfg(feature = "arrow")]
use crate::formatting;

#[cfg(feature = "arrow")]
pub(super) fn watch_arrow_summary(path: &Path, limits: WatchLimits) -> CliResult<()> {
    let summary = gymnasium::summarize_arrow_ipc_with_limits(path, limits.trajectory).map_err(
        |error| {
            CliError::context(
                format!(
                    "failed to inspect Arrow IPC dataset '{}': {error}; expected gymnasium_rs.arrow_schema=experimental",
                    path.display()
                ),
                error,
            )
        },
    )?;
    outln!("watch mode: Arrow summary-only");
    out!("{}", formatting::format_arrow_summary(path, &summary));
    Ok(())
}

#[cfg(not(feature = "arrow"))]
pub(super) fn watch_arrow_summary(path: &Path, _limits: WatchLimits) -> CliResult<()> {
    dataset::inspect_dataset(path)
}
