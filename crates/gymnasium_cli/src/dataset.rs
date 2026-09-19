use std::path::Path;

use crate::{formatting::escape_terminal_text, CliError, CliResult};

#[cfg(feature = "arrow")]
pub(super) fn inspect_dataset(path: &Path) -> CliResult<()> {
    let summary = gymnasium::summarize_arrow_ipc(path).map_err(|err| {
        CliError::unsupported(escape_terminal_text(&format!(
            "failed to inspect Arrow IPC dataset '{}': {err}; expected gymnasium_rs.arrow_schema=experimental",
            path.display()
        )))
    })?;
    print!(
        "{}",
        crate::formatting::format_arrow_summary(path, &summary)
    );

    Ok(())
}

#[cfg(not(feature = "arrow"))]
pub(super) fn inspect_dataset(path: &Path) -> CliResult<()> {
    Err(CliError::unsupported(escape_terminal_text(&format!(
        "dataset inspection for '{}' requires rebuilding the CLI with the arrow feature",
        path.display()
    ))))
}
