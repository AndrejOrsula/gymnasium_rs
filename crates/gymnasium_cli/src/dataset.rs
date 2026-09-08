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
    let metadata = summary.metadata();
    let schema = metadata
        .get("gymnasium_rs.arrow_schema")
        .map_or("<missing>", String::as_str);
    let env_id = metadata
        .get("gymnasium_rs.env_id")
        .map_or("<missing>", String::as_str);
    let dataset_name = metadata
        .get("gymnasium_rs.dataset_name")
        .map_or("<missing>", String::as_str);

    println!(
        "dataset: {}",
        escape_terminal_text(&path.display().to_string())
    );
    println!("format: arrow_ipc");
    println!("schema: {}", escape_terminal_text(schema));
    println!("env_id: {}", escape_terminal_text(env_id));
    println!("dataset_name: {}", escape_terminal_text(dataset_name));
    // The recorded world is part of the dataset's identity: a run whose environment parameters
    // were not the defaults is otherwise indistinguishable from one whose were, so `inspect`
    // surfaces the recorder's `env_params` tag next to the environment ID rather than leaving it
    // buried in the complete metadata record.
    if let Some(env_params) = recorded_env_params(metadata) {
        println!("env_params: {}", escape_terminal_text(&env_params));
    }
    println!("batches: {}", summary.num_batches());
    println!("rows: {}", summary.num_rows());
    println!("reset_rows: {}", summary.num_reset_rows());
    println!("transition_rows: {}", summary.num_transition_rows());
    println!("columns: {}", summary.columns().len());
    for column in summary.columns() {
        println!(
            "{}",
            escape_terminal_text(&format!(
                "column: {} type={:?} nullable={}",
                column.name(),
                column.data_type(),
                column.nullable()
            ))
        );
    }

    Ok(())
}

/// Read the recorder's `env_params` tag out of the complete metadata record.
///
/// Returns `None` when the dataset carries no override tag, which is what every
/// default-parameter recording produces, so unchanged datasets print unchanged output.
#[cfg(feature = "arrow")]
pub(super) fn recorded_env_params(
    metadata: &std::collections::HashMap<String, String>,
) -> Option<String> {
    let complete = metadata.get("gymnasium_rs.dataset_metadata")?;
    let parsed: gymnasium::DatasetMetadata = serde_json::from_str(complete).ok()?;
    parsed.tags().get("env_params").cloned()
}

#[cfg(not(feature = "arrow"))]
pub(super) fn inspect_dataset(path: &Path) -> CliResult<()> {
    Err(CliError::unsupported(escape_terminal_text(&format!(
        "dataset inspection for '{}' requires rebuilding the CLI with the arrow feature",
        path.display()
    ))))
}
