//! Row-by-row validation of decoded Arrow record batches.

use std::fmt;

use arrow_array::{Array, BooleanArray, Float64Array, RecordBatch, StringArray, UInt64Array};
use serde::de::{DeserializeOwned, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};

use super::json_scan::{self, JsonBudget};
use super::schema::{
    ACTION_SHAPE, ACTION_VALUES, AUTO_RESET_MODE, COLUMNS, ColumnRole, ColumnType, EPISODE_INDEX,
    FINAL_OBSERVATION_SHAPE, FINAL_OBSERVATION_VALUES, INFO, OBSERVATION_SHAPE, OBSERVATION_VALUES,
    RESET_INFO, RESET_OBSERVATION_SHAPE, RESET_OBSERVATION_VALUES, REWARD, ROW_TYPE, STEP_INDEX,
    TERMINATED, TRUNCATED, WORKER_INDEX,
};
use super::{ArrowIpcSummary, schema};
use crate::dataset::{AutoResetMode, DatasetLimits, EpisodeContinuity, limits};
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult, Info, dataset};

/// Typed access to the canonical column at `index` of a schema-validated batch.
fn arrow_column<T: 'static>(batch: &RecordBatch, index: usize) -> GymnasiumResult<&T> {
    batch
        .columns()
        .get(index)
        .and_then(|column| column.as_any().downcast_ref::<T>())
        .ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow column `{}` has an unexpected physical type",
                schema::column_name(index)
            ))
        })
}

/// Requires null in every column whose role is `role`, in canonical order.
fn require_role_nulls(
    batch: &RecordBatch,
    role: ColumnRole,
    batch_index: usize,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<()> {
    for (column, spec) in batch.columns().iter().zip(&COLUMNS) {
        if spec.role == role {
            require_null(column.as_ref(), spec.name, batch_index, row_index, row_type)?;
        }
    }
    Ok(())
}

fn require_null(
    column: &dyn Array,
    name: &str,
    batch_index: usize,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<()> {
    if column.is_null(row_index) {
        Ok(())
    } else {
        Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} {row_type} row {row_index}: column `{name}` must be null"
        )))
    }
}

fn require_utf8<'string>(
    column: &'string StringArray,
    name: &str,
    batch_index: usize,
    row_index: usize,
    row_type: &str,
) -> GymnasiumResult<&'string str> {
    if column.is_null(row_index) {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} {row_type} row {row_index}: column `{name}` must not be null"
        )));
    }
    Ok(column.value(row_index))
}

fn parse_json_column<T>(
    payload: &str,
    name: &str,
    batch_index: Option<usize>,
    row_index: Option<usize>,
    limits: &DatasetLimits,
    tensor_values: bool,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<T>
where
    T: DeserializeOwned,
{
    json_scan::scan_json_payload(
        payload,
        limits,
        batch_index,
        row_index,
        name,
        tensor_values,
        json_budget,
    )?;
    serde_json::from_str(payload).map_err(|err| {
        let location = match (batch_index, row_index) {
            (Some(batch_index), Some(row_index)) => {
                format!("Arrow batch {batch_index} row {row_index}")
            }
            (Some(batch_index), None) => format!("Arrow batch {batch_index}"),
            _ => "Arrow".to_string(),
        };
        GymnasiumError::ValueError(format!("{location} column `{name}`: {err}"))
    })
}

/// Parses and count-validates one shape/values column pair through the
/// dataset-domain tensor rule.
#[derive(Clone, Copy)]
struct ArrowRowContext<'context> {
    batch_index: usize,
    row_index: usize,
    row_type: &'context str,
    limits: &'context DatasetLimits,
}

fn parse_tensor_columns(
    shapes: &StringArray,
    values: &StringArray,
    shape_name: &str,
    values_name: &str,
    context: ArrowRowContext<'_>,
    json_budget: &mut JsonBudget,
) -> GymnasiumResult<Vec<usize>> {
    let shape: Vec<usize> = parse_json_column(
        require_utf8(
            shapes,
            shape_name,
            context.batch_index,
            context.row_index,
            context.row_type,
        )?,
        shape_name,
        Some(context.batch_index),
        Some(context.row_index),
        context.limits,
        false,
        json_budget,
    )?;
    let values: JsonArrayLen = parse_json_column(
        require_utf8(
            values,
            values_name,
            context.batch_index,
            context.row_index,
            context.row_type,
        )?,
        values_name,
        Some(context.batch_index),
        Some(context.row_index),
        context.limits,
        true,
        json_budget,
    )?;
    dataset::validate_tensor_element_count(&shape, values.0).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Arrow {} row {}: {error}",
            context.row_type, context.row_index
        ))
    })?;
    Ok(shape)
}

/// The length of a JSON array whose elements are each deserialized as a [`serde_json::Value`]
/// and dropped, so it admits and refuses an element (`1e999`, say) exactly as
/// `Vec<serde_json::Value>` does without holding the elements.
struct JsonArrayLen(usize);

impl<'de> Deserialize<'de> for JsonArrayLen {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct LenVisitor;

        impl<'de> Visitor<'de> for LenVisitor {
            type Value = JsonArrayLen;

            // `Vec`'s own expectation, so a payload that is not an array gets the same refusal.
            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a sequence")
            }

            fn visit_seq<S>(self, mut seq: S) -> Result<JsonArrayLen, S::Error>
            where
                S: SeqAccess<'de>,
            {
                let mut len = 0_usize;
                while seq.next_element::<serde_json::Value>()?.is_some() {
                    len += 1;
                }
                Ok(JsonArrayLen(len))
            }
        }

        deserializer.deserialize_seq(LenVisitor)
    }
}

fn validate_auto_reset_mode(
    mode: &str,
    batch_index: usize,
    row_index: usize,
) -> GymnasiumResult<()> {
    match AutoResetMode::from_wire_name(mode) {
        Some(_) => Ok(()),
        None => Err(GymnasiumError::ValueError(format!(
            "Arrow batch {batch_index} row {row_index} has unsupported auto_reset_mode `{mode}`"
        ))),
    }
}

fn check_arrow_string_columns(
    batch: &RecordBatch,
    limits: &DatasetLimits,
    batch_index: usize,
) -> GymnasiumResult<()> {
    let columns = COLUMNS
        .iter()
        .enumerate()
        .filter(|(_, spec)| spec.ty == ColumnType::Utf8)
        .map(|(index, spec)| {
            Ok((
                arrow_column::<StringArray>(batch, index)?,
                spec.bounded_string,
            ))
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;
    for row_index in 0..batch.num_rows() {
        let mut row_bytes = 0_usize;
        for &(column, bounded_string) in &columns {
            if column.is_null(row_index) {
                continue;
            }
            let value = column.value(row_index);
            let string_bytes = value.len();
            if bounded_string && string_bytes > limits.max_string_bytes() {
                return Err(super::arrow_limit_error(
                    DatasetLimit::StringBytes,
                    limits::to_u64_saturating(limits.max_string_bytes()),
                    limits::to_u64_saturating(string_bytes),
                    Some(batch_index),
                    Some(row_index),
                ));
            }
            row_bytes = row_bytes.checked_add(string_bytes).ok_or_else(|| {
                super::arrow_limit_error(
                    DatasetLimit::RecordBytes,
                    limits::to_u64_saturating(limits.max_record_bytes()),
                    u64::MAX,
                    Some(batch_index),
                    Some(row_index),
                )
            })?;
        }
        if row_bytes > limits.max_record_bytes() {
            return Err(super::arrow_limit_error(
                DatasetLimit::RecordBytes,
                limits::to_u64_saturating(limits.max_record_bytes()),
                limits::to_u64_saturating(row_bytes),
                Some(batch_index),
                Some(row_index),
            ));
        }
    }
    Ok(())
}

/// Per-episode scan state for the Arrow row validator.
struct EpisodeRowScan<'scan> {
    episode_index: u64,
    worker_index: Option<u64>,
    auto_reset_mode: &'scan str,
    continuity: EpisodeContinuity,
    next_step_index: u64,
}

/// Validates one record batch row-by-row through the dataset-domain owner and
/// counts reset/transition rows.
pub(super) fn count_rows(
    batch: &RecordBatch,
    summary: &mut ArrowIpcSummary,
    limits: &DatasetLimits,
    batch_index: usize,
) -> GymnasiumResult<usize> {
    let row_types = arrow_column::<StringArray>(batch, ROW_TYPE)?;
    let episode_indices = arrow_column::<UInt64Array>(batch, EPISODE_INDEX)?;
    let step_indices = arrow_column::<UInt64Array>(batch, STEP_INDEX)?;
    let worker_indices = arrow_column::<UInt64Array>(batch, WORKER_INDEX)?;
    let auto_reset_modes = arrow_column::<StringArray>(batch, AUTO_RESET_MODE)?;
    let reset_observation_shapes = arrow_column::<StringArray>(batch, RESET_OBSERVATION_SHAPE)?;
    let reset_observation_values = arrow_column::<StringArray>(batch, RESET_OBSERVATION_VALUES)?;
    let reset_infos = arrow_column::<StringArray>(batch, RESET_INFO)?;
    // Only null-checked below, but its physical type is still confirmed here.
    arrow_column::<Float64Array>(batch, REWARD)?;
    let terminations = arrow_column::<BooleanArray>(batch, TERMINATED)?;
    let truncations = arrow_column::<BooleanArray>(batch, TRUNCATED)?;
    let observation_shapes = arrow_column::<StringArray>(batch, OBSERVATION_SHAPE)?;
    let observation_values = arrow_column::<StringArray>(batch, OBSERVATION_VALUES)?;
    let action_shapes = arrow_column::<StringArray>(batch, ACTION_SHAPE)?;
    let action_values = arrow_column::<StringArray>(batch, ACTION_VALUES)?;
    let final_observation_shapes = arrow_column::<StringArray>(batch, FINAL_OBSERVATION_SHAPE)?;
    let final_observation_values = arrow_column::<StringArray>(batch, FINAL_OBSERVATION_VALUES)?;
    let infos = arrow_column::<StringArray>(batch, INFO)?;

    check_arrow_string_columns(batch, limits, batch_index)?;
    summary.num_batches = summary.num_batches.checked_add(1).ok_or_else(|| {
        super::arrow_limit_error(
            DatasetLimit::Batches,
            limits::to_u64_saturating(limits.max_batches()),
            u64::MAX,
            Some(batch_index),
            None,
        )
    })?;
    summary.num_rows = summary
        .num_rows
        .checked_add(batch.num_rows())
        .ok_or_else(|| {
            super::arrow_limit_error(
                DatasetLimit::Rows,
                limits::to_u64_saturating(limits.max_rows()),
                u64::MAX,
                Some(batch_index),
                None,
            )
        })?;
    let mut episode_count: u64 = 0;
    let mut current: Option<EpisodeRowScan<'_>> = None;

    for row_index in 0..batch.num_rows() {
        let mut json_budget = JsonBudget::default();
        if row_types.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index}: column `row_type` must not be null"
            )));
        }
        if episode_indices.is_null(row_index) {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index}: column `episode_index` must not be null"
            )));
        }
        let episode_index = episode_indices.value(row_index);
        usize::try_from(episode_index).map_err(|_| {
            GymnasiumError::ValueError(format!(
                "Arrow batch {batch_index} row {row_index} episode_index {episode_index} does not fit in usize"
            ))
        })?;
        let worker_index =
            (!worker_indices.is_null(row_index)).then(|| worker_indices.value(row_index));
        if let Some(worker_index) = worker_index {
            usize::try_from(worker_index).map_err(|_| {
                GymnasiumError::ValueError(format!(
                    "Arrow batch {batch_index} row {row_index} worker_index {worker_index} does not fit in usize"
                ))
            })?;
        }
        let auto_reset_mode = require_utf8(
            auto_reset_modes,
            "auto_reset_mode",
            batch_index,
            row_index,
            "data",
        )?;
        validate_auto_reset_mode(auto_reset_mode, batch_index, row_index)?;

        match row_types.value(row_index) {
            "reset" => {
                if episode_index != episode_count {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow reset row {row_index} has episode_index {episode_index}, expected {episode_count}"
                    )));
                }
                if summary.num_reset_rows >= limits.max_episodes() {
                    return Err(super::arrow_limit_error(
                        DatasetLimit::Episodes,
                        limits::to_u64_saturating(limits.max_episodes()),
                        limits::to_u64_saturating(summary.num_reset_rows).saturating_add(1),
                        Some(batch_index),
                        Some(row_index),
                    ));
                }
                require_role_nulls(
                    batch,
                    ColumnRole::Transition,
                    batch_index,
                    row_index,
                    "reset",
                )?;
                let reset_shape = parse_tensor_columns(
                    reset_observation_shapes,
                    reset_observation_values,
                    "reset_observation_shape",
                    "reset_observation_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "reset",
                        limits,
                    },
                    &mut json_budget,
                )?;
                parse_json_column::<Info>(
                    require_utf8(reset_infos, "reset_info", batch_index, row_index, "reset")?,
                    "reset_info",
                    Some(batch_index),
                    Some(row_index),
                    limits,
                    false,
                    &mut json_budget,
                )?;

                current = Some(EpisodeRowScan {
                    episode_index,
                    worker_index,
                    auto_reset_mode,
                    continuity: EpisodeContinuity::new(&reset_shape),
                    next_step_index: 0,
                });
                episode_count = episode_count.checked_add(1).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} reset row {row_index} episode index overflow"
                    ))
                })?;
                summary.num_reset_rows =
                    summary.num_reset_rows.checked_add(1).ok_or_else(|| {
                        super::arrow_limit_error(
                            DatasetLimit::Episodes,
                            limits::to_u64_saturating(limits.max_episodes()),
                            u64::MAX,
                            Some(batch_index),
                            Some(row_index),
                        )
                    })?;
            }
            "transition" => {
                let Some(scan) = current.as_mut() else {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} appears without a preceding reset row"
                    )));
                };
                if episode_index != scan.episode_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} has episode_index {episode_index}, expected {}",
                        scan.episode_index
                    )));
                }
                if worker_index != scan.worker_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} worker_index {worker_index:?} does not match the episode's reset worker_index {:?}",
                        scan.worker_index
                    )));
                }
                if auto_reset_mode != scan.auto_reset_mode {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} auto_reset_mode `{auto_reset_mode}` does not match the episode's reset auto_reset_mode `{}`",
                        scan.auto_reset_mode
                    )));
                }
                if step_indices.is_null(row_index) {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} transition row {row_index}: column `step_index` must not be null"
                    )));
                }
                let step_index = step_indices.value(row_index);
                let step_index_usize = usize::try_from(step_index).map_err(|_| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} row {row_index} step_index {step_index} does not fit in usize"
                    ))
                })?;
                if step_index != scan.next_step_index {
                    return Err(GymnasiumError::ValueError(format!(
                        "Arrow transition row {row_index} has step_index {step_index}, expected {}",
                        scan.next_step_index
                    )));
                }
                if step_index_usize >= limits.max_transitions_per_episode() {
                    return Err(super::arrow_limit_error(
                        DatasetLimit::TransitionsPerEpisode,
                        limits::to_u64_saturating(limits.max_transitions_per_episode()),
                        limits::to_u64_saturating(step_index_usize).saturating_add(1),
                        Some(batch_index),
                        Some(row_index),
                    ));
                }
                require_role_nulls(
                    batch,
                    ColumnRole::Reset,
                    batch_index,
                    row_index,
                    "transition",
                )?;
                for index in [REWARD, TERMINATED, TRUNCATED] {
                    if batch.column(index).is_null(row_index) {
                        let name = schema::column_name(index);
                        return Err(GymnasiumError::ValueError(format!(
                            "Arrow batch {batch_index} transition row {row_index}: column `{name}` must not be null"
                        )));
                    }
                }
                let terminated = terminations.value(row_index);
                let truncated = truncations.value(row_index);
                let observation_shape = parse_tensor_columns(
                    observation_shapes,
                    observation_values,
                    "observation_shape",
                    "observation_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "transition",
                        limits,
                    },
                    &mut json_budget,
                )?;
                let action_shape = parse_tensor_columns(
                    action_shapes,
                    action_values,
                    "action_shape",
                    "action_values",
                    ArrowRowContext {
                        batch_index,
                        row_index,
                        row_type: "transition",
                        limits,
                    },
                    &mut json_budget,
                )?;
                let final_observation_shape = match (
                    final_observation_shapes.is_null(row_index),
                    final_observation_values.is_null(row_index),
                ) {
                    (true, true) => None,
                    (false, false) => Some(parse_tensor_columns(
                        final_observation_shapes,
                        final_observation_values,
                        "final_observation_shape",
                        "final_observation_values",
                        ArrowRowContext {
                            batch_index,
                            row_index,
                            row_type: "transition",
                            limits,
                        },
                        &mut json_budget,
                    )?),
                    _ => {
                        return Err(GymnasiumError::ValueError(format!(
                            "Arrow transition row {row_index}: final_observation_shape and final_observation_values must be null or non-null together"
                        )));
                    }
                };
                dataset::validate_final_observation_rule(
                    terminated,
                    truncated,
                    &observation_shape,
                    final_observation_shape.as_deref(),
                )
                .map_err(|error| {
                    GymnasiumError::ValueError(format!("Arrow transition row {row_index}: {error}"))
                })?;
                scan.continuity
                    .admit_transition(
                        step_index_usize,
                        &observation_shape,
                        &action_shape,
                        terminated,
                        truncated,
                    )
                    .map_err(|error| {
                        GymnasiumError::ValueError(format!(
                            "Arrow transition row {row_index}: {error}"
                        ))
                    })?;
                parse_json_column::<Info>(
                    require_utf8(infos, "info", batch_index, row_index, "transition")?,
                    "info",
                    Some(batch_index),
                    Some(row_index),
                    limits,
                    false,
                    &mut json_budget,
                )?;
                scan.next_step_index = scan.next_step_index.checked_add(1).ok_or_else(|| {
                    GymnasiumError::ValueError(format!(
                        "Arrow batch {batch_index} row {row_index} step index overflow"
                    ))
                })?;
                summary.num_transition_rows =
                    summary.num_transition_rows.checked_add(1).ok_or_else(|| {
                        super::arrow_limit_error(
                            DatasetLimit::Rows,
                            limits::to_u64_saturating(limits.max_rows()),
                            u64::MAX,
                            Some(batch_index),
                            Some(row_index),
                        )
                    })?;
            }
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "Unsupported Arrow row_type `{other}` at row {row_index}"
                )));
            }
        }
    }

    Ok(usize::try_from(episode_count).unwrap_or(usize::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Counting tensor values keeps `Vec<serde_json::Value>`'s verdict and error text for every
    /// payload, including a number the scanner admits but `serde_json` refuses.
    #[test]
    fn json_array_length_matches_deserializing_the_values() {
        for payload in [
            "[]",
            "[1, -2.5, true, null]",
            r#"["a", [1, [2]], {"k": 3}]"#,
            "[1e999]",
            "[1, 1e999]",
            "{}",
            "1",
            "[1,]",
            "[1] [2]",
        ] {
            let counted = serde_json::from_str::<JsonArrayLen>(payload)
                .map(|len| len.0)
                .map_err(|error| error.to_string());
            let values = serde_json::from_str::<Vec<serde_json::Value>>(payload)
                .map(|values| values.len())
                .map_err(|error| error.to_string());
            assert_eq!(counted, values, "{payload}");
        }
    }
}
