//! The canonical Arrow column table, schema construction, and schema and
//! metadata validation.

use super::json_scan::{JsonBudget, scan_json_payload};
use super::{ArrowColumnSummary, arrow_limit_error};
use crate::dataset::{
    DATASET_SCHEMA_VERSION, DatasetLimits, DatasetMetadata, TrajectoryBatch,
    limits::to_u64_saturating, validate_dataset_metadata_version,
};
use crate::{DatasetLimit, GymnasiumError, GymnasiumResult};
use arrow_schema::{DataType, Field, Schema};
use std::collections::HashMap;

pub(super) fn arrow_schema<O, A, R>(batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<Schema> {
    validate_dataset_metadata_version(batch.metadata(), None)?;
    Ok(Schema::new_with_metadata(
        COLUMNS
            .iter()
            .map(|column| Field::new(column.name, column.ty.data_type(), column.nullable))
            .collect::<Vec<_>>(),
        arrow_metadata(batch)?,
    ))
}

const ARROW_METADATA_KEYS: [&str; 6] = [
    "gymnasium_rs.arrow_schema",
    "gymnasium_rs.created_unix_seconds",
    "gymnasium_rs.dataset_metadata",
    "gymnasium_rs.dataset_name",
    "gymnasium_rs.env_id",
    "gymnasium_rs.schema_version",
];

fn arrow_schema_error(
    batch_index: Option<usize>,
    message: impl std::fmt::Display,
) -> GymnasiumError {
    match batch_index {
        Some(batch_index) => {
            GymnasiumError::ValueError(format!("Arrow batch {batch_index} schema: {message}"))
        }
        None => GymnasiumError::ValueError(format!("Arrow schema: {message}")),
    }
}

fn validate_arrow_metadata_map(
    metadata: &HashMap<String, String>,
    batch_index: Option<usize>,
) -> GymnasiumResult<()> {
    for key in metadata.keys() {
        if !ARROW_METADATA_KEYS.contains(&key.as_str()) {
            return Err(arrow_schema_error(
                batch_index,
                format!("unknown metadata key `{key}`"),
            ));
        }
    }
    for key in ARROW_METADATA_KEYS {
        if !metadata.contains_key(key) {
            return Err(arrow_schema_error(
                batch_index,
                format!("missing metadata key `{key}`"),
            ));
        }
    }
    Ok(())
}

pub(super) fn validate_arrow_schema(
    schema: &Schema,
    batch_index: Option<usize>,
) -> GymnasiumResult<()> {
    match schema.metadata().get("gymnasium_rs.arrow_schema") {
        Some(version) if version == "experimental" => {}
        Some(version) => {
            return Err(arrow_schema_error(
                batch_index,
                format!("Unsupported gymnasium_rs.arrow_schema metadata: {version}"),
            ));
        }
        None => {
            return Err(arrow_schema_error(
                batch_index,
                "Missing gymnasium_rs.arrow_schema metadata",
            ));
        }
    }

    let schema_version = schema
        .metadata()
        .get("gymnasium_rs.schema_version")
        .ok_or_else(|| {
            arrow_schema_error(batch_index, "Missing gymnasium_rs.schema_version metadata")
        })?;
    let schema_version = schema_version.parse::<u32>().map_err(|_| {
        arrow_schema_error(
            batch_index,
            format!("Invalid gymnasium_rs.schema_version metadata: {schema_version}"),
        )
    })?;
    if schema_version != DATASET_SCHEMA_VERSION {
        return Err(arrow_schema_error(
            batch_index,
            format!(
                "Unsupported dataset schema version {schema_version}; expected {DATASET_SCHEMA_VERSION}"
            ),
        ));
    }

    validate_arrow_metadata_map(schema.metadata(), batch_index)?;

    if schema.fields().len() != COLUMNS.len() {
        return Err(arrow_schema_error(
            batch_index,
            format!(
                "expected exactly {} canonical fields, found {}",
                COLUMNS.len(),
                schema.fields().len()
            ),
        ));
    }
    for (index, column) in COLUMNS.iter().enumerate() {
        let name = column.name;
        let expected_data_type = column.ty.data_type();
        let expected_nullable = column.nullable;
        let field = schema.field(index);
        if field.name() != name {
            let detail = if schema.field_with_name(name).is_err() {
                format!("Missing Arrow column `{name}` at canonical position {index}")
            } else {
                format!(
                    "expected column `{name}` at canonical position {index}, found `{}`",
                    field.name()
                )
            };
            return Err(arrow_schema_error(batch_index, detail));
        }
        if field.data_type() != &expected_data_type {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow column `{name}` has type {:?}, expected {:?}",
                    field.data_type(),
                    expected_data_type
                ),
            ));
        }
        if field.is_nullable() != expected_nullable {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow column `{name}` nullable={}, expected {}",
                    field.is_nullable(),
                    expected_nullable
                ),
            ));
        }
        if !field.metadata().is_empty() {
            return Err(arrow_schema_error(
                batch_index,
                format!("Arrow column `{name}` has unsupported field metadata"),
            ));
        }
    }

    Ok(())
}

pub(super) fn validate_ipc_schema(
    schema: &arrow_ipc::Schema<'_>,
    limits: &DatasetLimits,
) -> GymnasiumResult<()> {
    if schema.endianness() != arrow_ipc::Endianness::Little {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC schema has unsupported endianness".to_string(),
        ));
    }
    if schema
        .features()
        .is_some_and(|features| !features.is_empty())
    {
        return Err(GymnasiumError::ValueError(
            "Arrow IPC schema uses unsupported features".to_string(),
        ));
    }
    validate_ipc_metadata_entries(schema.custom_metadata(), "schema", limits, true, None)?;
    let fields = schema.fields().ok_or_else(|| {
        GymnasiumError::ValueError("Arrow IPC footer schema is missing fields".to_string())
    })?;
    if fields.len() != COLUMNS.len() {
        return Err(GymnasiumError::ValueError(format!(
            "Arrow IPC footer schema has {} fields; expected exactly {} canonical fields",
            fields.len(),
            COLUMNS.len()
        )));
    }
    for (index, column) in COLUMNS.iter().enumerate() {
        let expected_name = column.name;
        let expected_nullable = column.nullable;
        let field = fields.get(index);
        let name = field.name().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field {index} is missing its name"
            ))
        })?;
        if name != expected_name {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field {index} is `{name}`, expected `{expected_name}`"
            )));
        }
        if field.nullable() != expected_nullable {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` nullable={}, expected {}",
                field.nullable(),
                expected_nullable
            )));
        }
        if field.dictionary().is_some() {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` uses dictionary encoding"
            )));
        }
        if field
            .children()
            .is_some_and(|children| !children.is_empty())
        {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported children"
            )));
        }
        let field_metadata = field.custom_metadata();
        let has_field_metadata = field_metadata
            .as_ref()
            .is_some_and(|metadata| !metadata.is_empty());
        validate_ipc_metadata_entries(
            field_metadata,
            &format!("schema field `{name}`"),
            limits,
            false,
            None,
        )?;
        if has_field_metadata {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported custom metadata"
            )));
        }

        let type_error = || {
            GymnasiumError::ValueError(format!(
                "Arrow IPC footer schema field `{name}` has unsupported type {:?}",
                field.type_type()
            ))
        };
        match column.ty {
            ColumnType::UInt64 => {
                let Some(int) = field.type_as_int() else {
                    return Err(type_error());
                };
                if field.type_type() != arrow_ipc::Type::Int
                    || int.bitWidth() != 64
                    || int.is_signed()
                {
                    return Err(type_error());
                }
            }
            ColumnType::Utf8 => {
                if field.type_type() != arrow_ipc::Type::Utf8 || field.type_as_utf_8().is_none() {
                    return Err(type_error());
                }
            }
            ColumnType::Float64 => {
                let Some(float) = field.type_as_floating_point() else {
                    return Err(type_error());
                };
                if field.type_type() != arrow_ipc::Type::FloatingPoint
                    || float.precision() != arrow_ipc::Precision::DOUBLE
                {
                    return Err(type_error());
                }
            }
            ColumnType::Boolean => {
                if field.type_type() != arrow_ipc::Type::Bool || field.type_as_bool().is_none() {
                    return Err(type_error());
                }
            }
        }
    }
    Ok(())
}

pub(super) fn validate_ipc_metadata_entries<'a, I>(
    entries: Option<I>,
    scope: &str,
    limits: &DatasetLimits,
    require_exact: bool,
    batch_index: Option<usize>,
) -> GymnasiumResult<()>
where
    I: IntoIterator<Item = arrow_ipc::KeyValue<'a>>,
{
    let Some(entries) = entries else {
        if require_exact {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata is missing required canonical keys including `gymnasium_rs.arrow_schema`"
            )));
        }
        return Ok(());
    };
    let mut seen = 0_u8;
    for (index, entry) in entries.into_iter().enumerate() {
        let entry_count = index.checked_add(1).ok_or_else(|| {
            arrow_limit_error(
                DatasetLimit::JsonElements,
                to_u64_saturating(limits.max_json_elements()),
                u64::MAX,
                batch_index,
                None,
            )
        })?;
        if entry_count > limits.max_json_elements() {
            return Err(arrow_limit_error(
                DatasetLimit::JsonElements,
                to_u64_saturating(limits.max_json_elements()),
                to_u64_saturating(entry_count),
                batch_index,
                None,
            ));
        }
        let key = entry.key().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata entry {index} is missing its key"
            ))
        })?;
        let key_bytes = key.len();
        if key_bytes > limits.max_string_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::StringBytes,
                to_u64_saturating(limits.max_string_bytes()),
                to_u64_saturating(key_bytes),
                batch_index,
                None,
            ));
        }
        let value = entry.value().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata entry `{key}` is missing its value"
            ))
        })?;
        let Some(key_index) = ARROW_METADATA_KEYS
            .iter()
            .position(|candidate| *candidate == key)
        else {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata has unknown key `{key}`"
            )));
        };
        let value_bytes = value.len();
        if key == "gymnasium_rs.dataset_metadata" {
            let mut json_budget = JsonBudget::default();
            scan_json_payload(
                value,
                limits,
                batch_index,
                None,
                "dataset_metadata",
                false,
                &mut json_budget,
            )?;
        } else if value_bytes > limits.max_string_bytes() {
            return Err(arrow_limit_error(
                DatasetLimit::StringBytes,
                to_u64_saturating(limits.max_string_bytes()),
                to_u64_saturating(value_bytes),
                batch_index,
                None,
            ));
        }
        let bit = 1_u8 << key_index;
        if seen & bit != 0 {
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata repeats key `{key}`"
            )));
        }
        seen |= bit;
    }
    if require_exact {
        let expected = (1_u8 << ARROW_METADATA_KEYS.len()) - 1;
        if seen != expected {
            let missing = ARROW_METADATA_KEYS
                .iter()
                .enumerate()
                .find_map(|(index, key)| (seen & (1_u8 << index) == 0).then_some(*key))
                .unwrap_or("unknown");
            return Err(GymnasiumError::ValueError(format!(
                "Arrow IPC {scope} metadata is missing key `{missing}`"
            )));
        }
    }
    Ok(())
}

pub(super) fn arrow_columns(schema: &Schema) -> Vec<ArrowColumnSummary> {
    schema
        .fields()
        .iter()
        .map(|field| ArrowColumnSummary {
            name: field.name().clone(),
            data_type: field.data_type().clone(),
            nullable: field.is_nullable(),
        })
        .collect()
}

/// Rejects Arrow schema metadata whose flattened keys disagree with the
/// complete serialized [`DatasetMetadata`] record.
pub(super) fn validate_arrow_metadata_consistency(
    schema: &Schema,
    limits: &DatasetLimits,
    batch_index: Option<usize>,
) -> GymnasiumResult<()> {
    let metadata = schema.metadata();
    let complete = metadata
        .get("gymnasium_rs.dataset_metadata")
        .ok_or_else(|| {
            arrow_schema_error(
                batch_index,
                "Missing gymnasium_rs.dataset_metadata metadata",
            )
        })?;
    let mut json_budget = JsonBudget::default();
    scan_json_payload(
        complete,
        limits,
        batch_index,
        None,
        "dataset_metadata",
        false,
        &mut json_budget,
    )?;
    let complete: DatasetMetadata = serde_json::from_str(complete).map_err(|err| {
        arrow_schema_error(
            batch_index,
            format!("Invalid gymnasium_rs.dataset_metadata metadata: {err}"),
        )
    })?;

    for (key, expected) in [
        ("gymnasium_rs.dataset_name", complete.name().to_string()),
        ("gymnasium_rs.env_id", complete.env_id().to_string()),
        (
            "gymnasium_rs.schema_version",
            complete.schema_version().to_string(),
        ),
        (
            "gymnasium_rs.created_unix_seconds",
            complete.created_unix_seconds().to_string(),
        ),
    ] {
        let actual = metadata
            .get(key)
            .ok_or_else(|| arrow_schema_error(batch_index, format!("Missing {key} metadata")))?;
        if actual != &expected {
            return Err(arrow_schema_error(
                batch_index,
                format!(
                    "Arrow metadata `{key}` value `{actual}` does not match `{expected}` from the complete gymnasium_rs.dataset_metadata record"
                ),
            ));
        }
    }
    Ok(())
}

/// Physical type of one canonical column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColumnType {
    UInt64,
    Utf8,
    Float64,
    Boolean,
}

impl ColumnType {
    pub(super) fn data_type(self) -> DataType {
        match self {
            Self::UInt64 => DataType::UInt64,
            Self::Utf8 => DataType::Utf8,
            Self::Float64 => DataType::Float64,
            Self::Boolean => DataType::Boolean,
        }
    }

    /// IPC buffers per field: validity plus values, and offsets for Utf8.
    pub(super) const fn buffer_count(self) -> usize {
        match self {
            Self::Utf8 => 3,
            Self::UInt64 | Self::Float64 | Self::Boolean => 2,
        }
    }
}

/// The row type whose cells a column may populate; rows of the other type
/// must hold null there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ColumnRole {
    Common,
    Reset,
    Transition,
}

/// One canonical Arrow column.
pub(super) struct ColumnSpec {
    pub(super) name: &'static str,
    pub(super) ty: ColumnType,
    pub(super) nullable: bool,
    pub(super) role: ColumnRole,
    /// A short label column held to `max_string_bytes`, unlike JSON payloads.
    pub(super) bounded_string: bool,
}

const fn column_spec(
    name: &'static str,
    ty: ColumnType,
    nullable: bool,
    role: ColumnRole,
    bounded_string: bool,
) -> ColumnSpec {
    ColumnSpec {
        name,
        ty,
        nullable,
        role,
        bounded_string,
    }
}

/// The canonical Arrow trajectory columns, in schema order. Every schema,
/// descriptor, encoder and row-validation rule derives from this table.
pub(super) const COLUMNS: [ColumnSpec; 18] = {
    use ColumnRole::{Common, Reset, Transition};
    use ColumnType::{Boolean, Float64, UInt64, Utf8};
    [
        column_spec("episode_index", UInt64, false, Common, false),
        column_spec("step_index", UInt64, true, Transition, false),
        column_spec("row_type", Utf8, false, Common, true),
        column_spec("worker_index", UInt64, true, Common, false),
        column_spec("auto_reset_mode", Utf8, false, Common, true),
        column_spec("reset_observation_shape", Utf8, true, Reset, false),
        column_spec("reset_observation_values", Utf8, true, Reset, false),
        column_spec("reset_info", Utf8, true, Reset, false),
        column_spec("reward", Float64, true, Transition, false),
        column_spec("terminated", Boolean, true, Transition, false),
        column_spec("truncated", Boolean, true, Transition, false),
        column_spec("observation_shape", Utf8, true, Transition, false),
        column_spec("observation_values", Utf8, true, Transition, false),
        column_spec("action_shape", Utf8, true, Transition, false),
        column_spec("action_values", Utf8, true, Transition, false),
        column_spec("final_observation_shape", Utf8, true, Transition, false),
        column_spec("final_observation_values", Utf8, true, Transition, false),
        column_spec("info", Utf8, true, Transition, false),
    ]
};

pub(super) const EPISODE_INDEX: usize = 0;
pub(super) const STEP_INDEX: usize = 1;
pub(super) const ROW_TYPE: usize = 2;
pub(super) const WORKER_INDEX: usize = 3;
pub(super) const AUTO_RESET_MODE: usize = 4;
pub(super) const RESET_OBSERVATION_SHAPE: usize = 5;
pub(super) const RESET_OBSERVATION_VALUES: usize = 6;
pub(super) const RESET_INFO: usize = 7;
pub(super) const REWARD: usize = 8;
pub(super) const TERMINATED: usize = 9;
pub(super) const TRUNCATED: usize = 10;
pub(super) const OBSERVATION_SHAPE: usize = 11;
pub(super) const OBSERVATION_VALUES: usize = 12;
pub(super) const ACTION_SHAPE: usize = 13;
pub(super) const ACTION_VALUES: usize = 14;
pub(super) const FINAL_OBSERVATION_SHAPE: usize = 15;
pub(super) const FINAL_OBSERVATION_VALUES: usize = 16;
pub(super) const INFO: usize = 17;

/// Name of the canonical column at `index`.
pub(super) const fn column_name(index: usize) -> &'static str {
    COLUMNS[index].name
}

pub(super) fn arrow_metadata<O, A, R>(
    batch: &TrajectoryBatch<O, A, R>,
) -> GymnasiumResult<HashMap<String, String>> {
    validate_dataset_metadata_version(batch.metadata(), None)?;
    let complete_metadata = serde_json::to_string(batch.metadata()).map_err(|err| {
        GymnasiumError::ValueError(format!("Failed to serialize Arrow metadata: {err}"))
    })?;
    Ok(HashMap::from([
        (
            "gymnasium_rs.schema_version".to_string(),
            batch.metadata().schema_version().to_string(),
        ),
        (
            "gymnasium_rs.dataset_name".to_string(),
            batch.metadata().name().to_string(),
        ),
        (
            "gymnasium_rs.env_id".to_string(),
            batch.metadata().env_id().to_string(),
        ),
        (
            "gymnasium_rs.created_unix_seconds".to_string(),
            batch.metadata().created_unix_seconds().to_string(),
        ),
        (
            "gymnasium_rs.arrow_schema".to_string(),
            "experimental".to_string(),
        ),
        (
            "gymnasium_rs.dataset_metadata".to_string(),
            complete_metadata,
        ),
    ]))
}

#[cfg(test)]
mod column_tests {
    use super::*;

    #[test]
    fn canonical_column_table_is_self_consistent() {
        for (index, column) in COLUMNS.iter().enumerate() {
            assert!(
                column.nullable || column.role == ColumnRole::Common,
                "role-gated column `{}` must be nullable",
                column.name
            );
            assert!(
                !column.bounded_string || column.ty == ColumnType::Utf8,
                "bounded column `{}` must be Utf8",
                column.name
            );
            assert!(
                COLUMNS[..index]
                    .iter()
                    .all(|other| other.name != column.name),
                "duplicate column `{}`",
                column.name
            );
        }
        let named = [
            (EPISODE_INDEX, "episode_index"),
            (STEP_INDEX, "step_index"),
            (ROW_TYPE, "row_type"),
            (WORKER_INDEX, "worker_index"),
            (AUTO_RESET_MODE, "auto_reset_mode"),
            (RESET_OBSERVATION_SHAPE, "reset_observation_shape"),
            (RESET_OBSERVATION_VALUES, "reset_observation_values"),
            (RESET_INFO, "reset_info"),
            (REWARD, "reward"),
            (TERMINATED, "terminated"),
            (TRUNCATED, "truncated"),
            (OBSERVATION_SHAPE, "observation_shape"),
            (OBSERVATION_VALUES, "observation_values"),
            (ACTION_SHAPE, "action_shape"),
            (ACTION_VALUES, "action_values"),
            (FINAL_OBSERVATION_SHAPE, "final_observation_shape"),
            (FINAL_OBSERVATION_VALUES, "final_observation_values"),
            (INFO, "info"),
        ];
        assert_eq!(named.len(), COLUMNS.len());
        for (index, name) in named {
            assert_eq!(column_name(index), name);
        }
    }
}
