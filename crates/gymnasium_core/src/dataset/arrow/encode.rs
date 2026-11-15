//! Trajectory batch to Arrow record batch encoding.

use super::schema;
use super::schema::{
    ACTION_SHAPE, ACTION_VALUES, AUTO_RESET_MODE, EPISODE_INDEX, FINAL_OBSERVATION_SHAPE,
    FINAL_OBSERVATION_VALUES, INFO, OBSERVATION_SHAPE, OBSERVATION_VALUES, RESET_INFO,
    RESET_OBSERVATION_SHAPE, RESET_OBSERVATION_VALUES, REWARD, ROW_TYPE, STEP_INDEX, TERMINATED,
    TRUNCATED, WORKER_INDEX,
};
use crate::backend::DType;
use crate::dataset::TrajectoryBatch;
use crate::dataset::finite_json::Finite;
use crate::{GymnasiumError, GymnasiumResult};
use arrow_array::builder::StringBuilder;
use arrow_array::{ArrayRef, BooleanArray, Float64Array, RecordBatch, UInt64Array};
use arrow_schema::Schema;
use std::str;
use std::sync::Arc;

/// Arrow's `Utf8` type addresses one column's bytes with `i32` offsets.
const ARROW_UTF8_MAX_COLUMN_BYTES: usize = i32::MAX as usize;

/// Builds a `Utf8` column, refusing one whose bytes overflow the offset range,
/// where `StringArray`'s constructors would panic instead.
fn string_column<S: AsRef<str>>(
    name: &str,
    values: impl IntoIterator<Item = Option<S>>,
    max_bytes: usize,
) -> GymnasiumResult<ArrayRef> {
    let mut builder = StringBuilder::new();
    let mut bytes = 0_usize;
    for value in values {
        if let Some(value) = value {
            let value = value.as_ref();
            bytes = bytes
                .checked_add(value.len())
                .filter(|&total| total <= max_bytes)
                .ok_or_else(|| utf8_column_overflow(name, max_bytes))?;
            builder.append_value(value);
        } else {
            builder.append_null();
        }
    }
    Ok(Arc::new(builder.finish()))
}

fn utf8_column_overflow(name: &str, max_bytes: usize) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Arrow `{name}` column exceeds the {max_bytes}-byte Utf8 offset range; \
         write the episodes in smaller batches"
    ))
}

/// A `Utf8` column of JSON payloads, each serialized through one reused buffer
/// straight into the column rather than into a `String` per cell that the
/// array then copies.
///
/// The text, the null cells and [`string_column`]'s offset-range refusal are
/// unchanged. A column that overflows stops taking values but keeps
/// serializing, and reports the overflow only from [`Self::finish`], so a
/// serialization failure in any row still comes first and overflows are
/// reported in column order.
struct JsonColumn {
    name: &'static str,
    builder: StringBuilder,
    bytes: usize,
    max_bytes: usize,
    overflowed: bool,
}

impl JsonColumn {
    fn new(name: &'static str, rows: usize, max_bytes: usize) -> Self {
        Self {
            name,
            builder: StringBuilder::with_capacity(rows, 0),
            bytes: 0,
            max_bytes,
            overflowed: false,
        }
    }

    fn push_null(&mut self) {
        if !self.overflowed {
            self.builder.append_null();
        }
    }

    fn push_json<T: serde::Serialize>(
        &mut self,
        value: T,
        scratch: &mut Vec<u8>,
    ) -> GymnasiumResult<()> {
        scratch.clear();
        serde_json::to_writer(&mut *scratch, &Finite(&value)).map_err(|err| {
            GymnasiumError::ValueError(format!("Failed to serialize Arrow field: {err}"))
        })?;
        let json = str::from_utf8(scratch).map_err(|err| {
            GymnasiumError::ValueError(format!("Serialized Arrow field is not UTF-8: {err}"))
        })?;
        match self
            .bytes
            .checked_add(json.len())
            .filter(|&total| total <= self.max_bytes)
        {
            Some(total) if !self.overflowed => {
                self.bytes = total;
                self.builder.append_value(json);
            }
            _ => self.overflowed = true,
        }
        Ok(())
    }

    fn finish(mut self) -> GymnasiumResult<ArrayRef> {
        if self.overflowed {
            return Err(utf8_column_overflow(self.name, self.max_bytes));
        }
        Ok(Arc::new(self.builder.finish()))
    }
}

fn reserve_arrow_column<T>(capacity: usize, name: &str) -> GymnasiumResult<Vec<T>> {
    let mut values = Vec::new();
    values.try_reserve_exact(capacity).map_err(|error| {
        GymnasiumError::ValueError(format!(
            "Failed to reserve Arrow `{name}` column for {capacity} rows: {error}"
        ))
    })?;
    Ok(values)
}

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + serde::Serialize,
    A: DType + serde::Serialize,
    R: Copy + Into<f64>,
{
    /// Encodes this batch as one Arrow record batch: one reset row per episode
    /// followed by its transition rows.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the dataset schema version is
    /// unsupported, metadata or a JSON payload cannot be serialized (including a
    /// non-finite float in a JSON column), the row count or an index overflows,
    /// a column cannot be allocated, a JSON column exceeds Arrow's `Utf8` offset
    /// range, or Arrow rejects the assembled columns.
    pub fn to_arrow_record_batch(&self) -> GymnasiumResult<RecordBatch> {
        self.to_arrow_record_batch_with_schema(Arc::new(schema::arrow_schema(self)?))
    }

    pub(super) fn to_arrow_record_batch_with_schema(
        &self,
        schema: Arc<Schema>,
    ) -> GymnasiumResult<RecordBatch> {
        let row_count = self
            .episodes()
            .iter()
            .try_fold(0_usize, |count, episode| {
                count.checked_add(episode.len().checked_add(1)?)
            })
            .ok_or_else(|| {
                GymnasiumError::ValueError("Arrow trajectory row count overflows usize".to_string())
            })?;
        let json_column = |name| JsonColumn::new(name, row_count, ARROW_UTF8_MAX_COLUMN_BYTES);
        let mut scratch = Vec::new();
        let mut episode_indices =
            reserve_arrow_column(row_count, schema::column_name(EPISODE_INDEX))?;
        let mut step_indices = reserve_arrow_column(row_count, schema::column_name(STEP_INDEX))?;
        let mut row_types = reserve_arrow_column(row_count, schema::column_name(ROW_TYPE))?;
        let mut worker_indices =
            reserve_arrow_column(row_count, schema::column_name(WORKER_INDEX))?;
        let mut auto_reset_modes =
            reserve_arrow_column(row_count, schema::column_name(AUTO_RESET_MODE))?;
        let mut reset_observation_shapes =
            json_column(schema::column_name(RESET_OBSERVATION_SHAPE));
        let mut reset_observation_values =
            json_column(schema::column_name(RESET_OBSERVATION_VALUES));
        let mut reset_infos = json_column(schema::column_name(RESET_INFO));
        let mut rewards = reserve_arrow_column(row_count, schema::column_name(REWARD))?;
        let mut terminated = reserve_arrow_column(row_count, schema::column_name(TERMINATED))?;
        let mut truncated = reserve_arrow_column(row_count, schema::column_name(TRUNCATED))?;
        let mut observation_shapes = json_column(schema::column_name(OBSERVATION_SHAPE));
        let mut observation_values = json_column(schema::column_name(OBSERVATION_VALUES));
        let mut action_shapes = json_column(schema::column_name(ACTION_SHAPE));
        let mut action_values = json_column(schema::column_name(ACTION_VALUES));
        let mut final_observation_shapes =
            json_column(schema::column_name(FINAL_OBSERVATION_SHAPE));
        let mut final_observation_values =
            json_column(schema::column_name(FINAL_OBSERVATION_VALUES));
        let mut infos = json_column(schema::column_name(INFO));

        for (episode_index, episode) in self.episodes().iter().enumerate() {
            let episode_index = u64::try_from(episode_index).map_err(|_| {
                GymnasiumError::ValueError(
                    "Arrow trajectory episode index does not fit in u64".to_string(),
                )
            })?;
            let worker_index = episode
                .worker_index()
                .map(u64::try_from)
                .transpose()
                .map_err(|_| {
                    GymnasiumError::ValueError(
                        "Arrow trajectory worker index does not fit in u64".to_string(),
                    )
                })?;
            episode_indices.push(episode_index);
            step_indices.push(None);
            row_types.push("reset");
            worker_indices.push(worker_index);
            auto_reset_modes.push(episode.auto_reset_mode().wire_name());
            reset_observation_shapes
                .push_json(episode.reset().observation().shape(), &mut scratch)?;
            reset_observation_values
                .push_json(episode.reset().observation().values(), &mut scratch)?;
            reset_infos.push_json(episode.reset().info(), &mut scratch)?;
            rewards.push(None);
            terminated.push(None);
            truncated.push(None);
            observation_shapes.push_null();
            observation_values.push_null();
            action_shapes.push_null();
            action_values.push_null();
            final_observation_shapes.push_null();
            final_observation_values.push_null();
            infos.push_null();

            for (step_index, transition) in episode.transitions().iter().enumerate() {
                let step_index = u64::try_from(step_index).map_err(|_| {
                    GymnasiumError::ValueError(
                        "Arrow trajectory step index does not fit in u64".to_string(),
                    )
                })?;
                episode_indices.push(episode_index);
                step_indices.push(Some(step_index));
                row_types.push("transition");
                worker_indices.push(worker_index);
                auto_reset_modes.push(episode.auto_reset_mode().wire_name());
                reset_observation_shapes.push_null();
                reset_observation_values.push_null();
                reset_infos.push_null();
                rewards.push(Some((*transition.reward()).into()));
                terminated.push(Some(transition.terminated()));
                truncated.push(Some(transition.truncated()));
                observation_shapes.push_json(transition.observation().shape(), &mut scratch)?;
                observation_values.push_json(transition.observation().values(), &mut scratch)?;
                action_shapes.push_json(transition.action().shape(), &mut scratch)?;
                action_values.push_json(transition.action().values(), &mut scratch)?;

                if let Some(final_observation) = transition.final_observation() {
                    final_observation_shapes.push_json(final_observation.shape(), &mut scratch)?;
                    final_observation_values.push_json(final_observation.values(), &mut scratch)?;
                } else {
                    final_observation_shapes.push_null();
                    final_observation_values.push_null();
                }

                infos.push_json(transition.info(), &mut scratch)?;
            }
        }

        let arrays: Vec<ArrayRef> = vec![
            Arc::new(UInt64Array::from(episode_indices)),
            Arc::new(UInt64Array::from(step_indices)),
            string_column(
                schema::column_name(ROW_TYPE),
                row_types.into_iter().map(Some),
                ARROW_UTF8_MAX_COLUMN_BYTES,
            )?,
            Arc::new(UInt64Array::from(worker_indices)),
            string_column(
                schema::column_name(AUTO_RESET_MODE),
                auto_reset_modes.into_iter().map(Some),
                ARROW_UTF8_MAX_COLUMN_BYTES,
            )?,
            reset_observation_shapes.finish()?,
            reset_observation_values.finish()?,
            reset_infos.finish()?,
            Arc::new(Float64Array::from(rewards)),
            Arc::new(BooleanArray::from(terminated)),
            Arc::new(BooleanArray::from(truncated)),
            observation_shapes.finish()?,
            observation_values.finish()?,
            action_shapes.finish()?,
            action_values.finish()?,
            final_observation_shapes.finish()?,
            final_observation_values.finish()?,
            infos.finish()?,
        ];

        RecordBatch::try_new(schema, arrays)
            .map_err(|err| GymnasiumError::ValueError(format!("Invalid Arrow batch: {err}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow_array::StringArray;

    /// A JSON column holds exactly the text and nulls of `StringArray` built from one
    /// `serde_json::to_string` per cell, and keeps `string_column`'s byte accounting.
    #[test]
    fn a_json_column_matches_a_string_array_of_serialized_cells() {
        use arrow_array::Array;

        let cells = [
            Some(vec![1.5_f64, -0.0]),
            None,
            Some(Vec::new()),
            Some(vec![1e300]),
        ];
        let mut column = JsonColumn::new("info", cells.len(), ARROW_UTF8_MAX_COLUMN_BYTES);
        let mut scratch = Vec::new();
        for cell in &cells {
            match cell {
                Some(values) => column
                    .push_json(values, &mut scratch)
                    .expect("serialize a JSON column cell"),
                None => column.push_null(),
            }
        }
        let expected = cells
            .iter()
            .map(|cell| {
                cell.as_ref().map(|values| {
                    serde_json::to_string(values).expect("serialize expected JSON cell")
                })
            })
            .collect::<StringArray>();
        assert_eq!(
            column.finish().expect("finish the JSON column").to_data(),
            expected.to_data()
        );

        // `"abc"` and `"de"` total 9 bytes: a 9-byte limit holds them and 8 refuses the column,
        // but only at `finish`, after every cell has serialized.
        for (max_bytes, fits) in [(9, true), (8, false)] {
            let mut column = JsonColumn::new("info", 2, max_bytes);
            column
                .push_json("abc", &mut scratch)
                .expect("serialize first test cell");
            column
                .push_json("de", &mut scratch)
                .expect("serialize second test cell");
            let error = column
                .push_json(f64::NAN, &mut scratch)
                .unwrap_err()
                .to_string();
            assert!(error.contains("Failed to serialize Arrow field"), "{error}");
            match column.finish() {
                Ok(array) => assert!(fits && array.len() == 2),
                Err(error) => {
                    assert!(!fits);
                    assert!(
                        error.to_string().contains("`info` column exceeds"),
                        "{error}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_string_column_past_the_offset_range_is_an_error_not_a_panic() {
        use arrow_array::Array;

        let values = [Some("abc".to_string()), None, Some("de".to_string())];
        let column = string_column("info", values.clone(), 5)
            .expect("build a string column within its byte limit");
        let column = column
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("downcast the string column to StringArray");
        assert_eq!(
            column,
            &StringArray::from(vec![Some("abc"), None, Some("de")])
        );
        let error = string_column("info", values, 4).unwrap_err();
        assert!(
            error.to_string().contains("`info` column exceeds"),
            "{error}"
        );
    }
}
