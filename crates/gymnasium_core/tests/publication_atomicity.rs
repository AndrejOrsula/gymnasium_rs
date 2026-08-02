#![cfg(feature = "dataset")]

#[cfg(feature = "arrow")]
use gymnasium_core::dataset::TrajectoryWriter;
use gymnasium_core::dataset::{
    DatasetMetadata, Episode, JsonlTrajectoryReader, JsonlTrajectoryWriter, TrajectoryBatch,
};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::{
    fs,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug)]
struct FailingValue;

impl Serialize for FailingValue {
    fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        Err(serde::ser::Error::custom("injected serialization failure"))
    }
}

impl<'de> Deserialize<'de> for FailingValue {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let _ = i64::deserialize(deserializer)?;
        Ok(Self)
    }
}

fn unique_destination(extension: &str) -> PathBuf {
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "gymnasium-rs-publication-{}-{timestamp}.{extension}",
        std::process::id()
    ))
}

fn temporary_outputs(destination: &Path) -> Vec<PathBuf> {
    let parent = destination.parent().unwrap_or_else(|| Path::new("."));
    let file_name = destination.file_name().unwrap().to_string_lossy();
    let prefix = format!(".{file_name}.gymnasium-rs-");
    fs::read_dir(parent)
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(&prefix))
        })
        .collect()
}

fn empty_batch<O, A, R>() -> TrajectoryBatch<O, A, R> {
    TrajectoryBatch::new(DatasetMetadata::new("atomicity", "rs/test"), Vec::new())
}

fn failing_batch() -> TrajectoryBatch<FailingValue, i64, f64> {
    let value = serde_json::json!({
        "worker_index": null,
        "auto_reset_mode": "none",
        "reset": {
            "observation": {"shape": [1], "values": [0]},
            "info": {"values": {}}
        },
        "transitions": []
    });
    let episode: Episode<FailingValue, i64, f64> = serde_json::from_value(value).unwrap();
    TrajectoryBatch::new(DatasetMetadata::new("atomicity", "rs/test"), vec![episode])
}

#[test]
fn jsonl_create_replaces_only_after_finish_and_cleans_temp() {
    let destination = unique_destination("jsonl");
    fs::write(&destination, b"old destination").unwrap();
    let batch = empty_batch::<i64, i64, f64>();

    {
        let mut writer = JsonlTrajectoryWriter::create(&destination).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"old destination");
        assert_eq!(temporary_outputs(&destination).len(), 1);

        writer.write_batch(&batch).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"old destination");
        writer.finish().unwrap();
    }

    assert!(temporary_outputs(&destination).is_empty());
    let mut reader = JsonlTrajectoryReader::open(&destination).unwrap();
    assert_eq!(
        reader
            .next_batch::<i64, i64, f64>()
            .unwrap()
            .unwrap()
            .metadata()
            .name(),
        "atomicity"
    );
    assert!(reader.next_batch::<i64, i64, f64>().unwrap().is_none());
    fs::remove_file(destination).unwrap();
}

#[test]
fn jsonl_serialization_failure_preserves_destination_and_cleans_temp() {
    let destination = unique_destination("jsonl");
    fs::write(&destination, b"old destination").unwrap();

    let error = {
        let mut writer = JsonlTrajectoryWriter::create(&destination).unwrap();
        let error = writer.write_batch(&failing_batch()).unwrap_err();
        assert!(error.to_string().contains("injected serialization failure"));
        error
    };

    assert!(error.to_string().contains("destination was not published"));
    assert_eq!(fs::read(&destination).unwrap(), b"old destination");
    assert!(temporary_outputs(&destination).is_empty());
    fs::remove_file(destination).unwrap();
}

#[test]
fn jsonl_append_remains_nontransactional() {
    let destination = unique_destination("jsonl");
    let batch = empty_batch::<i64, i64, f64>();

    {
        let mut writer = JsonlTrajectoryWriter::append(&destination).unwrap();
        writer.write_batch(&batch).unwrap();
    }

    assert!(destination.exists());
    assert!(temporary_outputs(&destination).is_empty());
    fs::remove_file(destination).unwrap();
}

#[cfg(feature = "arrow")]
#[test]
fn arrow_serialization_failure_preserves_destination_and_cleans_temp() {
    let destination = unique_destination("arrow");
    fs::write(&destination, b"old destination").unwrap();

    let error = failing_batch().write_arrow_ipc(&destination).unwrap_err();

    assert!(error.to_string().contains("injected serialization failure"));
    assert!(error.to_string().contains("destination was not published"));
    assert_eq!(fs::read(&destination).unwrap(), b"old destination");
    assert!(temporary_outputs(&destination).is_empty());
    fs::remove_file(destination).unwrap();
}

#[cfg(feature = "arrow")]
#[test]
fn arrow_path_writer_replaces_only_after_finish() {
    use gymnasium_core::ArrowIpcTrajectoryWriter;

    let destination = unique_destination("arrow");
    fs::write(&destination, b"old destination").unwrap();
    let batch = empty_batch::<f32, usize, f32>();

    {
        let mut writer = ArrowIpcTrajectoryWriter::create(&destination, &batch).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"old destination");
        assert_eq!(temporary_outputs(&destination).len(), 1);
        writer.write_batch(&batch).unwrap();
        assert_eq!(fs::read(&destination).unwrap(), b"old destination");
        writer.finish().unwrap();
    }

    assert!(temporary_outputs(&destination).is_empty());
    let summary = gymnasium_core::summarize_arrow_ipc(&destination).unwrap();
    assert_eq!(summary.num_batches(), 1);
    fs::remove_file(destination).unwrap();
}

#[cfg(feature = "arrow")]
#[test]
fn multi_format_alias_is_rejected_before_any_publication() {
    use gymnasium_core::GymnasiumError;

    let destination = unique_destination("shared");
    fs::write(&destination, b"old destination").unwrap();
    let batch = empty_batch::<f32, usize, f32>();

    let error = batch
        .write_jsonl_and_arrow(Some(&destination), Some(&destination))
        .unwrap_err();
    match error {
        GymnasiumError::DatasetPublicationError {
            published_paths,
            failed_path,
            ..
        } => {
            assert!(published_paths.is_empty());
            assert!(failed_path.is_none());
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }
    assert_eq!(fs::read(&destination).unwrap(), b"old destination");
    assert!(temporary_outputs(&destination).is_empty());
    fs::remove_file(destination).unwrap();
}

#[cfg(feature = "arrow")]
#[test]
fn multi_format_failure_reports_already_published_path() {
    use gymnasium_core::GymnasiumError;

    let jsonl = unique_destination("jsonl");
    let missing_parent = unique_destination("missing-dir");
    let arrow = missing_parent.join("trajectory.arrow");
    let batch = empty_batch::<f32, usize, f32>();

    let error = batch
        .write_jsonl_and_arrow(Some(&jsonl), Some(&arrow))
        .unwrap_err();
    match error {
        GymnasiumError::DatasetPublicationError {
            published_paths,
            failed_path,
            ..
        } => {
            assert_eq!(published_paths, vec![jsonl.clone()]);
            assert_eq!(failed_path, Some(arrow));
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }

    let mut reader = JsonlTrajectoryReader::open(&jsonl).unwrap();
    assert!(reader.next_batch::<f32, usize, f32>().unwrap().is_some());
    fs::remove_file(jsonl).unwrap();
}
