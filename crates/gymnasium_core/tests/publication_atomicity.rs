//! Regression tests for atomic dataset publication and cleanup.
#![cfg(feature = "dataset")]

#[cfg(feature = "arrow")]
use gymnasium_core::dataset::TrajectoryWriter;
use gymnasium_core::dataset::{
    DatasetMetadata, Episode, JsonlTrajectoryReader, JsonlTrajectoryWriter, TrajectoryBatch,
};
use serde::ser;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug)]
struct FailingValue;

impl Serialize for FailingValue {
    fn serialize<S>(&self, _serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        Err(ser::Error::custom("injected serialization failure"))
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
    static NEXT_PATH: AtomicU64 = AtomicU64::new(0);
    let sequence = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    env::temp_dir().join(format!(
        "gymnasium-rs-publication-{}-{timestamp}-{sequence}.{extension}",
        process::id()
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

    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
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

#[cfg(windows)]
#[test]
fn windows_replaces_existing_destination_with_movefileex() {
    let destination = unique_destination("jsonl");
    fs::write(&destination, b"old destination").unwrap();

    let mut writer = JsonlTrajectoryWriter::create(&destination).unwrap();
    writer.write_batch(&empty_batch::<i64, i64, f64>()).unwrap();
    writer.finish().unwrap();

    assert_ne!(fs::read(&destination).unwrap(), b"old destination");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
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
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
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
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
}

#[test]
fn jsonl_create_rejects_missing_parent_before_staging() {
    let parent = unique_destination("missing-parent");
    let destination = parent.join("trajectory.jsonl");

    let Err(error) = JsonlTrajectoryWriter::create(&destination) else {
        panic!("a missing output parent must be rejected")
    };

    assert!(error.to_string().contains("parent"), "{error}");
    assert!(error.to_string().contains("pre-exist"), "{error}");
    assert!(!parent.exists());
}

#[test]
fn public_preflight_rejects_missing_parent_before_any_output_is_opened() {
    let parent = unique_destination("public-missing-parent");
    let destination = parent.join("trajectory.jsonl");

    let error = gymnasium_core::preflight_output_paths(&[destination.as_path()]).unwrap_err();

    assert!(error.to_string().contains("parent"), "{error}");
    assert!(error.to_string().contains("pre-exist"), "{error}");
    assert!(!parent.exists());
}

#[cfg(unix)]
#[test]
fn jsonl_create_rejects_symlink_destination_without_following_or_staging() {
    use std::os::unix::fs::symlink;

    let destination = unique_destination("jsonl");
    let target = unique_destination("target");
    fs::write(&target, b"target contents").unwrap();
    symlink(&target, &destination).unwrap();

    let Err(error) = JsonlTrajectoryWriter::create(&destination) else {
        panic!("a symlink destination must be rejected")
    };

    assert!(error.to_string().contains("symlink"), "{error}");
    assert!(
        fs::symlink_metadata(&destination)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&target).unwrap(), b"target contents");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
    fs::remove_file(target).unwrap();
}

#[cfg(windows)]
#[test]
fn jsonl_create_rejects_reparse_destination_without_following_or_staging() {
    use std::os::windows::fs::symlink_file;

    let destination = unique_destination("jsonl");
    let target = unique_destination("target");
    fs::write(&target, b"target contents").unwrap();
    match symlink_file(&target, &destination) {
        Ok(()) => {}
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
            ) =>
        {
            eprintln!("skipping reparse-point regression: {error}");
            fs::remove_file(target).unwrap();
            return;
        }
        Err(error) => panic!("failed to create test reparse point: {error}"),
    }

    let error = match JsonlTrajectoryWriter::create(&destination) {
        Ok(_) => panic!("a reparse-point destination must be rejected"),
        Err(error) => error,
    };

    assert!(error.to_string().contains("reparse"), "{error}");
    assert_eq!(fs::read(&target).unwrap(), b"target contents");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
    fs::remove_file(target).unwrap();
}

#[cfg(unix)]
#[test]
fn jsonl_create_rejects_symlink_ancestor_before_dotdot_resolution() {
    use std::os::unix::fs::symlink;

    let root = unique_destination("path-root");
    let sandbox = root.join("sandbox");
    let outside = root.join("outside");
    fs::create_dir(&root).unwrap();
    fs::create_dir(&sandbox).unwrap();
    fs::create_dir(&outside).unwrap();
    symlink(&outside, sandbox.join("link")).unwrap();

    let destination = sandbox.join("link").join("..").join("victim.jsonl");
    let resolved_victim = root.join("victim.jsonl");
    fs::write(&resolved_victim, b"old victim").unwrap();

    let result = JsonlTrajectoryWriter::create(&destination);
    let error = match result {
        Ok(writer) => {
            drop(writer);
            panic!("a symlink ancestor followed by `..` must be rejected")
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains(".."), "{error}");
    assert_eq!(fs::read(&resolved_victim).unwrap(), b"old victim");
    fs::remove_file(resolved_victim).unwrap();
    fs::remove_file(sandbox.join("link")).unwrap();
    fs::remove_dir(outside).unwrap();
    fs::remove_dir(sandbox).unwrap();
    fs::remove_dir(root).unwrap();
}

#[cfg(unix)]
#[test]
fn jsonl_create_rejects_symlink_ancestor_without_following() {
    use std::os::unix::fs::symlink;

    let root = unique_destination("ancestor-root");
    let sandbox = root.join("sandbox");
    let outside = root.join("outside");
    let outside_nested = outside.join("nested");
    fs::create_dir(&root).unwrap();
    fs::create_dir(&sandbox).unwrap();
    fs::create_dir(&outside).unwrap();
    fs::create_dir(&outside_nested).unwrap();
    symlink(&outside, sandbox.join("link")).unwrap();

    let destination = sandbox.join("link").join("nested").join("victim.jsonl");
    let resolved_victim = outside_nested.join("victim.jsonl");
    fs::write(&resolved_victim, b"old victim").unwrap();

    let error = match JsonlTrajectoryWriter::create(&destination) {
        Ok(writer) => {
            drop(writer);
            panic!("a symlink ancestor must be rejected")
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains("symlink"), "{error}");
    assert_eq!(fs::read(&resolved_victim).unwrap(), b"old victim");
    fs::remove_file(resolved_victim).unwrap();
    fs::remove_file(sandbox.join("link")).unwrap();
    fs::remove_dir(outside_nested).unwrap();
    fs::remove_dir(outside).unwrap();
    fs::remove_dir(sandbox).unwrap();
    fs::remove_dir(root).unwrap();
}

#[cfg(unix)]
#[test]
fn jsonl_append_rejects_symlink_destination_without_following() {
    use std::os::unix::fs::symlink;

    let destination = unique_destination("append");
    let target = unique_destination("append-target");
    fs::write(&target, b"target contents").unwrap();
    symlink(&target, &destination).unwrap();

    let error = match JsonlTrajectoryWriter::append(&destination) {
        Ok(writer) => {
            drop(writer);
            panic!("append must reject a symlink destination")
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains("symlink"), "{error}");
    assert!(
        fs::symlink_metadata(&destination)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&target).unwrap(), b"target contents");
    fs::remove_file(destination).unwrap();
    fs::remove_file(target).unwrap();
}

#[cfg(unix)]
#[test]
fn unix_rejects_non_ascii_missing_names_before_staging() {
    let parent = unique_destination("unix-unicode-parent");
    fs::create_dir(&parent).unwrap();
    let destination = parent.join("trajectory-café.jsonl");

    let error = match JsonlTrajectoryWriter::create(&destination) {
        Ok(writer) => {
            drop(writer);
            panic!("non-ASCII missing names must be rejected conservatively")
        }
        Err(error) => error,
    };

    assert!(
        error.to_string().contains("normalization aliases"),
        "{error}"
    );
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_dir(parent).unwrap();
}

#[cfg(unix)]
#[test]
fn unix_missing_ascii_case_aliases_are_rejected_conservatively() {
    let parent = unique_destination("unix-case-parent");
    fs::create_dir(&parent).unwrap();
    let first = parent.join("trajectory.jsonl");
    let second = parent.join("TRAJECTORY.JSONL");

    let error =
        gymnasium_core::preflight_output_paths(&[first.as_path(), second.as_path()]).unwrap_err();

    assert!(error.to_string().contains("alias"), "{error}");
    assert!(!first.exists());
    assert!(!second.exists());
    fs::remove_dir(parent).unwrap();
}

#[cfg(windows)]
#[test]
fn windows_short_name_and_dos_device_aliases_are_rejected() {
    let parent = unique_destination("windows-alias-parent");
    fs::create_dir(&parent).unwrap();

    let long_name = parent.join("trajectory-long-output.jsonl");
    let short_name = parent.join("TRAJEC~1.JSONL");
    let error =
        gymnasium_core::preflight_output_paths(&[long_name.as_path(), short_name.as_path()])
            .unwrap_err();
    assert!(error.to_string().contains("short-name"), "{error}");
    assert!(!long_name.exists());
    assert!(!short_name.exists());

    for name in ["NUL .txt", "COM1 .rs", "CONIN$", "CONOUT$"] {
        let destination = parent.join(name);
        let error = gymnasium_core::preflight_output_paths(&[destination.as_path()]).unwrap_err();
        assert!(error.to_string().contains("reserved device"), "{error}");
        assert!(!destination.exists());
    }

    fs::remove_dir(parent).unwrap();
}

#[cfg(windows)]
#[test]
fn jsonl_append_rejects_reparse_destination_without_following() {
    use std::os::windows::fs::symlink_file;

    let destination = unique_destination("append");
    let target = unique_destination("append-target");
    fs::write(&target, b"target contents").unwrap();
    match symlink_file(&target, &destination) {
        Ok(()) => {}
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::PermissionDenied | std::io::ErrorKind::Unsupported
            ) =>
        {
            eprintln!("skipping append reparse-point regression: {error}");
            fs::remove_file(target).unwrap();
            return;
        }
        Err(error) => panic!("failed to create test reparse point: {error}"),
    }

    let error = match JsonlTrajectoryWriter::append(&destination) {
        Ok(writer) => {
            drop(writer);
            panic!("append must reject a reparse destination")
        }
        Err(error) => error,
    };

    assert!(error.to_string().contains("reparse"), "{error}");
    assert_eq!(fs::read(&target).unwrap(), b"target contents");
    fs::remove_file(destination).unwrap();
    fs::remove_file(target).unwrap();
}

#[cfg(all(windows, feature = "arrow"))]
#[test]
fn windows_missing_case_aliases_are_rejected_before_publication() {
    use gymnasium_core::GymnasiumError;

    let first = unique_destination("jsonl");
    let first_name = first.file_name().unwrap().to_string_lossy();
    let second = first.with_file_name(first_name.to_ascii_uppercase());
    assert_ne!(first, second);
    let batch = empty_batch::<f32, usize, f32>();

    let error = batch
        .write_jsonl_and_arrow(Some(&first), Some(&second))
        .unwrap_err();
    match error {
        GymnasiumError::DatasetPublicationError {
            published_paths,
            failed_path,
            ..
        } => {
            assert_eq!(published_paths, [] as [PathBuf; 0]);
            assert!(failed_path.is_none());
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }
    assert!(!first.exists());
    assert_eq!(temporary_outputs(&first), [] as [PathBuf; 0]);
}

#[cfg(all(windows, feature = "arrow"))]
#[test]
fn windows_trailing_dot_aliases_are_rejected_before_publication() {
    use gymnasium_core::GymnasiumError;

    let first = unique_destination("jsonl");
    let first_name = first.file_name().unwrap().to_string_lossy();
    let second = first.with_file_name(format!("{first_name}."));
    let batch = empty_batch::<f32, usize, f32>();

    let error = batch
        .write_jsonl_and_arrow(Some(&first), Some(&second))
        .unwrap_err();
    match error {
        GymnasiumError::DatasetPublicationError {
            published_paths,
            failed_path,
            source,
        } => {
            assert_eq!(published_paths, [] as [PathBuf; 0]);
            assert!(failed_path.is_none());
            assert!(source.to_string().contains("trailing"), "{source}");
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }
    assert!(!first.exists());
    assert_eq!(temporary_outputs(&first), [] as [PathBuf; 0]);
}

#[cfg(unix)]
#[test]
fn unpublished_temporary_output_is_owner_only_and_cleaned() {
    use std::os::unix::fs::PermissionsExt;

    let destination = unique_destination("jsonl");
    fs::write(&destination, b"old destination").unwrap();

    {
        let writer = JsonlTrajectoryWriter::create(&destination).unwrap();
        let temporary = temporary_outputs(&destination);
        assert_eq!(temporary.len(), 1);
        assert_eq!(
            fs::symlink_metadata(&temporary[0])
                .unwrap()
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        drop(writer);
    }

    assert_eq!(fs::read(&destination).unwrap(), b"old destination");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
}

#[cfg(unix)]
#[test]
fn target_symlink_created_during_write_is_rejected_without_replacement() {
    use std::os::unix::fs::symlink;

    let destination = unique_destination("jsonl");
    let target = unique_destination("target");
    fs::write(&destination, b"old destination").unwrap();
    fs::write(&target, b"target contents").unwrap();

    let mut writer = JsonlTrajectoryWriter::create(&destination).unwrap();
    writer.write_batch(&empty_batch::<i64, i64, f64>()).unwrap();
    fs::remove_file(&destination).unwrap();
    symlink(&target, &destination).unwrap();

    let error = writer.finish().unwrap_err();
    assert!(error.to_string().contains("symlink"), "{error}");
    assert!(
        fs::symlink_metadata(&destination)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read(&target).unwrap(), b"target contents");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
    fs::remove_file(target).unwrap();
}

#[cfg(any(unix, windows))]
#[test]
fn target_replacement_created_during_write_is_rejected() {
    let destination = unique_destination("jsonl");
    let replacement = unique_destination("replacement");
    fs::write(&destination, b"old destination").unwrap();
    fs::write(&replacement, b"replacement contents").unwrap();

    let mut writer = JsonlTrajectoryWriter::create(&destination).unwrap();
    writer.write_batch(&empty_batch::<i64, i64, f64>()).unwrap();
    fs::remove_file(&destination).unwrap();
    fs::rename(&replacement, &destination).unwrap();

    let error = writer.finish().unwrap_err();
    assert!(error.to_string().contains("target changed"), "{error}");
    assert_eq!(fs::read(&destination).unwrap(), b"replacement contents");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
}

#[cfg(all(any(unix, windows), feature = "arrow"))]
#[test]
fn hardlinked_outputs_are_rejected_before_any_publication() {
    use gymnasium_core::GymnasiumError;

    let first = unique_destination("jsonl");
    let second = unique_destination("arrow");
    fs::write(&first, b"old destination").unwrap();
    fs::hard_link(&first, &second).unwrap();
    let batch = empty_batch::<f32, usize, f32>();

    let error = batch
        .write_jsonl_and_arrow(Some(&first), Some(&second))
        .unwrap_err();
    match error {
        GymnasiumError::DatasetPublicationError {
            published_paths,
            failed_path,
            ..
        } => {
            assert_eq!(published_paths, [] as [PathBuf; 0]);
            assert!(failed_path.is_none());
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }
    assert_eq!(fs::read(&first).unwrap(), b"old destination");
    assert_eq!(fs::read(&second).unwrap(), b"old destination");
    assert_eq!(temporary_outputs(&first), [] as [PathBuf; 0]);
    assert_eq!(temporary_outputs(&second), [] as [PathBuf; 0]);
    fs::remove_file(first).unwrap();
    fs::remove_file(second).unwrap();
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
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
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

    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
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
            assert_eq!(published_paths, [] as [PathBuf; 0]);
            assert!(failed_path.is_none());
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }
    assert_eq!(fs::read(&destination).unwrap(), b"old destination");
    assert_eq!(temporary_outputs(&destination), [] as [PathBuf; 0]);
    fs::remove_file(destination).unwrap();
}

#[cfg(feature = "arrow")]
#[test]
fn multi_format_failure_reports_already_published_path() {
    use gymnasium_core::GymnasiumError;

    let jsonl = unique_destination("jsonl");
    let arrow = unique_destination("arrow-directory");
    fs::create_dir(&arrow).unwrap();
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
            assert_eq!(failed_path, Some(arrow.clone()));
        }
        other => panic!("expected structured publication error, got {other:?}"),
    }

    let mut reader = JsonlTrajectoryReader::open(&jsonl).unwrap();
    assert!(reader.next_batch::<f32, usize, f32>().unwrap().is_some());
    fs::remove_file(jsonl).unwrap();
    fs::remove_dir(arrow).unwrap();
}
