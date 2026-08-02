use super::TrajectoryBatch;
use crate::{GymnasiumError, GymnasiumResult};
use std::{
    fs::{self, File, OpenOptions},
    io::{BufWriter, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Owns a not-yet-published output file.
///
/// The temporary file is created beside the destination so a successful
/// rename is an atomic replacement on the same filesystem. Dropping an
/// unpublished publisher removes the temporary file and leaves the existing
/// destination untouched.
pub(crate) struct AtomicFilePublisher {
    destination: PathBuf,
    temporary: PathBuf,
    sync_file: Option<File>,
    published: bool,
}

impl AtomicFilePublisher {
    pub(crate) fn create(path: impl AsRef<Path>) -> GymnasiumResult<(File, Self)> {
        let destination = path.as_ref().to_path_buf();
        preflight_output_paths(&[destination.as_path()])?;

        let parent = destination
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let file_name = destination.file_name().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Cannot publish dataset output `{}`: destination has no file name; destination was not published",
                destination.display()
            ))
        })?;

        let (temporary, file) = create_temporary_file(parent, file_name)?;
        let sync_file = match file.try_clone() {
            Ok(sync_file) => sync_file,
            Err(error) => {
                drop(file);
                remove_temporary_file(&temporary);
                return Err(not_published_error("clone temporary output", error));
            }
        };

        Ok((
            file,
            Self {
                destination,
                temporary,
                sync_file: Some(sync_file),
                published: false,
            },
        ))
    }

    pub(crate) fn publish(mut self) -> GymnasiumResult<()> {
        self.sync_file
            .take()
            .ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Temporary output sync handle was unavailable; destination was not published"
                        .to_string(),
                )
            })?
            .sync_all()
            .map_err(|error| not_published_error("sync temporary output", error))?;
        fs::rename(&self.temporary, &self.destination)
            .map_err(|error| not_published_error("atomically replace output", error))?;
        self.published = true;
        sync_parent_directory(&self.destination);
        Ok(())
    }

    pub(crate) fn abort(self) {
        drop(self);
    }
}

impl Drop for AtomicFilePublisher {
    fn drop(&mut self) {
        self.sync_file.take();
        if !self.published {
            remove_temporary_file(&self.temporary);
        }
    }
}

fn create_temporary_file(
    parent: &Path,
    file_name: &std::ffi::OsStr,
) -> GymnasiumResult<(PathBuf, File)> {
    let file_name = file_name.to_string_lossy();
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let process_id = std::process::id();

    for attempt in 0..128_u64 {
        let counter = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(
            ".{file_name}.gymnasium-rs-{process_id}-{timestamp}-{counter}-{attempt}.tmp"
        ));
        match OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(not_published_error("create temporary output", error));
            }
        }
    }

    Err(GymnasiumError::ValueError(format!(
        "Failed to create a unique temporary output beside `{}`; destination was not published",
        parent.display()
    )))
}

fn remove_temporary_file(path: &Path) {
    if let Err(error) = fs::remove_file(path) {
        if error.kind() != std::io::ErrorKind::NotFound {
            tracing::debug!(path = %path.display(), %error, "failed to clean up temporary dataset output");
        }
    }
}

fn sync_parent_directory(path: &Path) {
    #[cfg(unix)]
    {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        match File::open(parent) {
            Ok(directory) => {
                if let Err(error) = directory.sync_all() {
                    tracing::debug!(path = %parent.display(), %error, "failed to sync dataset output directory");
                }
            }
            Err(error) => {
                tracing::debug!(path = %parent.display(), %error, "failed to open dataset output directory for sync");
            }
        }
    }

    #[cfg(not(unix))]
    let _ = path;
}

fn not_published_error(operation: &str, error: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Failed to {operation}; destination was not published: {error}"
    ))
}

fn normalized_absolute_path(path: &Path) -> GymnasiumResult<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut normalized = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => normalized.push(prefix.as_os_str()),
            Component::RootDir => normalized.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    Ok(normalized)
}

fn path_identity(path: &Path) -> GymnasiumResult<PathBuf> {
    let normalized = normalized_absolute_path(path)?;
    if let Ok(canonical) = fs::canonicalize(&normalized) {
        return Ok(canonical);
    }

    if let (Some(parent), Some(file_name)) = (normalized.parent(), normalized.file_name()) {
        if let Ok(canonical_parent) = fs::canonicalize(parent) {
            return Ok(canonical_parent.join(file_name));
        }
    }
    Ok(normalized)
}

/// Reject output aliases before any output file is opened.
pub(crate) fn preflight_output_paths(paths: &[&Path]) -> GymnasiumResult<()> {
    let identities = paths
        .iter()
        .map(|path| path_identity(path))
        .collect::<GymnasiumResult<Vec<_>>>()?;

    for (index, identity) in identities.iter().enumerate() {
        if identities[index + 1..]
            .iter()
            .any(|other| other == identity)
        {
            return Err(GymnasiumError::ValueError(
                "Dataset output paths alias one another; no output was opened and no destination was published"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn finish_buffered_writer<W>(
    writer: &mut Option<BufWriter<W>>,
    publisher: &mut Option<AtomicFilePublisher>,
) -> GymnasiumResult<()>
where
    W: Write,
{
    let transactional = publisher.is_some();
    let Some(mut writer) = writer.take() else {
        return Err(GymnasiumError::ValueError(
            "Trajectory writer was already finished; destination publication was unchanged"
                .to_string(),
        ));
    };

    if let Err(error) = writer.flush() {
        drop(writer);
        if let Some(publisher) = publisher.take() {
            publisher.abort();
        }
        return Err(if transactional {
            not_published_error("flush trajectory output", error)
        } else {
            GymnasiumError::IoError(error)
        });
    }
    drop(writer);

    if let Some(publisher) = publisher.take() {
        publisher.publish()?;
    }
    Ok(())
}

pub(crate) fn fail_transactional_writer<W>(
    writer: &mut Option<BufWriter<W>>,
    publisher: &mut Option<AtomicFilePublisher>,
    error: GymnasiumError,
) -> GymnasiumError
where
    W: Write,
{
    if publisher.is_none() {
        return error;
    }
    drop(writer.take());
    if let Some(publisher) = publisher.take() {
        publisher.abort();
    }
    GymnasiumError::ValueError(format!("{error}; destination was not published"))
}

/// Writes trajectory batches to a serialization format.
///
/// A writer may receive multiple batches. Call [`finish`](Self::finish) after
/// the final batch so buffered or framed formats can complete their output.
/// Implementations own the wire-format details; callers only provide domain
/// [`TrajectoryBatch`] values. A format may reject a later batch when its
/// schema or metadata cannot share the stream established by the first batch.
/// Call `finish` exactly once; writing or finishing again after successful
/// finalization is outside the contract.
pub trait TrajectoryWriter<O, A, R> {
    /// Serializes one complete trajectory batch.
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>;

    /// Flushes or finalizes the serialized output.
    fn finish(&mut self) -> GymnasiumResult<()>;
}
