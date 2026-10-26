use super::TrajectoryBatch;
use crate::{GymnasiumError, GymnasiumResult};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
use std::os::unix::ffi::OsStrExt;
#[cfg(unix)]
use std::os::unix::fs::{MetadataExt, OpenOptionsExt, PermissionsExt};
#[cfg(windows)]
use std::os::windows::ffi::OsStrExt;
#[cfg(windows)]
use std::os::windows::fs::MetadataExt;

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Owns a not-yet-published output file.
///
/// The destination parent must already be a trusted, stable, real directory.
/// This owner does not protect against a caller or another actor changing that
/// directory concurrently. The temporary file is created beside the
/// destination with `create_new`, mode `0600` on Unix, and the trusted
/// parent's inherited ACL on Windows (no Unix-like `0600` claim). On Unix, the
/// staging file stays owner-only until publication, when it takes a replaced
/// destination's permission bits (`rwx` for owner, group and other; ownership
/// is not copied); a new destination is published at most owner read-write
/// (`0600`): the umask can narrow that mode but never widens it. On Unix,
/// `rename` provides atomic same-filesystem replacement. On Windows, the
/// publisher uses one same-directory OS replacement operation, but makes no
/// observer-atomicity or crash-atomicity claim. Paths containing `..`, and
/// paths with symlink/reparse ancestors or final targets, are rejected without
/// following or replacing them. Relative paths are converted to absolute
/// paths before staging, so a later current-directory change cannot redirect
/// the temporary file or replacement.
/// Dropping an unpublished publisher removes its temporary file and leaves the
/// existing destination untouched.
///
/// Publication flushes the writer, synchronizes the temporary file, checks
/// that the final target is still the one observed at creation, and then
/// performs a same-directory OS replacement operation. Unix uses `rename`;
/// Windows uses `MoveFileExW(MOVEFILE_REPLACE_EXISTING)`.
/// Unix additionally synchronizes the parent directory. If that final
/// synchronization fails, the output has already been published and the
/// returned [`GymnasiumError::DatasetPublicationDurabilityUnknown`] says that
/// parent-directory durability is unknown. Targets without Unix directory
/// synchronization support (including Windows) deliberately do not claim
/// crash durability for the parent directory.
pub(crate) struct AtomicFilePublisher {
    destination: PathBuf,
    temporary: PathBuf,
    parent_identity: ParentIdentity,
    target_identity: PathIdentity,
    sync_file: Option<File>,
    #[cfg(unix)]
    parent_directory: File,
    #[cfg(all(test, unix))]
    fail_parent_sync: bool,
    published: bool,
}

impl AtomicFilePublisher {
    pub(crate) fn create(path: impl AsRef<Path>) -> GymnasiumResult<(File, Self)> {
        let destination = absolute_output_path(path.as_ref())?;
        preflight_output_paths(&[destination.as_path()])?;

        let parent = output_parent(&destination);
        validate_parent_directory(parent)?;
        let parent_identity = parent_identity(parent)?;
        #[cfg(unix)]
        let parent_directory = File::open(parent)
            .map_err(|error| not_published_error("open dataset output parent directory", error))?;
        let file_name = destination.file_name().ok_or_else(|| {
            GymnasiumError::ValueError(format!(
                "Cannot publish dataset output `{}`: destination has no file name; destination was not published",
                destination.display()
            ))
        })?;
        let target_identity = path_identity(&destination)?;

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
                parent_identity,
                target_identity,
                sync_file: Some(sync_file),
                #[cfg(unix)]
                parent_directory,
                #[cfg(all(test, unix))]
                fail_parent_sync: false,
                published: false,
            },
        ))
    }

    pub(crate) fn publish(mut self) -> GymnasiumResult<()> {
        let sync_file = self.sync_file.take().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Temporary output sync handle was unavailable; destination was not published"
                    .to_string(),
            )
        })?;
        // Replacing a dataset must not change who can read it. The staging file stays
        // owner-only until its contents are complete; only then does it take the replaced
        // destination's permission bits.
        #[cfg(unix)]
        if let Ok(existing) = fs::symlink_metadata(&self.destination)
            && existing.is_file()
        {
            sync_file
                .set_permissions(fs::Permissions::from_mode(existing.mode() & 0o777))
                .map_err(|error| not_published_error("copy destination permissions", error))?;
        }
        sync_file
            .sync_all()
            .map_err(|error| not_published_error("sync temporary output", error))?;
        validate_destination_path(&self.destination)?;
        let parent = output_parent(&self.destination);
        validate_parent_directory(parent)?;
        let current_parent_identity = parent_identity(parent)?;
        if !self.parent_identity.same_target(&current_parent_identity) {
            return Err(parent_changed_error(&self.destination));
        }
        let current_target = path_identity(&self.destination)?;
        if !self.target_identity.same_target(&current_target) {
            return Err(target_changed_error(&self.destination));
        }
        replace_destination(&self.temporary, &self.destination)
            .map_err(|error| not_published_error("replace output", error))?;
        self.published = true;

        #[cfg(unix)]
        if let Err(error) = {
            #[cfg(test)]
            if self.fail_parent_sync {
                Err(std::io::Error::other(
                    "injected parent-directory sync failure",
                ))
            } else {
                self.parent_directory.sync_all()
            }
            #[cfg(not(test))]
            {
                self.parent_directory.sync_all()
            }
        } {
            return Err(published_durability_unknown_error(&self.destination, error));
        }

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
        let mut options = OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(unix)]
        options.mode(0o600);

        match options.open(&temporary) {
            Ok(file) => return Ok((temporary, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {}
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
    if let Err(error) = fs::remove_file(path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        tracing::debug!(path = ?path, ?error, "failed to clean up temporary dataset output");
    }
}

fn replace_destination(temporary: &Path, destination: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Storage::FileSystem::{MOVEFILE_REPLACE_EXISTING, MoveFileExW};

        let temporary = windows_wide_path(temporary)?;
        let destination = windows_wide_path(destination)?;
        // `std::fs::rename` retries ACCESS_DENIED with a POSIX-semantics handle rename, which can
        // replace read-only targets and change this publisher's one-shot failure behavior.
        // SAFETY: both vectors are owned, NUL-terminated UTF-16 paths and
        // remain alive for the duration of the synchronous API call.
        let replaced = unsafe {
            MoveFileExW(
                temporary.as_ptr(),
                destination.as_ptr(),
                MOVEFILE_REPLACE_EXISTING,
            )
        };
        if replaced == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(())
    }

    #[cfg(not(windows))]
    {
        fs::rename(temporary, destination)
    }
}

#[cfg(windows)]
fn windows_wide_path(path: &Path) -> std::io::Result<Vec<u16>> {
    let mut wide = path.as_os_str().encode_wide().collect::<Vec<_>>();
    if wide.contains(&0) {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "dataset output path contains an interior NUL",
        ));
    }
    wide.push(0);
    Ok(wide)
}

fn validate_parent_directory(parent: &Path) -> GymnasiumResult<()> {
    let metadata = fs::symlink_metadata(parent).map_err(|error| {
        parent_directory_error(parent, format_args!("could not be inspected: {error}"))
    })?;
    if is_link_or_reparse_point(&metadata) {
        return Err(parent_directory_error(
            parent,
            "must not be a symlink or reparse point",
        ));
    }
    if !metadata.file_type().is_dir() {
        return Err(parent_directory_error(parent, "is not a directory"));
    }
    Ok(())
}

fn parent_directory_error(parent: &Path, detail: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output: parent `{}` must be a pre-existing trusted, stable directory; {detail}; destination was not published",
        parent.display()
    ))
}

fn is_link_or_reparse_point(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink() || is_reparse_point(metadata)
}

#[cfg(windows)]
fn is_reparse_point(metadata: &fs::Metadata) -> bool {
    use windows_sys::Win32::Storage::FileSystem::FILE_ATTRIBUTE_REPARSE_POINT;

    // `symlink_metadata` keeps the final component unopened/followed, while
    // this catches junctions and other reparse points whose FileType is not
    // reported as a symlink.
    metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

#[cfg(not(windows))]
fn is_reparse_point(_metadata: &fs::Metadata) -> bool {
    false
}

fn not_published_error(operation: &str, error: impl std::fmt::Display) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Failed to {operation}; destination was not published: {error}"
    ))
}

fn target_changed_error(path: &Path) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: destination final target changed while output was staged; destination was not published",
        path.display()
    ))
}

fn parent_changed_error(path: &Path) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: destination parent changed while output was staged; destination was not published",
        path.display()
    ))
}

#[cfg(unix)]
fn published_durability_unknown_error(path: &Path, error: std::io::Error) -> GymnasiumError {
    GymnasiumError::DatasetPublicationDurabilityUnknown {
        path: path.to_path_buf(),
        source: Box::new(GymnasiumError::IoError(error)),
    }
}

fn absolute_output_path(path: &Path) -> GymnasiumResult<PathBuf> {
    #[cfg(windows)]
    validate_windows_path_aliases(path)?;

    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn output_parent(path: &Path) -> &Path {
    path.parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn normalized_absolute_path(path: &Path) -> GymnasiumResult<PathBuf> {
    let absolute = absolute_output_path(path)?;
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

#[derive(Clone, Debug, Eq, PartialEq)]
enum PathIdentity {
    // Targets without a filesystem identity fail closed before constructing this.
    #[cfg_attr(
        all(not(unix), not(windows)),
        expect(
            dead_code,
            reason = "existing identities are unavailable on this target"
        )
    )]
    Existing(ExistingPathIdentity),
    Missing(MissingPathIdentity),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ExistingPathIdentity {
    #[cfg(unix)]
    fs_identity: (u64, u64),
    #[cfg(windows)]
    windows_identity: (u32, u64),
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct MissingPathIdentity {
    parent: ParentIdentity,
    #[cfg(unix)]
    name: Vec<u8>,
    #[cfg(windows)]
    name: Vec<u16>,
    #[cfg(all(not(unix), not(windows)))]
    name: PathBuf,
}

#[derive(Clone, Debug, Eq, PartialEq)]
enum ParentIdentity {
    #[cfg(unix)]
    Filesystem((u64, u64)),
    #[cfg(windows)]
    Canonical(PathBuf),
    // `parent_identity` fails closed on these targets, so this is never constructed.
    #[cfg(all(not(unix), not(windows)))]
    #[expect(dead_code, reason = "parent identities are unavailable on this target")]
    Unsupported,
}

impl ParentIdentity {
    fn same_target(&self, other: &Self) -> bool {
        #[cfg(unix)]
        {
            self == other
        }
        #[cfg(windows)]
        {
            match (self, other) {
                (Self::Canonical(left), Self::Canonical(right)) => {
                    windows_paths_same_target(left, right)
                }
            }
        }
        #[cfg(all(not(unix), not(windows)))]
        {
            let _ = other;
            false
        }
    }
}

impl MissingPathIdentity {
    fn same_target(&self, other: &Self) -> bool {
        self.parent.same_target(&other.parent) && missing_names_same_target(&self.name, &other.name)
    }
}

impl PathIdentity {
    fn same_target(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Missing(left), Self::Missing(right)) => left.same_target(right),
            (Self::Existing(left), Self::Existing(right)) => {
                #[cfg(unix)]
                {
                    left.fs_identity == right.fs_identity
                }
                #[cfg(windows)]
                {
                    left.windows_identity == right.windows_identity
                }
                #[cfg(all(not(unix), not(windows)))]
                {
                    let _ = (left, right);
                    false
                }
            }
            _ => false,
        }
    }
}

#[cfg(windows)]
// Windows path identity is ordinal and case-insensitive; `Path` equality does
// not provide those comparison semantics.
fn windows_paths_same_target(left: &Path, right: &Path) -> bool {
    use windows_sys::Win32::Globalization::{CSTR_EQUAL, CompareStringOrdinal};

    let Ok(left_wide) = windows_wide_path(left) else {
        return left == right;
    };
    let Ok(right_wide) = windows_wide_path(right) else {
        return false;
    };
    // SAFETY: both vectors are owned, NUL-terminated UTF-16 strings. Passing
    // their lengths without the terminators keeps the comparison exact while
    // allowing Windows to apply its ordinal case-insensitive mapping.
    unsafe {
        CompareStringOrdinal(
            left_wide.as_ptr(),
            i32::try_from(left_wide.len() - 1).unwrap_or(i32::MAX),
            right_wide.as_ptr(),
            i32::try_from(right_wide.len() - 1).unwrap_or(i32::MAX),
            1,
        ) == CSTR_EQUAL
    }
}

#[cfg(windows)]
// Windows filename identity is ordinal and case-insensitive; `Path` equality
// does not provide those comparison semantics.
fn missing_names_same_target(left: &[u16], right: &[u16]) -> bool {
    use windows_sys::Win32::Globalization::{CSTR_EQUAL, CompareStringOrdinal};

    // SAFETY: both slices are owned UTF-16 strings without interior NULs.
    unsafe {
        CompareStringOrdinal(
            left.as_ptr(),
            i32::try_from(left.len()).unwrap_or(i32::MAX),
            right.as_ptr(),
            i32::try_from(right.len()).unwrap_or(i32::MAX),
            1,
        ) == CSTR_EQUAL
    }
}

#[cfg(unix)]
fn missing_names_same_target(left: &[u8], right: &[u8]) -> bool {
    left == right
}

#[cfg(all(not(unix), not(windows)))]
fn missing_names_same_target(left: &Path, right: &Path) -> bool {
    left == right
}

fn parent_identity(parent: &Path) -> GymnasiumResult<ParentIdentity> {
    #[cfg(unix)]
    {
        let metadata = fs::symlink_metadata(parent).map_err(|error| {
            not_published_error("identify dataset output parent directory", error)
        })?;
        Ok(ParentIdentity::Filesystem((metadata.dev(), metadata.ino())))
    }

    #[cfg(windows)]
    {
        let canonical = fs::canonicalize(parent).map_err(|error| {
            not_published_error("identify dataset output parent directory", error)
        })?;
        Ok(ParentIdentity::Canonical(canonical))
    }

    #[cfg(all(not(unix), not(windows)))]
    {
        let _ = parent;
        Err(unsupported_identity_error(
            parent,
            "the target does not expose a filesystem identity",
        ))
    }
}

fn unsupported_identity_error(path: &Path, detail: &str) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot prove dataset output identity for `{}`: {detail}; destination was not published",
        path.display()
    ))
}

#[cfg(unix)]
fn normalized_missing_name(name: &std::ffi::OsStr, path: &Path) -> GymnasiumResult<Vec<u8>> {
    let bytes = name.as_bytes();
    if !bytes.is_ascii() {
        return Err(unsupported_identity_error(
            path,
            "non-ASCII missing names may have filesystem normalization aliases",
        ));
    }
    Ok(bytes.iter().map(u8::to_ascii_lowercase).collect())
}

#[cfg(windows)]
fn normalized_missing_name(name: &std::ffi::OsStr, path: &Path) -> GymnasiumResult<Vec<u16>> {
    let wide = name.encode_wide().collect::<Vec<_>>();
    if wide.iter().any(|unit| *unit > 0x7f) {
        return Err(unsupported_identity_error(
            path,
            "non-ASCII missing names may have filesystem normalization aliases",
        ));
    }
    Ok(wide)
}

#[cfg(all(not(unix), not(windows)))]
fn normalized_missing_name(name: &std::ffi::OsStr, path: &Path) -> GymnasiumResult<PathBuf> {
    let _ = name;
    Err(unsupported_identity_error(
        path,
        "missing output aliases cannot be resolved on this target",
    ))
}

fn path_identity(path: &Path) -> GymnasiumResult<PathIdentity> {
    let normalized = normalized_absolute_path(path)?;
    match fs::symlink_metadata(&normalized) {
        Ok(metadata) => {
            if is_link_or_reparse_point(&metadata) {
                return Err(symlink_destination_error(&normalized));
            }
            #[cfg(all(not(unix), not(windows)))]
            return Err(unsupported_identity_error(
                &normalized,
                "existing target identity is unavailable on this target",
            ));
            #[cfg(any(unix, windows))]
            return Ok(PathIdentity::Existing(ExistingPathIdentity {
                #[cfg(unix)]
                fs_identity: (metadata.dev(), metadata.ino()),
                #[cfg(windows)]
                windows_identity: windows_file_identity(&normalized)?,
            }));
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(not_published_error("inspect output destination", error));
        }
    }

    let parent = normalized.parent().ok_or_else(|| {
        unsupported_identity_error(
            &normalized,
            "the missing destination has no identifiable parent directory",
        )
    })?;
    let file_name = normalized.file_name().ok_or_else(|| {
        unsupported_identity_error(
            &normalized,
            "the missing destination has no identifiable final name",
        )
    })?;
    Ok(PathIdentity::Missing(MissingPathIdentity {
        parent: parent_identity(parent)?,
        name: normalized_missing_name(file_name, &normalized)?,
    }))
}

#[cfg(windows)]
fn windows_file_identity(path: &Path) -> GymnasiumResult<(u32, u64)> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, GetFileInformationByHandle,
    };

    let file = File::open(path).map_err(|error| {
        not_published_error("open existing dataset destination for identity", error)
    })?;
    // The safe Windows MetadataExt volume and file-index accessors are unstable at MSRV 1.95.
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle is valid for the lifetime of `file`, and the output
    // points to an initialized structure owned by this function.
    let succeeded =
        unsafe { GetFileInformationByHandle(file.as_raw_handle(), &raw mut information) };
    if succeeded == 0 {
        return Err(not_published_error(
            "identify existing dataset destination",
            std::io::Error::last_os_error(),
        ));
    }
    let file_index =
        (u64::from(information.nFileIndexHigh) << 32) | u64::from(information.nFileIndexLow);
    Ok((information.dwVolumeSerialNumber, file_index))
}

fn symlink_destination_error(path: &Path) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: destination final target is a symlink or reparse point; refusing to follow or replace it; destination was not published",
        path.display()
    ))
}

/// Reject output aliases before any output file is opened.
///
/// Existing files are compared by filesystem identity (device/inode on Unix,
/// volume/file index on Windows), so hard-linked destinations and existing
/// Windows short-name aliases are rejected as aliases even when their path
/// spellings differ. Missing paths are compared by physical parent identity
/// and a platform-specific final-name policy.
/// Windows uses ordinal case-insensitive names and rejects verbatim,
/// device-namespace, reserved-device (including `CONIN$` and `CONOUT$`),
/// alternate-data-stream, trailing-dot, trailing-space, and short-name (`~`)
/// aliases; non-ASCII missing names are rejected because filesystem
/// normalization aliases cannot be proved here. The short-name rejection is
/// conservative: a literal `~` in any path component is denied even when it
/// is not currently an 8.3 alias.
/// Unix accepts only ASCII missing names and compares them case-insensitively,
/// conservatively covering casefold filesystems; filesystems with additional
/// aliases (for example, network mounts) remain outside this contract.
/// Unsupported targets reject missing-name identity rather than making an
/// unproved claim.
pub(crate) fn preflight_output_paths(paths: &[&Path]) -> GymnasiumResult<()> {
    let destinations = pin_output_paths(paths)?;
    let identities = destinations
        .iter()
        .map(|destination| {
            validate_destination_path(destination)?;
            let parent = output_parent(destination);
            validate_parent_directory(parent)?;
            parent_identity(parent)?;
            path_identity(destination)
        })
        .collect::<GymnasiumResult<Vec<_>>>()?;

    for (index, identity) in identities.iter().enumerate() {
        if identities[index + 1..]
            .iter()
            .any(|other| identity.same_target(other))
        {
            return Err(GymnasiumError::ValueError(
                "Dataset output paths alias one another; no output was opened and no destination was published"
                    .to_string(),
            ));
        }
    }
    Ok(())
}

/// Pin a set of output paths against one current-working-directory snapshot.
///
/// Relative paths are returned as absolute paths, preserving their user order;
/// absolute paths are copied unchanged. This helper performs no filesystem
/// identity checks. Call [`preflight_output_paths`] with the returned paths
/// before opening any output so later current-directory changes cannot redirect
/// a multi-output operation.
pub(crate) fn pin_output_paths(paths: &[&Path]) -> GymnasiumResult<Vec<PathBuf>> {
    #[cfg(windows)]
    for path in paths {
        validate_windows_path_aliases(path)?;
    }

    let current_dir = if paths.iter().any(|path| !path.is_absolute()) {
        Some(std::env::current_dir()?)
    } else {
        None
    };
    paths
        .iter()
        .map(|path| {
            if path.is_absolute() {
                Ok((*path).to_path_buf())
            } else {
                current_dir
                    .as_ref()
                    .map(|current_dir| current_dir.join(path))
                    .ok_or_else(|| {
                        GymnasiumError::ValueError(
                            "Cannot pin relative dataset output without a current directory"
                                .to_string(),
                        )
                    })
            }
        })
        .collect()
}

/// Validate the path and parent used by a non-transactional direct writer.
/// The direct writer has no rollback once opened, so it shares the
/// transactional writer's no-link and trusted-parent preflight.
pub(crate) fn validate_direct_output_path(path: &Path) -> GymnasiumResult<PathBuf> {
    let path = absolute_output_path(path)?;
    validate_destination_path(&path)?;
    let parent = output_parent(&path);
    validate_parent_directory(parent)?;
    path_identity(&path).map(|_| path)
}

fn validate_destination_path(path: &Path) -> GymnasiumResult<()> {
    let absolute = absolute_output_path(path)?;
    if absolute
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(ambiguous_destination_path_error(path));
    }

    let mut current = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::Prefix(prefix) => current.push(prefix.as_os_str()),
            Component::RootDir => current.push(Path::new(std::path::MAIN_SEPARATOR_STR)),
            Component::CurDir => {}
            Component::ParentDir => unreachable!("parent components are rejected above"),
            Component::Normal(part) => {
                current.push(part);
                match fs::symlink_metadata(&current) {
                    Ok(metadata) if is_link_or_reparse_point(&metadata) => {
                        return Err(symlink_ancestor_error(&current));
                    }
                    Ok(_) => {}
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => break,
                    Err(error) => {
                        return Err(not_published_error("inspect dataset output path", error));
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn validate_windows_path_aliases(path: &Path) -> GymnasiumResult<()> {
    use std::path::Prefix;

    for component in path.components() {
        match component {
            Component::Prefix(prefix)
                if matches!(prefix.kind(), Prefix::Disk(_)) && !path.has_root() =>
            {
                return Err(windows_alias_error(
                    path,
                    "drive-relative paths have ambient current-directory semantics",
                ));
            }
            Component::Prefix(prefix)
                if matches!(
                    prefix.kind(),
                    Prefix::Verbatim(_)
                        | Prefix::VerbatimUNC(_, _)
                        | Prefix::VerbatimDisk(_)
                        | Prefix::DeviceNS(_)
                ) =>
            {
                return Err(windows_alias_error(
                    path,
                    "verbatim or device-namespace paths are unsupported",
                ));
            }
            Component::Normal(name) => {
                let wide = name.encode_wide().collect::<Vec<_>>();
                if wide.contains(&u16::from(b'~')) {
                    return Err(windows_alias_error(
                        path,
                        "short-name (`~`) aliases are unsupported",
                    ));
                }
                if wide
                    .last()
                    .is_some_and(|last| *last == u16::from(b'.') || *last == u16::from(b' '))
                {
                    return Err(windows_alias_error(
                        path,
                        "trailing dots or spaces have ambiguous Windows aliases",
                    ));
                }
                if wide.contains(&u16::from(b':')) {
                    return Err(windows_alias_error(
                        path,
                        "alternate data stream names are unsupported",
                    ));
                }
                if windows_reserved_device_name(&wide) {
                    return Err(windows_alias_error(
                        path,
                        "reserved device names have ambiguous Windows aliases",
                    ));
                }
            }
            _ => {}
        }
    }
    Ok(())
}

#[cfg(windows)]
fn windows_reserved_device_name(name: &[u16]) -> bool {
    let mut base_end = name
        .iter()
        .position(|unit| *unit == u16::from(b'.'))
        .unwrap_or(name.len());
    while base_end > 0
        && matches!(
            name[base_end - 1],
            unit if unit == u16::from(b'.') || unit == u16::from(b' ')
        )
    {
        base_end -= 1;
    }
    let base = &name[..base_end];

    fn ascii_case_equal(left: &[u16], right: &[u8]) -> bool {
        left.len() == right.len()
            && left.iter().zip(right).all(|(left, right)| {
                let left = if (u16::from(b'A')..=u16::from(b'Z')).contains(left) {
                    *left + 32
                } else {
                    *left
                };
                left == u16::from(right.to_ascii_lowercase())
            })
    }

    if ascii_case_equal(base, b"CON")
        || ascii_case_equal(base, b"PRN")
        || ascii_case_equal(base, b"AUX")
        || ascii_case_equal(base, b"NUL")
        || ascii_case_equal(base, b"CLOCK$")
        || ascii_case_equal(base, b"CONIN$")
        || ascii_case_equal(base, b"CONOUT$")
    {
        return true;
    }

    if base.len() != 4 {
        return false;
    }
    let prefix = &base[..3];
    let suffix = base[3];
    (ascii_case_equal(prefix, b"COM") || ascii_case_equal(prefix, b"LPT"))
        && matches!(suffix, 49..=57 | 0x00b2 | 0x00b3 | 0x00b9)
}

#[cfg(windows)]
fn windows_alias_error(path: &Path, detail: &str) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: {detail}; destination was not published",
        path.display()
    ))
}

fn ambiguous_destination_path_error(path: &Path) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: path contains `..`, whose meaning can change through a symlink ancestor; destination was not published",
        path.display()
    ))
}

fn symlink_ancestor_error(path: &Path) -> GymnasiumError {
    GymnasiumError::ValueError(format!(
        "Cannot publish dataset output `{}`: destination path contains a symlink or reparse point; refusing to follow it; destination was not published",
        path.display()
    ))
}

/// A format writer and, for file-backed output, the staged publication it
/// feeds. The writer is dropped before the staged file is published or
/// aborted. Direct (publisher-less) output returns its failures unchanged.
pub(crate) struct Transaction<T> {
    writer: Option<T>,
    publisher: Option<AtomicFilePublisher>,
}

impl<T> Transaction<T> {
    pub(crate) const fn new(writer: T, publisher: Option<AtomicFilePublisher>) -> Self {
        Self {
            writer: Some(writer),
            publisher,
        }
    }

    #[must_use]
    pub(crate) const fn is_transactional(&self) -> bool {
        self.publisher.is_some()
    }

    /// The open writer; `None` once finished, failed or closed.
    pub(crate) const fn writer_mut(&mut self) -> Option<&mut T> {
        self.writer.as_mut()
    }

    /// Closes the writer and returns it, leaving any staged publication
    /// unpublished; a later [`Self::finish`] reports `already_finished`.
    pub(crate) const fn take_writer(&mut self) -> Option<T> {
        self.writer.take()
    }

    /// Runs `complete` on the writer, drops it, then publishes the staged
    /// output. When `complete` fails the staged output is aborted and
    /// `failure(error, transactional)` is returned.
    pub(crate) fn finish<E>(
        &mut self,
        already_finished: &str,
        complete: impl FnOnce(&mut T) -> Result<(), E>,
        failure: impl FnOnce(E, bool) -> GymnasiumError,
    ) -> GymnasiumResult<()> {
        let transactional = self.is_transactional();
        let Some(mut writer) = self.writer.take() else {
            return Err(GymnasiumError::ValueError(already_finished.to_string()));
        };

        let result = complete(&mut writer);
        drop(writer);

        if let Err(error) = result {
            if let Some(publisher) = self.publisher.take() {
                publisher.abort();
            }
            return Err(failure(error, transactional));
        }

        if let Some(publisher) = self.publisher.take() {
            publisher.publish()?;
        }
        Ok(())
    }

    /// Ends a transaction after a failed write: drops the writer, aborts the
    /// staged output, and notes that the destination was not published.
    /// Direct output keeps its writer and `error` unchanged.
    pub(crate) fn fail(&mut self, error: GymnasiumError) -> GymnasiumError {
        if !self.is_transactional() {
            return error;
        }
        drop(self.writer.take());
        if let Some(publisher) = self.publisher.take() {
            publisher.abort();
        }
        GymnasiumError::ValueError(format!("{error}; destination was not published"))
    }
}

impl<W: Write> Transaction<BufWriter<W>> {
    /// [`Self::finish`] for a buffered stream: flushes, then publishes.
    pub(crate) fn finish_buffered(&mut self) -> GymnasiumResult<()> {
        self.finish(
            "Trajectory writer was already finished; destination publication was unchanged",
            Write::flush,
            |error, transactional| {
                if transactional {
                    not_published_error("flush trajectory output", error)
                } else {
                    GymnasiumError::IoError(error)
                }
            },
        )
    }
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
    ///
    /// # Errors
    ///
    /// Returns an error if the batch cannot be represented in this format (for
    /// example an unsupported schema version, a non-finite float in a JSON
    /// payload, a record over the configured
    /// [`DatasetLimits`](crate::dataset::DatasetLimits), or a schema or
    /// metadata that differs from the stream's first batch), if the writer was
    /// already finished or closed by an earlier failure, or if writing the output
    /// fails. A transactional file writer discards its staged output on error, so
    /// the destination is not published.
    fn write_batch(&mut self, batch: &TrajectoryBatch<O, A, R>) -> GymnasiumResult<()>;

    /// Flushes or finalizes the serialized output.
    ///
    /// File-backed transactional writers then publish through a temporary
    /// file in the destination's existing parent directory. That parent must
    /// be a trusted, stable, pre-existing real directory; concurrent hostile
    /// directory changes are outside the contract. Paths containing `..`, or
    /// symlink/reparse ancestors or final targets, are rejected; Windows also
    /// rejects ambiguous namespace, device (including `CONIN$` and
    /// `CONOUT$`), stream, short-name (`~`), and non-ASCII missing-name
    /// aliases. A literal `~` is rejected conservatively in every Windows
    /// path component, including names that are not currently short-name
    /// aliases. Unix accepts only ASCII missing names and compares them
    /// case-insensitively; filesystems with additional aliases, such as
    /// network mounts, are outside this contract. The temporary file is
    /// synchronized before same-directory replacement, and Unix synchronizes
    /// the parent directory afterward. Windows uses
    /// `MoveFileExW(MOVEFILE_REPLACE_EXISTING)` for existing-target
    /// replacement and inherits the trusted parent's ACL for staging; no
    /// Unix-like `0600` or observer/crash-atomicity guarantee is made there.
    /// A post-replacement Unix synchronization error reports that the
    /// destination was published but parent-directory durability is unknown in
    /// a typed [`GymnasiumError::DatasetPublicationDurabilityUnknown`] error.
    /// Windows and other non-Unix targets make no parent-directory
    /// crash-durability claim.
    ///
    /// # Errors
    ///
    /// Returns an error if the writer was already finished or closed, if flushing
    /// or finalizing the output fails, or if publication fails; publication
    /// reports [`GymnasiumError::DatasetPublicationDurabilityUnknown`] when the
    /// destination was replaced but parent-directory durability is unknown.
    fn finish(&mut self) -> GymnasiumResult<()>;
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::process::Command;

    struct CurrentDirGuard(PathBuf);

    impl Drop for CurrentDirGuard {
        fn drop(&mut self) {
            std::env::set_current_dir(&self.0).expect("restore current directory");
        }
    }

    fn run_cwd_mutating_test(test_name: &str, body: impl FnOnce()) {
        const CHILD_MARKER: &str = "GYMNASIUM_RS_WRITER_CWD_CHILD";
        if std::env::var_os(CHILD_MARKER).is_some() {
            body();
            return;
        }

        let status = Command::new(std::env::current_exe().expect("locate current test executable"))
            .arg("--exact")
            .arg(test_name)
            .arg("--nocapture")
            .env(CHILD_MARKER, "1")
            .status()
            .expect("run child test process");
        assert!(status.success(), "child test failed: {test_name}");
    }

    #[test]
    fn missing_identity_compares_physical_parent_before_name() {
        let left = PathIdentity::Missing(MissingPathIdentity {
            parent: ParentIdentity::Filesystem((7, 11)),
            name: b"trajectory.jsonl".to_vec(),
        });
        let same_parent = PathIdentity::Missing(MissingPathIdentity {
            parent: ParentIdentity::Filesystem((7, 11)),
            name: b"trajectory.jsonl".to_vec(),
        });
        let different_parent = PathIdentity::Missing(MissingPathIdentity {
            parent: ParentIdentity::Filesystem((7, 12)),
            name: b"trajectory.jsonl".to_vec(),
        });

        assert!(left.same_target(&same_parent));
        assert!(!left.same_target(&different_parent));
    }

    #[test]
    fn relative_destination_is_pinned_before_current_directory_changes() {
        run_cwd_mutating_test(
            "dataset::writer::tests::relative_destination_is_pinned_before_current_directory_changes",
            || {
                let original = std::env::current_dir().expect("read current directory before test");
                let restore = CurrentDirGuard(original);
                let root = std::env::temp_dir().join(format!(
                    "gymnasium-rs-writer-cwd-{}-{}",
                    std::process::id(),
                    TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                let first = root.join("first");
                let second = root.join("second");
                fs::create_dir_all(&first).expect("create first temporary output directory");
                fs::create_dir(&second).expect("create second temporary output directory");

                std::env::set_current_dir(&first)
                    .expect("switch to first temporary output directory");
                let (file, publisher) = AtomicFilePublisher::create("trajectory.jsonl")
                    .expect("create relative dataset publisher");
                drop(file);
                std::env::set_current_dir(&second)
                    .expect("switch to second temporary output directory");
                publisher.publish().expect("publish staged dataset file");
                drop(restore);

                assert!(first.join("trajectory.jsonl").is_file());
                assert!(!second.join("trajectory.jsonl").exists());
                fs::remove_dir_all(root).expect("remove temporary output directories");
            },
        );
    }

    #[test]
    fn relative_output_paths_share_one_current_directory_snapshot() {
        run_cwd_mutating_test(
            "dataset::writer::tests::relative_output_paths_share_one_current_directory_snapshot",
            || {
                let original = std::env::current_dir().expect("read current directory before test");
                let restore = CurrentDirGuard(original);
                let root = std::env::temp_dir().join(format!(
                    "gymnasium-rs-writer-cwd-pair-{}-{}",
                    std::process::id(),
                    TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
                ));
                let first = root.join("first");
                let second = root.join("second");
                fs::create_dir_all(&first).expect("create first temporary output directory");
                fs::create_dir(&second).expect("create second temporary output directory");

                std::env::set_current_dir(&first)
                    .expect("switch to first temporary output directory");
                let pinned = pin_output_paths(&[
                    Path::new("trajectory.jsonl"),
                    Path::new("trajectory.arrow"),
                ])
                .expect("pin relative output paths");
                std::env::set_current_dir(&second)
                    .expect("switch to second temporary output directory");

                assert_eq!(
                    pinned,
                    vec![
                        first.join("trajectory.jsonl"),
                        first.join("trajectory.arrow")
                    ]
                );
                drop(restore);
                fs::remove_dir_all(root).expect("remove temporary output directories");
            },
        );
    }

    #[test]
    fn replacing_a_destination_keeps_its_permissions_and_a_new_one_is_owner_only() {
        let parent = std::env::temp_dir().join(format!(
            "gymnasium-rs-writer-mode-{}-{}",
            std::process::id(),
            TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&parent).expect("create temporary publisher directory");
        let destination = parent.join("trajectory.jsonl");
        let publish = |contents: &[u8]| {
            let (mut file, publisher) =
                AtomicFilePublisher::create(&destination).expect("create staged dataset file");
            file.write_all(contents)
                .expect("write staged dataset contents");
            drop(file);
            publisher.publish().expect("publish staged dataset file");
        };
        let mode = || {
            fs::metadata(&destination)
                .expect("read published dataset permissions")
                .mode()
                & 0o777
        };

        publish(b"first");
        assert_eq!(mode(), 0o600);
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o644))
            .expect("set destination permissions to 0644");
        publish(b"second");
        assert_eq!(
            fs::read(&destination).expect("read replaced dataset"),
            b"second"
        );
        assert_eq!(mode(), 0o644);

        // A read-only destination stays read-only and is still replaceable: the mode lands on
        // the already-open staging handle, not through a path reopen.
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o444))
            .expect("set destination permissions to 0444");
        publish(b"third");
        assert_eq!(
            fs::read(&destination).expect("read replaced read-only dataset"),
            b"third"
        );
        assert_eq!(mode(), 0o444);

        // Only the permission bits are copied: a setuid destination does not hand its special
        // bits to replacement contents.
        fs::set_permissions(&destination, fs::Permissions::from_mode(0o4755))
            .expect("set destination permissions to 04755");
        publish(b"fourth");
        assert_eq!(
            fs::metadata(&destination)
                .expect("read published dataset mode")
                .mode()
                & 0o7777,
            0o755
        );
        fs::remove_dir_all(parent).expect("remove temporary publisher directory");
    }

    #[test]
    fn parent_sync_failure_reports_published_but_unknown_durability() {
        let parent = std::env::temp_dir().join(format!(
            "gymnasium-rs-writer-sync-failure-{}-{}",
            std::process::id(),
            TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&parent).expect("create temporary publisher directory");
        let destination = parent.join("trajectory.jsonl");
        let (mut file, mut publisher) =
            AtomicFilePublisher::create(&destination).expect("create staged dataset file");
        file.write_all(b"published contents")
            .expect("write staged dataset contents");
        drop(file);
        publisher.fail_parent_sync = true;

        let error = publisher.publish().unwrap_err();
        match &error {
            GymnasiumError::DatasetPublicationDurabilityUnknown { path, .. } => {
                assert_eq!(path, &destination);
            }
            other => panic!("expected typed publication disposition, got {other:?}"),
        }
        assert!(error.to_string().contains("was published"), "{error}");
        assert!(
            error.to_string().contains("durability is unknown"),
            "{error}"
        );
        assert_eq!(
            fs::read(&destination).expect("read published dataset after sync failure"),
            b"published contents"
        );
        fs::remove_dir_all(parent).expect("remove temporary publisher directory");
    }
}
