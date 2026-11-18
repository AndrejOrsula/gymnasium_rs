//! Multi-format publication of one trajectory batch.

use std::path::{Path, PathBuf};

use serde::Serialize;

use super::{JsonlTrajectoryWriter, TrajectoryBatch, writer};
use crate::backend::DType;
use crate::{GymnasiumError, GymnasiumResult};

impl<O, A, R> TrajectoryBatch<O, A, R>
where
    O: DType + Serialize,
    A: DType + Serialize,
    R: Copy + Into<f64>,
{
    /// Publish requested JSONL and Arrow outputs independently and report exactly which earlier
    /// destinations were published if a later format fails. Aliases covered by the declared
    /// supported path policy are rejected before any output is opened; additional aliases on
    /// unsupported filesystems remain outside the contract. Each individual destination is
    /// replaced only after its complete writer has written and synchronized successfully; Unix
    /// parent-directory durability can still be reported as unknown after replacement through a
    /// typed error.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the batch's dataset schema version
    /// is unsupported. Every other failure is a
    /// [`GymnasiumError::DatasetPublicationError`] wrapping the cause: a path
    /// pinning or [`preflight_output_paths`](crate::dataset::preflight_output_paths)
    /// refusal (nothing published), or a
    /// JSONL or Arrow writer failure, which lists the destinations already
    /// published and the one that failed. A
    /// [`GymnasiumError::DatasetPublicationDurabilityUnknown`] cause counts its
    /// destination as published, with no failed path.
    pub fn write_jsonl_and_arrow(
        &self,
        jsonl_path: Option<&Path>,
        arrow_path: Option<&Path>,
    ) -> GymnasiumResult<Vec<PathBuf>>
    where
        R: Serialize,
    {
        use super::writer::TrajectoryWriter;

        super::metadata::validate_dataset_metadata_version(self.metadata(), None)?;
        let requested_paths = jsonl_path.into_iter().chain(arrow_path).collect::<Vec<_>>();
        let pinned_paths = super::pin_output_paths(&requested_paths)
            .map_err(|source| aggregate_dataset_publication_error(Vec::new(), None, source))?;
        let pinned_path_refs = pinned_paths
            .iter()
            .map(PathBuf::as_path)
            .collect::<Vec<_>>();
        writer::preflight_output_paths(&pinned_path_refs)
            .map_err(|source| aggregate_dataset_publication_error(Vec::new(), None, source))?;
        let mut pinned_paths = pinned_paths.into_iter();
        let pinned_jsonl_path = if jsonl_path.is_some() {
            Some(pinned_paths.next().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Pinned dataset output paths did not preserve the JSONL destination"
                        .to_string(),
                )
            })?)
        } else {
            None
        };
        let pinned_arrow_path = if arrow_path.is_some() {
            Some(pinned_paths.next().ok_or_else(|| {
                GymnasiumError::ValueError(
                    "Pinned dataset output paths did not preserve the Arrow destination"
                        .to_string(),
                )
            })?)
        } else {
            None
        };

        let mut published_paths = Vec::with_capacity(requested_paths.len());
        if let Some(path) = pinned_jsonl_path.as_deref() {
            let result = (|| {
                let mut writer = JsonlTrajectoryWriter::create(path)?;
                TrajectoryWriter::write_batch(&mut writer, self)?;
                writer.finish()
            })();
            if let Err(source) = result {
                return Err(aggregate_dataset_publication_error(
                    published_paths,
                    Some(path.to_path_buf()),
                    source,
                ));
            }
            published_paths.push(path.to_path_buf());
        }

        if let Some(path) = pinned_arrow_path.as_deref() {
            if let Err(source) = self.write_arrow_ipc(path) {
                return Err(aggregate_dataset_publication_error(
                    published_paths,
                    Some(path.to_path_buf()),
                    source,
                ));
            }
            published_paths.push(path.to_path_buf());
        }

        Ok(published_paths)
    }
}

fn aggregate_dataset_publication_error(
    mut published_paths: Vec<PathBuf>,
    failed_path: Option<PathBuf>,
    source: GymnasiumError,
) -> GymnasiumError {
    let failed_path = match &source {
        GymnasiumError::DatasetPublicationDurabilityUnknown { path, .. } => {
            let published_path = failed_path.as_ref().unwrap_or(path);
            if !published_paths.contains(published_path) {
                published_paths.push(published_path.clone());
            }
            None
        }
        _ => failed_path,
    };

    GymnasiumError::DatasetPublicationError {
        published_paths,
        failed_path,
        source: Box::new(source),
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use super::*;

    fn durability_unknown(path: &Path) -> GymnasiumError {
        GymnasiumError::DatasetPublicationDurabilityUnknown {
            path: path.to_path_buf(),
            source: Box::new(GymnasiumError::IoError(io::Error::other(
                "injected parent-directory sync failure",
            ))),
        }
    }

    #[test]
    fn first_durability_unknown_output_is_reported_as_published() {
        let path = PathBuf::from("first.jsonl");
        let error = aggregate_dataset_publication_error(
            Vec::new(),
            Some(path.clone()),
            durability_unknown(&path),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![path.clone()]);
                assert!(failed_path.is_none());
                match *source {
                    GymnasiumError::DatasetPublicationDurabilityUnknown {
                        path: source_path,
                        ..
                    } => assert_eq!(source_path, path),
                    other => panic!("expected durability-unknown source, got {other:?}"),
                }
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }

    #[test]
    fn later_durability_unknown_output_preserves_prior_and_current_paths() {
        let first = PathBuf::from("first.jsonl");
        let later = PathBuf::from("later.arrow");
        let error = aggregate_dataset_publication_error(
            vec![first.clone()],
            Some(later.clone()),
            durability_unknown(&later),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![first, later.clone()]);
                assert!(failed_path.is_none());
                match *source {
                    GymnasiumError::DatasetPublicationDurabilityUnknown {
                        path: source_path,
                        ..
                    } => assert_eq!(source_path, later),
                    other => panic!("expected durability-unknown source, got {other:?}"),
                }
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }

    #[test]
    fn ordinary_failure_keeps_failed_path_out_of_published_paths() {
        let first = PathBuf::from("first.jsonl");
        let later = PathBuf::from("later.arrow");
        let error = aggregate_dataset_publication_error(
            vec![first.clone()],
            Some(later.clone()),
            GymnasiumError::ValueError("injected Arrow failure".to_string()),
        );

        match error {
            GymnasiumError::DatasetPublicationError {
                published_paths,
                failed_path,
                source,
            } => {
                assert_eq!(published_paths, vec![first]);
                assert_eq!(failed_path, Some(later));
                assert!(matches!(*source, GymnasiumError::ValueError(_)));
            }
            other => panic!("expected structured publication error, got {other:?}"),
        }
    }
}
