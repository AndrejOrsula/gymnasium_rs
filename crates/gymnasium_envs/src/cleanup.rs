//! Private lifecycle helpers shared by every crate-internal driver of a constructed native
//! environment: text previews and rollout recording.
//!
//! Both drivers construct an environment, run one primary operation, and must close it exactly
//! once whatever happened, then report the primary and cleanup outcomes truthfully. Both also
//! derive per-lane seeds from one base seed. Keeping those rules here gives each one owner instead
//! of a copy per driver.

use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition, VectorOperation,
};

/// Owns one constructed native environment until its primary operation and one close attempt
/// finish. A failed close is still an attempt and is never retried. If unwinding or an early
/// return skips [`NativeCleanupGuard::finish`], `Drop` performs one best-effort close and can only
/// report a failure through tracing.
struct NativeCleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    resource: R,
    close: C,
    constructed: bool,
    close_attempted: bool,
    close_succeeded: bool,
}

impl<R, C> NativeCleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn new(resource: R, close: C) -> Self {
        Self {
            resource,
            close,
            constructed: true,
            close_attempted: false,
            close_succeeded: false,
        }
    }

    fn resource_mut(&mut self) -> &mut R {
        debug_assert!(self.constructed);
        &mut self.resource
    }

    fn close_once(&mut self) -> GymnasiumResult<()> {
        debug_assert!(self.constructed);
        debug_assert!(!self.close_attempted, "cleanup attempted more than once");
        self.close_attempted = true;
        match (self.close)(&mut self.resource) {
            Ok(()) => {
                self.close_succeeded = true;
                Ok(())
            }
            Err(error) => Err(provider_unknown_close(error)),
        }
    }

    fn finish<T>(mut self, primary: GymnasiumResult<T>) -> GymnasiumResult<T> {
        let cleanup = self.close_once();
        debug_assert_eq!(self.close_succeeded, cleanup.is_ok());
        match (primary, cleanup) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(primary), Ok(())) => Err(primary),
            (Ok(_), Err(cleanup)) => Err(cleanup),
            (Err(primary), Err(cleanup)) => Err(GymnasiumError::PrimaryAndCleanupError {
                primary: Box::new(primary),
                cleanup: Box::new(cleanup),
            }),
        }
    }
}

impl<R, C> Drop for NativeCleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn drop(&mut self) {
        if !self.constructed || self.close_attempted {
            return;
        }

        self.close_attempted = true;
        match (self.close)(&mut self.resource) {
            Ok(()) => self.close_succeeded = true,
            Err(error) => tracing::error!(
                error = ?provider_unknown_close(error),
                "best-effort native environment cleanup failed during drop"
            ),
        }
    }
}

fn provider_unknown_close(error: GymnasiumError) -> GymnasiumError {
    if matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Close,
            ..
        } | GymnasiumError::VectorOperationError {
            operation: VectorOperation::Close,
            ..
        }
    ) {
        return error;
    }

    GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Close,
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(error),
    }
}

/// Run one operation against an owned native environment and close it at most once afterward.
pub(crate) fn run_with_cleanup<R, T, F, C>(
    resource: R,
    operation: F,
    close: C,
) -> GymnasiumResult<T>
where
    F: FnOnce(&mut R) -> GymnasiumResult<T>,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    let mut guard = NativeCleanupGuard::new(resource, close);
    let primary = operation(guard.resource_mut());
    guard.finish(primary)
}

/// Seed of lane `index` derived from `base`: `base + index`, refused rather than wrapped on
/// overflow so two lanes can never silently share a seed.
///
/// `overflow_context` is the diagnostic up to the lane index, for example
/// `"Native vector env seed overflows u64 at worker"`; each caller keeps its own wording.
pub(crate) fn derive_seed(base: u64, index: usize, overflow_context: &str) -> GymnasiumResult<u64> {
    base.checked_add(index as u64)
        .ok_or_else(|| GymnasiumError::InvalidConfigError(format!("{overflow_context} {index}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    struct Resource {
        close_attempts: Rc<Cell<usize>>,
        fail_close: bool,
    }

    fn close(resource: &mut Resource) -> GymnasiumResult<()> {
        resource
            .close_attempts
            .set(resource.close_attempts.get() + 1);
        if resource.fail_close {
            Err(GymnasiumError::ValueError(
                "injected cleanup failure".to_string(),
            ))
        } else {
            Ok(())
        }
    }

    fn make_resource(fail_close: bool) -> (Resource, Rc<Cell<usize>>) {
        let attempts = Rc::new(Cell::new(0));
        (
            Resource {
                close_attempts: Rc::clone(&attempts),
                fail_close,
            },
            attempts,
        )
    }

    #[test]
    fn success_and_primary_failure_close_once() {
        let (resource, attempts) = make_resource(false);
        run_with_cleanup(resource, |_| Ok::<(), GymnasiumError>(()), close).unwrap();
        assert_eq!(attempts.get(), 1);

        let (resource, attempts) = make_resource(false);
        let result = run_with_cleanup(
            resource,
            |_| {
                Err::<(), _>(GymnasiumError::ValueError(
                    "injected primary failure".to_string(),
                ))
            },
            close,
        );
        assert!(result.is_err());
        assert_eq!(attempts.get(), 1);
    }

    #[test]
    fn cleanup_failure_is_provider_unknown_and_not_retried() {
        let (resource, attempts) = make_resource(true);
        let error =
            run_with_cleanup(resource, |_| Ok::<(), GymnasiumError>(()), close).unwrap_err();
        assert_eq!(attempts.get(), 1);
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Close,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
    }

    #[test]
    fn dual_failure_preserves_both_errors_and_closes_once() {
        let (resource, attempts) = make_resource(true);
        let error = run_with_cleanup(
            resource,
            |_| {
                Err::<(), _>(GymnasiumError::ValueError(
                    "injected primary failure".to_string(),
                ))
            },
            close,
        )
        .unwrap_err();
        assert_eq!(attempts.get(), 1);
        match error {
            GymnasiumError::PrimaryAndCleanupError { primary, cleanup } => {
                assert!(primary.to_string().contains("injected primary failure"));
                assert!(matches!(
                    *cleanup,
                    GymnasiumError::EnvironmentOperationError {
                        operation: EnvironmentOperation::Close,
                        disposition: MutationDisposition::ProviderUnknown,
                        ..
                    }
                ));
                assert!(cleanup.to_string().contains("injected cleanup failure"));
            }
            other => panic!("expected dual failure, got {other:?}"),
        }
    }

    #[test]
    fn vector_close_error_keeps_its_provider_unknown_disposition() {
        let (resource, attempts) = make_resource(false);
        let error = run_with_cleanup(
            resource,
            |_| Ok::<(), GymnasiumError>(()),
            |resource| {
                resource
                    .close_attempts
                    .set(resource.close_attempts.get() + 1);
                Err(GymnasiumError::VectorOperationError {
                    operation: VectorOperation::Close,
                    failed_worker: Some(1),
                    committed_workers: vec![0],
                    disposition: MutationDisposition::ProviderUnknown,
                    source: Box::new(GymnasiumError::ValueError(
                        "injected vector cleanup failure".to_string(),
                    )),
                })
            },
        )
        .unwrap_err();
        assert_eq!(attempts.get(), 1);
        assert!(matches!(
            error,
            GymnasiumError::VectorOperationError {
                operation: VectorOperation::Close,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
    }

    #[test]
    fn drop_performs_best_effort_close_only_when_unattempted() {
        let (resource, attempts) = make_resource(false);
        drop(NativeCleanupGuard::new(resource, close));
        assert_eq!(attempts.get(), 1);

        let (resource, attempts) = make_resource(true);
        let error =
            run_with_cleanup(resource, |_| Ok::<(), GymnasiumError>(()), close).unwrap_err();
        drop(error);
        assert_eq!(attempts.get(), 1);
    }

    #[test]
    fn derive_seed_offsets_by_lane_and_refuses_overflow_with_the_callers_context() {
        assert_eq!(derive_seed(7, 3, "unused").unwrap(), 10);
        let error = derive_seed(
            u64::MAX,
            1,
            "Native vector env seed overflows u64 at worker",
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            GymnasiumError::InvalidConfigError(
                "Native vector env seed overflows u64 at worker 1".to_string()
            )
            .to_string()
        );
    }
}
