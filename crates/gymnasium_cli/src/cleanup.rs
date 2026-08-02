use gymnasium::{EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition};

use crate::{CliError, CliResult};

/// Owns one constructed resource until the primary operation and its one close attempt finish.
/// A failed close is still an attempt and is never retried. If unwinding or an early return skips
/// `finish`, `Drop` performs one best-effort close and can only report failure through tracing.
struct CleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    resource: R,
    close: C,
    close_attempted: bool,
    close_succeeded: bool,
}

impl<R, C> CleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn new(resource: R, close: C) -> Self {
        Self {
            resource,
            close,
            close_attempted: false,
            close_succeeded: false,
        }
    }

    fn resource_mut(&mut self) -> &mut R {
        &mut self.resource
    }

    fn close_once(&mut self) -> CliResult<()> {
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

    fn finish<T>(mut self, primary: CliResult<T>) -> CliResult<T> {
        let cleanup = self.close_once();
        debug_assert_eq!(self.close_succeeded, cleanup.is_ok());
        match (primary, cleanup) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(primary), Ok(())) => Err(primary),
            (Ok(_), Err(cleanup)) => Err(cleanup),
            (Err(primary), Err(cleanup)) => Err(CliError::PrimaryAndCleanup {
                primary: Box::new(primary),
                cleanup: Box::new(cleanup),
            }),
        }
    }
}

impl<R, C> Drop for CleanupGuard<R, C>
where
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn drop(&mut self) {
        if self.close_attempted {
            return;
        }

        self.close_attempted = true;
        match (self.close)(&mut self.resource) {
            Ok(()) => self.close_succeeded = true,
            Err(error) => tracing::error!(
                error = %provider_unknown_close(error),
                "best-effort resource cleanup failed during drop"
            ),
        }
    }
}

pub(super) fn provider_unknown_close(error: GymnasiumError) -> CliError {
    if matches!(
        error,
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Close,
            ..
        }
    ) {
        return error.into();
    }

    GymnasiumError::EnvironmentOperationError {
        operation: EnvironmentOperation::Close,
        disposition: MutationDisposition::ProviderUnknown,
        source: Box::new(error),
    }
    .into()
}

/// Run one operation against an owned resource and close that resource at most once afterward.
pub(super) fn run_with_cleanup<R, T, F, C>(resource: R, operation: F, close: C) -> CliResult<T>
where
    F: FnOnce(&mut R) -> CliResult<T>,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    let mut guard = CleanupGuard::new(resource, close);
    let primary = operation(guard.resource_mut());
    guard.finish(primary)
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

    fn resource(fail_close: bool) -> (Resource, Rc<Cell<usize>>) {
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
        let (first_resource, attempts) = resource(false);
        run_with_cleanup(first_resource, |_| Ok(()), close).unwrap();
        assert_eq!(attempts.get(), 1);

        let (second_resource, attempts) = resource(false);
        let result = run_with_cleanup(
            second_resource,
            |_| Err::<(), _>(CliError::unsupported("injected primary failure")),
            close,
        );
        assert!(result.is_err());
        assert_eq!(attempts.get(), 1);
    }

    #[test]
    fn cleanup_failure_is_provider_unknown_and_not_retried() {
        let (resource, attempts) = resource(true);
        let error = run_with_cleanup(resource, |_| Ok(()), close).unwrap_err();
        assert_eq!(attempts.get(), 1);
        assert!(matches!(
            error,
            CliError::Gymnasium(GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Close,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            })
        ));
    }

    #[test]
    fn dual_failure_preserves_both_errors_and_closes_once() {
        let (resource, attempts) = resource(true);
        let error = run_with_cleanup(
            resource,
            |_| Err::<(), _>(CliError::unsupported("injected primary failure")),
            close,
        )
        .unwrap_err();
        assert_eq!(attempts.get(), 1);
        match error {
            CliError::PrimaryAndCleanup { primary, cleanup } => {
                assert!(primary.to_string().contains("injected primary failure"));
                assert!(cleanup.to_string().contains("injected cleanup failure"));
            }
            other => panic!("expected dual failure, got {other:?}"),
        }
    }

    #[test]
    fn drop_performs_best_effort_close_only_when_unattempted() {
        let (resource, attempts) = resource(false);
        drop(CleanupGuard::new(resource, close));
        assert_eq!(attempts.get(), 1);
    }
}
