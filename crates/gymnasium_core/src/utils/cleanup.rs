//! Close-exactly-once composition of a primary operation with the cleanup of the resource it ran
//! against.
//!
//! Every driver that constructs a resource (a scalar or vector environment), runs one operation
//! against it and must then close it shares the same state machine:
//! one close attempt whatever happened, a failed close never retried, the primary and cleanup
//! outcomes both reported, and a best-effort close from `Drop` when unwinding skips the normal
//! path. [`run_with_cleanup`] owns that state machine. What legitimately differs between drivers
//! (how a failed close is classified, which error type carries the dual failure and how an
//! unobservable failure is logged) is the caller's [`CleanupPolicy`].

use crate::{GymnasiumError, GymnasiumResult};

/// Caller-owned rules for [`run_with_cleanup`].
///
/// Implement this on a zero-sized marker type in the driver's own crate so its error type,
/// classification and log wording stay with the driver that defines them.
pub trait CleanupPolicy {
    /// Error type returned by the primary operation and by [`run_with_cleanup`].
    type Error;

    /// Classify the failure of the single close attempt.
    fn close_failure(error: GymnasiumError) -> Self::Error;

    /// Combine a primary failure with the classified failure of the close that followed it.
    fn primary_and_cleanup(primary: Self::Error, cleanup: Self::Error) -> Self::Error;

    /// Report a classified close failure from the best-effort close in `Drop`.
    ///
    /// No caller can observe this error, so the policy can only log it.
    fn report_drop_failure(error: Self::Error);
}

/// Owns one constructed resource until the primary operation and its one close attempt finish.
/// A failed close is still an attempt and is never retried. If unwinding or an early return skips
/// [`CleanupGuard::finish`], `Drop` performs one best-effort close and can only report a failure
/// through [`CleanupPolicy::report_drop_failure`].
struct CleanupGuard<P, R, C>
where
    P: CleanupPolicy,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    resource: R,
    close: C,
    close_attempted: bool,
    close_succeeded: bool,
    policy: std::marker::PhantomData<fn() -> P>,
}

impl<P, R, C> CleanupGuard<P, R, C>
where
    P: CleanupPolicy,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn new(resource: R, close: C) -> Self {
        Self {
            resource,
            close,
            close_attempted: false,
            close_succeeded: false,
            policy: std::marker::PhantomData,
        }
    }

    fn resource_mut(&mut self) -> &mut R {
        &mut self.resource
    }

    fn close_once(&mut self) -> Result<(), P::Error> {
        debug_assert!(!self.close_attempted, "cleanup attempted more than once");
        self.close_attempted = true;
        match (self.close)(&mut self.resource) {
            Ok(()) => {
                self.close_succeeded = true;
                Ok(())
            }
            Err(error) => Err(P::close_failure(error)),
        }
    }

    fn finish<T>(mut self, primary: Result<T, P::Error>) -> Result<T, P::Error> {
        let cleanup = self.close_once();
        debug_assert_eq!(self.close_succeeded, cleanup.is_ok());
        match (primary, cleanup) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(primary), Ok(())) => Err(primary),
            (Ok(_), Err(cleanup)) => Err(cleanup),
            (Err(primary), Err(cleanup)) => Err(P::primary_and_cleanup(primary, cleanup)),
        }
    }
}

impl<P, R, C> Drop for CleanupGuard<P, R, C>
where
    P: CleanupPolicy,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    fn drop(&mut self) {
        if self.close_attempted {
            return;
        }

        self.close_attempted = true;
        match (self.close)(&mut self.resource) {
            Ok(()) => self.close_succeeded = true,
            Err(error) => P::report_drop_failure(P::close_failure(error)),
        }
    }
}

/// Run one operation against an owned resource and close that resource at most once afterward.
///
/// `close` runs exactly once: after `operation` returns, or from `Drop` if `operation` unwinds.
/// A failed close is classified by [`CleanupPolicy::close_failure`] and is never retried. The
/// result is the primary value when both succeed, whichever error occurred when one fails, and
/// [`CleanupPolicy::primary_and_cleanup`] when both fail.
///
/// # Errors
///
/// Returns the primary operation's error, the classified close error, or their combination.
pub fn run_with_cleanup<P, R, T, F, C>(resource: R, operation: F, close: C) -> Result<T, P::Error>
where
    P: CleanupPolicy,
    F: FnOnce(&mut R) -> Result<T, P::Error>,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    let mut guard = CleanupGuard::<P, R, C>::new(resource, close);
    let primary = operation(guard.resource_mut());
    guard.finish(primary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::{Cell, RefCell},
        rc::Rc,
    };

    thread_local! {
        static DROP_REPORTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    /// Records drop-time reports so tests can prove the policy, not the guard, saw them.
    struct TestPolicy;

    impl CleanupPolicy for TestPolicy {
        type Error = String;

        fn close_failure(error: GymnasiumError) -> String {
            format!("close: {error}")
        }

        fn primary_and_cleanup(primary: String, cleanup: String) -> String {
            format!("{primary} + {cleanup}")
        }

        fn report_drop_failure(error: String) {
            DROP_REPORTS.with(|reports| reports.borrow_mut().push(error));
        }
    }

    struct Resource {
        close_attempts: Rc<Cell<usize>>,
        fail_close: bool,
    }

    fn close(resource: &mut Resource) -> GymnasiumResult<()> {
        resource
            .close_attempts
            .set(resource.close_attempts.get() + 1);
        if resource.fail_close {
            Err(GymnasiumError::ValueError("injected".to_string()))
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

    fn run(fail_close: bool, primary: Result<u8, String>) -> (Result<u8, String>, Rc<Cell<usize>>) {
        let (resource, attempts) = make_resource(fail_close);
        let result = run_with_cleanup::<TestPolicy, _, _, _, _>(resource, |_| primary, close);
        (result, attempts)
    }

    #[test]
    fn composes_every_outcome_and_closes_exactly_once() {
        let (result, attempts) = run(false, Ok(7));
        assert_eq!(result, Ok(7));
        assert_eq!(attempts.get(), 1);

        let (result, attempts) = run(false, Err("primary".to_string()));
        assert_eq!(result, Err("primary".to_string()));
        assert_eq!(attempts.get(), 1);

        let (result, attempts) = run(true, Ok(7));
        assert_eq!(result, Err("close: Value error: injected".to_string()));
        assert_eq!(attempts.get(), 1);

        let (result, attempts) = run(true, Err("primary".to_string()));
        assert_eq!(
            result,
            Err("primary + close: Value error: injected".to_string())
        );
        assert_eq!(attempts.get(), 1);
        DROP_REPORTS.with(|reports| assert!(reports.borrow().is_empty()));
    }

    #[test]
    fn drop_closes_once_and_reports_only_through_the_policy() {
        let (resource, attempts) = make_resource(false);
        drop(CleanupGuard::<TestPolicy, _, _>::new(resource, close));
        assert_eq!(attempts.get(), 1);
        DROP_REPORTS.with(|reports| assert!(reports.borrow().is_empty()));

        let (resource, attempts) = make_resource(true);
        drop(CleanupGuard::<TestPolicy, _, _>::new(resource, close));
        assert_eq!(attempts.get(), 1);
        DROP_REPORTS.with(|reports| {
            assert_eq!(
                reports.borrow_mut().drain(..).collect::<Vec<_>>(),
                ["close: Value error: injected"]
            );
        });
    }

    #[test]
    fn unwinding_operation_still_closes_once() {
        let (resource, attempts) = make_resource(false);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            run_with_cleanup::<TestPolicy, _, (), _, _>(
                resource,
                |_| panic!("injected primary panic"),
                close,
            )
        }));
        assert!(unwound.is_err());
        assert_eq!(attempts.get(), 1);
    }
}
