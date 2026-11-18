use std::io;

use gymnasium::utils::cleanup::{self, CleanupPolicy};
use gymnasium::{EnvironmentOperation, GymnasiumError, GymnasiumResult};

use crate::{CliError, CliResult};

/// The CLI's rules for the shared close-exactly-once state machine: close failures become
/// [`CliError`]s through [`provider_unknown_close`], dual failures keep both CLI errors, and a
/// failure during drop, which has no caller left to return it to, is printed to stderr like a
/// command failure (so it survives `RUST_LOG=off`) and logged.
struct CliCleanup;

impl CleanupPolicy for CliCleanup {
    type Error = CliError;

    fn close_failure(error: GymnasiumError) -> CliError {
        provider_unknown_close(error)
    }

    fn primary_and_cleanup(primary: CliError, cleanup: CliError) -> CliError {
        CliError::PrimaryAndCleanup {
            primary: Box::new(primary),
            cleanup: Box::new(cleanup),
        }
    }

    fn report_drop_failure(error: CliError) {
        use std::io::Write as _;

        let _ = writeln!(
            io::stderr().lock(),
            "error: best-effort resource cleanup failed during drop: {error}"
        );
        tracing::error!(
            error = %error,
            "best-effort resource cleanup failed during drop"
        );
    }
}

#[must_use]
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

    GymnasiumError::provider_unknown(EnvironmentOperation::Close, error).into()
}

/// Run one operation against an owned resource and close that resource at most once afterward.
pub(super) fn run_with_cleanup<R, T, F, C>(resource: R, operation: F, close: C) -> CliResult<T>
where
    F: FnOnce(&mut R) -> CliResult<T>,
    C: FnMut(&mut R) -> GymnasiumResult<()>,
{
    cleanup::run_with_cleanup::<CliCleanup, _, _, _, _>(resource, operation, close)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::rc::Rc;
    use std::{env, panic, process};

    use gymnasium::MutationDisposition;
    use panic::AssertUnwindSafe;
    use process::Command;

    use super::*;
    use crate::telemetry;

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
        run_with_cleanup(first_resource, |_| Ok(()), close)
            .expect("successful operation should complete after cleanup");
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
        let error = run_with_cleanup(resource, |_| Ok(()), close)
            .expect_err("cleanup failure should be reported");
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
        .expect_err("dual failure should preserve both errors");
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
        // An unwinding operation skips the normal close, leaving it to the guard's `Drop`.
        let unwound = panic::catch_unwind(AssertUnwindSafe(|| {
            run_with_cleanup::<_, (), _, _>(resource, |_| panic!("injected primary panic"), close)
        }));
        assert!(unwound.is_err());
        assert_eq!(attempts.get(), 1);
    }

    #[test]
    fn drop_close_failure_remains_visible_when_telemetry_is_disabled() {
        const CHILD: &str = "GYMNASIUM_RS_CLI_DROP_CLOSE_FAILURE_CHILD";
        const MESSAGE: &str = "best-effort resource cleanup failed during drop";

        if env::var_os(CHILD).is_some() {
            telemetry::init().expect("child telemetry should initialize");
            let (resource, _) = resource(true);
            let _ = panic::catch_unwind(AssertUnwindSafe(|| {
                run_with_cleanup::<_, (), _, _>(
                    resource,
                    |_| panic!("injected primary panic"),
                    close,
                )
            }));
            return;
        }

        let run_child = |filter| {
            Command::new(env::current_exe().expect("test executable path should be available"))
                .arg("--exact")
                .arg(
                    "cleanup::tests::drop_close_failure_remains_visible_when_telemetry_is_disabled",
                )
                .arg("--nocapture")
                .env(CHILD, "1")
                .env("RUST_LOG", filter)
                .output()
                .expect("cleanup child process output should be available")
        };
        let disabled = run_child("off");
        let disabled_stderr = String::from_utf8_lossy(&disabled.stderr);
        assert!(disabled.status.success(), "child failed: {disabled_stderr}");
        assert!(
            disabled_stderr.contains("error: "),
            "stderr: {disabled_stderr}"
        );
        assert!(
            disabled_stderr.contains(MESSAGE),
            "stderr: {disabled_stderr}"
        );
        assert!(
            disabled_stderr.contains("injected cleanup failure"),
            "stderr: {disabled_stderr}"
        );
        assert!(
            !disabled_stderr.contains(" ERROR "),
            "stderr: {disabled_stderr}"
        );

        let enabled = run_child("error");
        let enabled_stderr = String::from_utf8_lossy(&enabled.stderr);
        assert!(enabled.status.success(), "child failed: {enabled_stderr}");
        assert!(enabled_stderr.contains(MESSAGE), "stderr: {enabled_stderr}");
        assert!(
            enabled_stderr.contains(" ERROR gymnasium::cleanup"),
            "stderr: {enabled_stderr}"
        );
    }
}
