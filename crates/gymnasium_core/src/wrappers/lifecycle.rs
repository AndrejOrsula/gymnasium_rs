//! Lifecycle bookkeeping shared by the scalar and vector wrapper stacks.
//!
//! [`WrappedEnv`](super::WrappedEnv) and [`WrappedVectorEnv`](super::vector::WrappedVectorEnv)
//! promise the same health contract: a failed hook or inner call makes the provider state unknown
//! until a reset succeeds, and a close attempt is terminal. Keeping that state machine (and the
//! exact refusal messages it reports) in one place stops the two stacks from drifting apart.

use crate::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, Result,
    utils::error::{
        catch_provider_call, environment_operation_error, provider_unknown, reports_unchanged,
    },
};

/// Tracks the independent stages of a wrapper close operation.
///
/// The stage flags are set before provider or wrapper code runs. This makes a close operation
/// terminal even when a stage reports an error (or unwinds before later stages can run).
struct CloseState {
    started: bool,
    pre_attempted: Vec<bool>,
    inner_attempted: bool,
    post_attempted: Vec<bool>,
    failed: bool,
}

impl CloseState {
    fn new(wrapper_count: usize) -> Self {
        Self {
            started: false,
            pre_attempted: vec![false; wrapper_count],
            inner_attempted: false,
            post_attempted: vec![false; wrapper_count],
            failed: false,
        }
    }

    fn add_wrapper(&mut self) {
        self.pre_attempted.push(false);
        self.post_attempted.push(false);
    }
}

/// Return close failures in deterministic stage order, preserving the existing provider-unknown
/// close error for one failure and pairing the first failure with a labelled aggregate for later
/// failures.
fn finish_close(failures: Vec<(String, GymnasiumError)>) -> Result<()> {
    let mut failures = failures.into_iter();
    let Some((first_stage, first_source)) = failures.next() else {
        return Ok(());
    };
    let primary = provider_unknown(
        EnvironmentOperation::Close,
        GymnasiumError::DependencyError(format!("{first_stage}: {first_source}")),
    );
    let additional = failures
        .map(|(stage, source)| format!("{stage}: {source}"))
        .collect::<Vec<_>>();
    if additional.is_empty() {
        Err(primary)
    } else {
        let cleanup = provider_unknown(
            EnvironmentOperation::Close,
            GymnasiumError::DependencyError(additional.join("; ")),
        );
        Err(GymnasiumError::PrimaryAndCleanupError {
            primary: Box::new(primary),
            cleanup: Box::new(cleanup),
        })
    }
}

fn close_already_attempted() -> GymnasiumError {
    environment_operation_error(
        EnvironmentOperation::Close,
        MutationDisposition::Closed,
        GymnasiumError::EnvLifecycleError(
            "close was already attempted and is terminal".to_string(),
        ),
    )
}

/// Close bookkeeping plus the last known provider disposition of one wrapper stack.
pub(super) struct StackLifecycle {
    close_state: CloseState,
    disposition: MutationDisposition,
}

impl StackLifecycle {
    /// Start a healthy, open stack with `wrapper_count` close stages on each side of the inner
    /// close.
    pub(super) fn new(wrapper_count: usize) -> Self {
        Self {
            close_state: CloseState::new(wrapper_count),
            disposition: MutationDisposition::Unchanged,
        }
    }

    pub(super) const fn disposition(&self) -> MutationDisposition {
        self.disposition
    }

    pub(super) const fn close_started(&self) -> bool {
        self.close_state.started
    }

    /// Register one more wrapper's pre- and post-close stages.
    pub(super) fn add_wrapper(&mut self) {
        self.close_state.add_wrapper();
    }

    /// Number of wrappers whose close stages are registered; `run_close` visits exactly these.
    pub(super) fn wrapper_count(&self) -> usize {
        self.close_state.pre_attempted.len()
    }

    /// Refuse `operation` once close has started.
    pub(super) fn ensure_not_closed(&self, operation: EnvironmentOperation) -> Result<()> {
        if self.close_state.started {
            return Err(environment_operation_error(
                operation,
                MutationDisposition::Closed,
                GymnasiumError::EnvLifecycleError(format!("{operation} called after close")),
            ));
        }
        Ok(())
    }

    /// Refuse `operation` after close, or while the provider state is unknown unless it is the
    /// reset that recovers it.
    pub(super) fn ensure(&self, operation: EnvironmentOperation) -> Result<()> {
        self.ensure_not_closed(operation)?;
        if !matches!(self.disposition, MutationDisposition::Unchanged)
            && !matches!(operation, EnvironmentOperation::Reset)
        {
            return Err(environment_operation_error(
                operation,
                self.disposition,
                GymnasiumError::EnvLifecycleError(format!(
                    "{operation} called while wrapped provider state is unknown; call reset first"
                )),
            ));
        }
        Ok(())
    }

    /// Forget what the provider looks like until a reset succeeds.
    pub(super) fn invalidate(&mut self) {
        self.disposition = MutationDisposition::ProviderUnknown;
    }

    /// Record a failed `operation` and report it as provider-unknown.
    pub(super) fn fail<T>(
        &mut self,
        operation: EnvironmentOperation,
        source: GymnasiumError,
    ) -> Result<T> {
        self.invalidate();
        Err(provider_unknown(operation, source))
    }

    /// Record a failed reset. A typed unchanged refusal passes through untouched only when the
    /// inner reset never completed: a post-reset hook can return the same error variant as option
    /// admission, but the provider has already reset at that point, so an unpublished result
    /// cannot preserve the old health.
    pub(super) fn fail_reset<T>(
        &mut self,
        source: GymnasiumError,
        inner_reset_completed: bool,
    ) -> Result<T> {
        if !inner_reset_completed && reports_unchanged(&source) {
            return Err(source);
        }
        self.fail(EnvironmentOperation::Reset, source)
    }

    pub(super) fn reset_succeeded(&mut self) {
        self.disposition = MutationDisposition::Unchanged;
    }

    /// Close the stack once: every wrapper's `pre_close` in order, then the inner close, then every
    /// wrapper's `post_close` in order, attempting each stage even after an earlier one failed.
    ///
    /// Closing again reports success after a clean close and a terminal error after a failed one.
    /// `stack` carries the borrows the stage callbacks share, so each callback can reach both the
    /// wrappers and the inner environment.
    pub(super) fn run_close<S>(
        &mut self,
        stack: &mut S,
        mut pre_close: impl FnMut(&mut S, usize) -> Result<()>,
        inner_close: impl FnOnce(&mut S) -> Result<()>,
        mut post_close: impl FnMut(&mut S, usize) -> Result<()>,
    ) -> Result<()> {
        if self.close_state.started {
            return if self.close_state.failed {
                Err(close_already_attempted())
            } else {
                Ok(())
            };
        }
        self.close_state.started = true;
        // A panic in any stage leaves close terminal and unsuccessful. A normal completion below
        // clears this pessimistic value after every stage has been attempted.
        self.close_state.failed = true;
        self.disposition = MutationDisposition::Closed;

        let mut failures = Vec::new();
        for wrapper_index in 0..self.close_state.pre_attempted.len() {
            self.close_state.pre_attempted[wrapper_index] = true;
            if let Err(source) = catch_provider_call(EnvironmentOperation::Close, || {
                pre_close(stack, wrapper_index)
            }) {
                failures.push((format!("pre_close[{wrapper_index}]"), source));
            }
        }

        self.close_state.inner_attempted = true;
        if let Err(source) = catch_provider_call(EnvironmentOperation::Close, || inner_close(stack))
        {
            failures.push(("inner_close".to_string(), source));
        }

        for wrapper_index in 0..self.close_state.post_attempted.len() {
            self.close_state.post_attempted[wrapper_index] = true;
            if let Err(source) = catch_provider_call(EnvironmentOperation::Close, || {
                post_close(stack, wrapper_index)
            }) {
                failures.push((format!("post_close[{wrapper_index}]"), source));
            }
        }

        if failures.is_empty() {
            self.close_state.failed = false;
            Ok(())
        } else {
            finish_close(failures)
        }
    }
}
