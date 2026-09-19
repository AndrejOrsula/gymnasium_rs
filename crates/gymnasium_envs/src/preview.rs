use gymnasium_core::{
    EnvSpec, EnvironmentOperation, GymnasiumError, GymnasiumResult, MutationDisposition,
    RenderMode, VectorOperation,
};
use rand::SeedableRng;

use crate::catalog::{NativeEnvCatalog, NativeEnvConfig};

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

/// Configuration for a deterministic text preview over Rust-native environments.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTextPreviewConfig {
    env_id: String,
    count: usize,
    seed: u64,
    focus: Option<usize>,
    params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
}

impl NativeTextPreviewConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            count: 1,
            seed: 0,
            focus: None,
            params: std::collections::BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied to every previewed tile.
    #[must_use]
    pub fn with_params_map(
        mut self,
        params: std::collections::BTreeMap<String, gymnasium_core::InfoValue>,
    ) -> Self {
        self.params = params;
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &std::collections::BTreeMap<String, gymnasium_core::InfoValue> {
        &self.params
    }

    #[must_use]
    pub const fn with_count(mut self, count: usize) -> Self {
        self.count = count;
        self
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub const fn with_focus(mut self, focus: Option<usize>) -> Self {
        self.focus = focus;
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn focus(&self) -> Option<usize> {
        self.focus
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.count == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Native text preview requires count to be greater than zero".to_string(),
            ));
        }

        if let Some(focus) = self.focus {
            if focus >= self.count {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Native text preview focus {focus} is outside the rendered grid of {} tile(s)",
                    self.count,
                )));
            }
        }

        Ok(())
    }
}

/// One rendered text frame plus terminal-grid presentation metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeTextFrame {
    title: String,
    text: String,
    focused: bool,
}

impl NativeTextFrame {
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub const fn focused(&self) -> bool {
        self.focused
    }
}

/// Deterministic text preview data for Rust-native terminal viewers.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTextPreview {
    spec: EnvSpec,
    frames: Vec<NativeTextFrame>,
}

impl NativeTextPreview {
    pub fn render(
        catalog: &NativeEnvCatalog,
        cfg: NativeTextPreviewConfig,
    ) -> GymnasiumResult<Self> {
        cfg.validate()?;

        let mut frames = Vec::with_capacity(cfg.count());
        let mut spec = None;

        for index in 0..cfg.count() {
            let env_seed = cfg.seed().checked_add(index as u64).ok_or_else(|| {
                GymnasiumError::InvalidConfigError(format!(
                    "Native text preview seed overflows u64 at tile {index}",
                ))
            })?;
            let env = catalog.make_family(
                NativeEnvConfig::new(cfg.env_id())
                    .with_seed(env_seed)
                    .with_render_mode(RenderMode::Text)
                    .with_params_map(cfg.params().clone()),
            )?;
            let instance_spec = env.spec().clone();
            if spec.is_none() {
                spec = Some(instance_spec.clone());
            }
            let frame = run_with_cleanup(
                env,
                |env| {
                    let mut rng = rand::rngs::StdRng::seed_from_u64(env_seed);
                    env.reset()?;
                    let step = env.step_sampled(&mut rng)?;
                    let mut text = env.render_text()?;
                    if step.terminated || step.truncated {
                        text.push_str("\n(done)");
                    }

                    Ok(NativeTextFrame {
                        title: format!("{} #{index}", instance_spec.id()),
                        text,
                        focused: cfg.focus() == Some(index),
                    })
                },
                |env| env.close(),
            )?;
            frames.push(frame);
        }

        Ok(Self {
            spec: spec.expect("validated preview count constructs at least one environment"),
            frames,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn frames(&self) -> &[NativeTextFrame] {
        &self.frames
    }

    #[must_use]
    pub fn into_text_frames(self) -> Vec<String> {
        self.frames.into_iter().map(|frame| frame.text).collect()
    }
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
}
