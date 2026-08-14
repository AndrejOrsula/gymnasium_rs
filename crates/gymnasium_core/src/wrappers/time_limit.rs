use crate::{Env, GymnasiumError, Result, Wrapper};

/// Wrapper that always truncates the episode after a fixed number of [`Env::step`] calls.
pub struct TimeLimit {
    /// Maximum number of steps before truncating the episode.
    max_steps: u64,
    /// Number of steps elapsed in the current episode.
    current_step: u64,
}

impl TimeLimit {
    /// Creates a new [`TimeLimit`].
    ///
    /// This legacy constructor retains source compatibility and does not
    /// validate the step budget. Use [`TimeLimit::try_new`] when a zero budget
    /// should be rejected at construction time; a zero budget supplied here is
    /// rejected by the next wrapper operation before the step counter changes.
    ///
    /// # Arguments
    ///
    /// * `max_steps` - The maximum number of steps before truncating the episode.
    ///
    /// # Returns
    ///
    /// * The newly created [`TimeLimit`] instance.
    #[must_use]
    pub fn new(max_steps: u64) -> Self {
        Self {
            max_steps,
            current_step: 0,
        }
    }

    /// Creates a new [`TimeLimit`], rejecting a zero step budget immediately.
    ///
    /// `max_steps == 0` would truncate every episode at its first step before
    /// any transition could count, which is never a meaningful time limit.
    pub fn try_new(max_steps: u64) -> Result<Self> {
        let limit = Self::new(max_steps);
        limit.validate_budget()?;
        Ok(limit)
    }

    /// Validate the configured budget without touching the step counter. Every
    /// wrapper operation calls this first, so a zero budget fails before any
    /// counting or truncation instead of silently truncating every step.
    fn validate_budget(&self) -> Result<()> {
        if self.max_steps == 0 {
            return Err(GymnasiumError::ValueError(
                "TimeLimit max_steps must be at least 1; the step counter was not modified"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

impl<E: Env> Wrapper<E> for TimeLimit {
    fn pre_step(&mut self, _env: &E) -> Result<()> {
        self.validate_budget()
    }

    fn post_step(&mut self, _env: &E) -> Result<()> {
        self.validate_budget()?;
        self.current_step += 1;
        Ok(())
    }

    fn wrap_step_return(
        &self,
        _env: &E,
        step_return: &mut crate::env::StepReturn<E>,
    ) -> Result<()> {
        self.validate_budget()?;
        if self.current_step >= self.max_steps {
            step_return.truncated = true;
        }
        Ok(())
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.validate_budget()?;
        self.current_step = 0;
        Ok(())
    }

    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        self.validate_budget()
    }
}
