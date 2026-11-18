//! Limits an environment's episode length.

use crate::env::StepReturn;
use crate::{Env, GymnasiumError, Result, Wrapper};

/// Wrapper that always truncates the episode after a fixed number of [`Env::step`] calls.
#[derive(Debug)]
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
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `max_steps` is zero.
    pub fn try_new(max_steps: u64) -> Result<Self> {
        let limit = Self::new(max_steps);
        limit.validate_budget()?;
        Ok(limit)
    }

    /// The step budget after which episodes are truncated, Gymnasium's `max_episode_steps`.
    #[must_use]
    pub const fn max_steps(&self) -> u64 {
        self.max_steps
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
        // A caller may continue driving hooks after truncation. Keep the exhausted state instead
        // of wrapping back below the budget (or panicking after the provider already stepped).
        self.current_step = self.current_step.saturating_add(1);
        Ok(())
    }

    fn wrap_step_return(&self, _env: &E, step_return: &mut StepReturn<E>) -> Result<()> {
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

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use ndarray::{Array, IxDyn};

    use super::*;
    use crate::space::BoxSpace;
    use crate::{EnvConfig, Info, ResetReturn};

    type Tensor = Array<f32, IxDyn>;

    #[derive(Clone)]
    struct Config;
    impl EnvConfig for Config {}

    struct ProbeEnv(BoxSpace<f32>);

    #[test]
    fn max_steps_reports_the_configured_budget() {
        assert_eq!(TimeLimit::new(500).max_steps(), 500);
        assert_eq!(
            TimeLimit::try_new(1)
                .expect("positive time limit should construct")
                .max_steps(),
            1
        );
    }

    impl Env for ProbeEnv {
        type DType = f32;
        type TensorLike = Tensor;
        type ActionDType = f32;
        type ActionTensorLike = Tensor;
        type Config = Config;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

        fn action_space(&self) -> &Self::ActionSpace {
            &self.0
        }
        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.0
        }
        fn new(_: Config) -> Result<Self> {
            Ok(Self(BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?))
        }
        fn step(&mut self, observation: Tensor) -> Result<StepReturn<Self>> {
            Ok(StepReturn {
                observation,
                reward: 0.0,
                terminated: false,
                truncated: false,
                info: Info::new(),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            Ok(ResetReturn {
                observation: Tensor::zeros(IxDyn(&[1])),
                info: Info::new(),
            })
        }
    }

    #[test]
    fn exhausted_time_limit_keeps_truncating_until_reset() {
        let mut env = ProbeEnv::new(Config).expect("probe environment should construct");
        let mut wrapper = TimeLimit {
            max_steps: u64::MAX,
            current_step: u64::MAX - 1,
        };
        for _ in 0..3 {
            let mut step = env
                .step(Tensor::zeros(IxDyn(&[1])))
                .expect("probe step should succeed");
            wrapper
                .post_step(&env)
                .expect("time limit should update after probe step");
            wrapper
                .wrap_step_return(&env, &mut step)
                .expect("time limit should wrap probe step");
            assert!(step.truncated);
            assert!(!step.terminated);
        }
        wrapper
            .post_reset(&env)
            .expect("time limit should reset after probe reset");
        let mut step = env
            .step(Tensor::zeros(IxDyn(&[1])))
            .expect("probe step should succeed");
        wrapper
            .post_step(&env)
            .expect("time limit should update after probe step");
        wrapper
            .wrap_step_return(&env, &mut step)
            .expect("time limit should wrap probe step");
        assert!(!step.truncated);
        assert_eq!(wrapper.current_step, 1);
    }
}
