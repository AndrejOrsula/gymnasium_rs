//! Observation-normalization [`Wrapper`].

use core::marker::PhantomData;
use std::borrow::Cow;

use num_traits::{Float, ToPrimitive};

use crate::{
    GymnasiumError, Result,
    backend::TensorLike,
    env::Env,
    space::Space,
    wrappers::Wrapper,
    wrappers::stats::{RunningMeanStd, validate_epsilon},
};

/// A [`Wrapper`] that rescales each observation to (approximately) zero mean and unit variance
/// with a per-dimension running mean/variance maintained by Welford's online algorithm:
/// `(x - μ) / sqrt(σ² + ε)`. The analogue of Gymnasium's `NormalizeObservation`.
///
/// The statistics start empty. Gymnasium's `RunningMeanStd` instead starts at mean 0, variance 1
/// and count `1e-4`, a prior that keeps early outputs small: for observations 1, 2, 3 Gymnasium
/// returns about `0.0071, 0.9999, 1.2247` where this wrapper returns `0, 1, 1.2247`, and two
/// distinct samples always normalize to ±1 here. The difference fades as the count grows. This
/// is the observation-side counterpart of the reward normalizer's documented empty start.
///
/// The transform is shape-preserving but can produce values outside the inner bounded space. When
/// the inner space provides [`Space::unbounded_like`], this wrapper therefore publishes that
/// unbounded counterpart as its observation space; spaces without such a counterpart remain
/// unchanged. That counterpart checks membership but cannot be sampled. It applies to float observations (`E::DType: Float`) and updates on every
/// observation returned by both
/// [`Env::reset`] and [`Env::step`], unless updates are frozen via
/// [`NormalizeObservation::set_update_running_mean`] (transform-only, statistics untouched).
///
/// Statistics accumulate across episodes (never reset), matching Gymnasium. Running vectors are
/// sized lazily on the first observation. Values are normalized in place through
/// [`TensorLike::with_host_write`] when the backend offers a borrowed host view, and otherwise
/// move through the owned [`TensorLike::to_vec`] / [`TensorLike::replace_from_vec`] round-trip, so
/// backends retain responsibility for safe synchronization, copying, repacking, and
/// device-preserving replacement. Non-finite observation samples are rejected before either the
/// observation or running statistics are changed.
pub struct NormalizeObservation<E: Env> {
    mean: Vec<f64>,
    m2: Vec<f64>,
    count: u64,
    epsilon: f64,
    update_running_mean: bool,
    /// Reused scratch, never part of the state: the widened sample and the buffers the next
    /// staged update is copied into. A commit swaps the outgoing statistics back in here.
    sample_buffer: Vec<f64>,
    spare_mean: Vec<f64>,
    spare_m2: Vec<f64>,
    marker: PhantomData<fn() -> E>,
}

/// A checkpointable snapshot of [`NormalizeObservation`]'s running mean/variance statistics.
///
/// Obtained via [`NormalizeObservation::state`] and installed via
/// [`NormalizeObservation::set_state`] so a training run can persist and resume the
/// normalization statistics across a process restart instead of silently restarting them from
/// scratch.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizeObservationState {
    /// Per-dimension running mean.
    pub mean: Vec<f64>,
    /// Per-dimension Welford `m2` (sum of squared differences from the running mean).
    pub m2: Vec<f64>,
    /// Number of observations folded into the running statistics so far.
    pub count: u64,
}

impl<E: Env> NormalizeObservation<E> {
    /// Create a normalizer with the default numerical-stability epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            mean: Vec::new(),
            m2: Vec::new(),
            count: 0,
            epsilon: 1e-8,
            update_running_mean: true,
            sample_buffer: Vec::new(),
            spare_mean: Vec::new(),
            spare_m2: Vec::new(),
            marker: PhantomData,
        }
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`NormalizeObservation::try_with_epsilon`] when invalid configuration should be rejected
    /// at construction time; an invalid value supplied here is rejected by the next fallible
    /// wrapper operation.
    #[must_use]
    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    /// Set epsilon while rejecting non-finite or non-positive values immediately.
    pub fn try_with_epsilon(mut self, epsilon: f64) -> Result<Self> {
        validate_epsilon(epsilon)?;
        self.epsilon = epsilon;
        Ok(self)
    }

    /// Number of observations folded into the running statistics so far.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count
    }

    /// Whether observations currently update the running statistics (`true`, the default) or the
    /// statistics are frozen and only the transform is applied (`false`). The name follows
    /// Python Gymnasium's `NormalizeObservation.update_running_mean` attribute.
    #[must_use]
    pub fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Freeze (`false`) or resume (`true`) statistic updates, e.g. to evaluate a policy with the
    /// exact normalization it was trained with, without evaluation observations perturbing the
    /// statistics training is still accumulating.
    ///
    /// # Frozen semantics
    ///
    /// While frozen, [`Wrapper::wrap_observation`] applies the same f64 transform as the updating
    /// path — widen each value to f64, compute `(x - mean) / sqrt(m2/count + epsilon)` entirely
    /// in f64 (the denominator is an f64 square root, never an f32 reciprocal), narrow back —
    /// with two deliberate differences from the updating path beyond skipping the update itself:
    ///
    /// - `count == 0` is the identity (nothing established yet, nothing transformed), exactly as
    ///   `RunningMeanStd::normalize_in_place` treats it.
    /// - NaN values pass through untouched instead of being rejected: a frozen transform declines
    ///   to "fix" (or fail on) upstream NaN it cannot fold into statistics anyway. Non-NaN
    ///   non-finite values flow through the arithmetic unvalidated (`±inf` stays `±inf`), whereas
    ///   the updating path rejects every non-finite observation before touching anything.
    pub fn set_update_running_mean(&mut self, update_running_mean: bool) {
        self.update_running_mean = update_running_mean;
    }

    fn validate_configuration(&self) -> Result<()> {
        validate_epsilon(self.epsilon)
    }

    fn validate_dimensions(&self, dimensions: usize) -> Result<()> {
        if !self.mean.is_empty() && dimensions != self.mean.len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservation dimensionality mismatch: wrapper expects {} element(s), got {dimensions}",
                self.mean.len()
            )));
        }
        Ok(())
    }

    /// Snapshot the running mean/variance statistics for checkpointing.
    #[must_use]
    pub fn state(&self) -> NormalizeObservationState {
        NormalizeObservationState {
            mean: self.mean.clone(),
            m2: self.m2.clone(),
            count: self.count,
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed:
    /// - `state.mean` and `state.m2` disagree in length (an internally inconsistent state), or
    /// - this wrapper has already established a dimensionality (from a prior
    ///   [`Wrapper::wrap_observation`] call) that differs from `state.mean`'s length.
    ///
    /// A wrapper that has not yet observed anything (fresh, or newly constructed for restoring a
    /// checkpoint) has no established dimensionality yet, so it accepts any internally consistent
    /// state and adopts its dimensionality.
    pub fn set_state(&mut self, state: NormalizeObservationState) -> Result<()> {
        let staged = RunningMeanStd::from_parts(state.mean, state.m2, state.count)?;
        if !self.mean.is_empty() && self.mean.len() != staged.mean().len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: wrapper expects {} \
                 element(s), state has {}",
                self.mean.len(),
                staged.mean().len()
            )));
        }
        // The validated estimator owns its buffers, so adopt them by move rather
        // than copying both vectors out of it.
        let (mean, m2, count) = staged.into_parts();
        self.mean = mean;
        self.m2 = m2;
        self.count = count;
        Ok(())
    }

    /// [`NormalizeObservation::set_state`], additionally proving the state against a
    /// caller-declared observation width.
    ///
    /// [`NormalizeObservation::set_state`]'s own dimensionality guard is vacuous on a fresh
    /// wrapper (no dimensionality established yet, so any internally consistent state is
    /// adopted) — exactly the checkpoint-restore situation. This variant lets the caller declare
    /// the width it knows from its environment, so restoring a checkpoint taken with a different
    /// observation layout is refused up front instead of surfacing later as a normalization
    /// mismatch. Empty statistic vectors declare no width and are accepted against any
    /// `expected_dimensions`. Explicitly sized zero-count vectors still establish that width.
    pub fn set_state_checked(
        &mut self,
        state: NormalizeObservationState,
        expected_dimensions: usize,
    ) -> Result<()> {
        if expected_dimensions == 0 {
            return Err(GymnasiumError::ValueError(
                "NormalizeObservation set_state_checked expects a non-zero observation width"
                    .to_string(),
            ));
        }
        if !state.mean.is_empty() && state.mean.len() != expected_dimensions {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: caller declared \
                 {expected_dimensions} element(s), state has {}",
                state.mean.len()
            )));
        }
        self.set_state(state)
    }
}

impl<E: Env> Default for NormalizeObservation<E> {
    fn default() -> Self {
        Self::new()
    }
}

impl<E: Env> NormalizeObservation<E>
where
    E::DType: Float,
{
    /// Stages the Welford update for `values` and rewrites them in place with the normalized
    /// result, returning the staged statistics.
    ///
    /// The staged statistics are deliberately NOT installed here: the caller commits them only
    /// once the normalized values have actually reached the backend, so an export/import error
    /// cannot advance wrapper state without changing the observation.
    fn stage_and_normalize(&mut self, values: &mut [E::DType]) -> Result<RunningMeanStd> {
        let sample = &mut self.sample_buffer;
        sample.clear();
        for (index, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "NormalizeObservation sample value at index {index} must be finite"
                )));
            }
            let converted = value.to_f64().ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "NormalizeObservation sample value at index {index} cannot be converted to f64"
                ))
            })?;
            if !converted.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "NormalizeObservation sample value at index {index} must be finite"
                )));
            }
            sample.push(converted);
        }

        // These parts are only ever written from an already validated estimator
        // (`set_state` and `commit`), so the staging copy does not re-prove them. The copy
        // refills the spare buffers instead of allocating new ones.
        let mut mean = std::mem::take(&mut self.spare_mean);
        mean.clone_from(&self.mean);
        let mut m2 = std::mem::take(&mut self.spare_m2);
        m2.clone_from(&self.m2);
        let mut staged = RunningMeanStd::from_validated_parts(mean, m2, self.count);
        staged.update(sample)?;
        staged.normalize_in_place(sample, self.epsilon)?;

        for (index, normalized) in sample.iter().enumerate() {
            let converted = num_traits::cast::<f64, E::DType>(*normalized).ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "NormalizeObservation normalized value at index {index} cannot be represented by the observation dtype"
                ))
            })?;
            if !converted.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "NormalizeObservation normalized value at index {index} became non-finite"
                )));
            }
        }

        // The validation pass above proves every pure f64-to-dtype cast before any borrowed
        // backend storage is touched. Repeating the same deterministic cast now avoids a full
        // converted-values staging allocation while preserving all-or-nothing mutation.
        for (index, normalized) in sample.iter().enumerate() {
            values[index] = num_traits::cast::<f64, E::DType>(*normalized)
                .expect("normalized value cast was validated in the preceding pass");
        }

        Ok(staged)
    }

    /// Installs previously staged statistics by consuming their owned buffers, keeping the
    /// outgoing ones as the next update's staging buffers.
    fn commit(&mut self, staged: RunningMeanStd) {
        let (mean, m2, count) = staged.into_parts();
        self.spare_mean = std::mem::replace(&mut self.mean, mean);
        self.spare_m2 = std::mem::replace(&mut self.m2, m2);
        self.count = count;
    }

    /// The frozen transform (see [`NormalizeObservation::set_update_running_mean`]): the f64
    /// normalization with the CURRENT statistics, touching neither the statistics nor NaN values.
    ///
    /// The transformed values are staged and copied back only after every element converted, so
    /// an error leaves `values` unchanged.
    fn apply_frozen(&self, values: &mut [E::DType]) -> Result<()> {
        self.validate_dimensions(values.len())?;
        if self.count == 0 {
            // No samples yet: identity, matching `RunningMeanStd::normalize_in_place`.
            return Ok(());
        }

        let count = self.count as f64;
        let mut staged = Vec::with_capacity(values.len());
        for (index, value) in values.iter().enumerate() {
            if value.is_nan() {
                // NaN passes through untouched (bit-preserved: the original dtype value is kept
                // rather than round-tripped through f64).
                staged.push(*value);
                continue;
            }
            let widened = value.to_f64().ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "NormalizeObservation sample value at index {index} cannot be converted to f64"
                ))
            })?;
            let denominator = (self.m2[index] / count + self.epsilon).sqrt();
            if !denominator.is_finite() || denominator <= 0.0 {
                return Err(GymnasiumError::ValueError(
                    "NormalizeObservation frozen statistics produced a non-finite or non-positive \
                     denominator"
                        .to_string(),
                ));
            }
            let normalized = (widened - self.mean[index]) / denominator;
            staged.push(
                num_traits::cast::<f64, E::DType>(normalized).ok_or_else(|| {
                    GymnasiumError::TypeError(format!(
                    "NormalizeObservation normalized value at index {index} cannot be represented \
                     by the observation dtype"
                ))
                })?,
            );
        }
        values.copy_from_slice(&staged);
        Ok(())
    }
}

impl<E: Env> Wrapper<E> for NormalizeObservation<E>
where
    E::DType: Float,
{
    /// Normalized observations need not remain inside the inner space's bounds. Publish its
    /// unbounded counterpart when available, while preserving spaces that cannot provide one.
    fn observation_space<'a>(
        &self,
        _env: &'a E,
        space: Cow<'a, E::ObservationSpace>,
    ) -> Cow<'a, E::ObservationSpace>
    where
        E::ObservationSpace: Clone,
    {
        match space.unbounded_like() {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }

    fn pre_step(&mut self, _env: &E) -> Result<()> {
        self.validate_configuration()
    }

    fn wrap_observation(&mut self, _env: &E, observation: &mut E::TensorLike) -> Result<()> {
        self.validate_configuration()?;
        if !self.update_running_mean {
            // Frozen: transform-only, statistics untouched (see `set_update_running_mean`).
            // The same borrowed-fast-path/owned-fallback split as below applies.
            if let Some(applied) =
                observation.with_host_write(|values| self.apply_frozen(values))?
            {
                return applied;
            }
            let mut values = observation.to_vec()?;
            self.apply_frozen(&mut values)?;
            if values.is_empty() {
                return Ok(());
            }
            return observation.replace_from_vec(values);
        }
        // Borrowed-host fast path: normalize in place without an owned round-trip. The write has
        // already landed by the time the closure returns, so the staged statistics are committed
        // straight after (an error inside the closure leaves both the values and the statistics
        // untouched). `Ok(None)` means the backend has no sound borrowed path and the owned
        // fallback below runs instead; an `Err` is a detected aliasing conflict and propagates
        // rather than degrading into a silent copy.
        if let Some(staged) = observation.with_host_write(|values| {
            if values.is_empty() {
                self.validate_dimensions(0)?;
                return Ok(None);
            }
            self.stage_and_normalize(values).map(Some)
        })? {
            if let Some(staged) = staged? {
                self.commit(staged);
            }
            return Ok(());
        }

        let mut values = observation.to_vec()?;
        let n = values.len();
        if n == 0 {
            self.validate_dimensions(0)?;
            return Ok(());
        }

        // Stage the Welford update on a copy of the running statistics until backend
        // replacement succeeds, so an export/import error cannot advance wrapper state
        // without changing the observation.
        let staged = self.stage_and_normalize(&mut values)?;

        observation.replace_from_vec(values)?;
        self.commit(staged);
        Ok(())
    }

    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        self.validate_configuration()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(any(feature = "burn", feature = "ndarray", feature = "serde"))]
    use super::*;
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    use crate::env::{EnvConfig, ResetReturn, StepReturn};
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    use crate::space::BoxSpace;

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    #[derive(Clone, Copy)]
    struct TestEnvConfig;

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    impl EnvConfig for TestEnvConfig {}

    /// Minimal [`Env`] whose observation/action tensor backend is generic, so the same
    /// scaffolding can be reused with any [`TensorLike`] implementation under test. Its
    /// `step`/`reset` are never exercised here: [`NormalizeObservation::wrap_observation`] is
    /// called directly against a hand-built observation.
    #[cfg(any(feature = "burn", feature = "ndarray"))]
    struct TestEnv<T> {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    #[cfg(any(feature = "burn", feature = "ndarray"))]
    impl<T> Env for TestEnv<T>
    where
        T: TensorLike<f32>,
    {
        type DType = f32;
        type TensorLike = T;
        type ActionDType = f32;
        type ActionTensorLike = T;
        type Config = TestEnvConfig;
        type ActionSpace = BoxSpace<f32>;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = ();

        fn action_space(&self) -> &Self::ActionSpace {
            &self.action_space
        }

        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }

        fn new(_cfg: Self::Config) -> Result<Self>
        where
            Self: Sized,
        {
            Ok(Self {
                action_space: BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
                marker: PhantomData,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeObservation tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by NormalizeObservation tests")
        }
    }

    #[cfg(feature = "ndarray")]
    type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;

    #[cfg(feature = "ndarray")]
    fn array(data: Vec<f32>) -> ArrayF32 {
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[data.len()]), data)
            .expect("valid test array")
    }

    #[cfg(feature = "ndarray")]
    struct RejectingReplacementTensor {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    #[cfg(feature = "ndarray")]
    impl TensorLike<f32> for RejectingReplacementTensor {
        fn shape(&self) -> std::borrow::Cow<'_, [usize]> {
            std::borrow::Cow::Borrowed(&self.shape)
        }

        fn from_shape_vec(_shape: &[usize], _data: Vec<f32>) -> Result<Self> {
            Err(GymnasiumError::ValueError(
                "replacement deliberately rejected".to_string(),
            ))
        }

        fn is_contiguous(&self) -> bool {
            true
        }

        fn ensure_contiguous(&mut self) -> Result<()> {
            Ok(())
        }

        fn to_vec(&self) -> Result<Vec<f32>> {
            Ok(self.values.clone())
        }
    }

    /// Dynamic-rank burn tensors DO expose a borrowed host view, so this
    /// exercises the `with_host_write` fast path end to end against a real backend.
    /// The genuinely borrow-less backends are covered by
    /// [`normalization_over_a_backend_without_borrowed_slices`] below.
    #[cfg(feature = "burn")]
    #[test]
    fn normalization_over_a_burn_backend_with_borrowed_host_views() {
        use crate::backend::burn::BurnTensor;

        let env = TestEnv::<BurnTensor<f32>>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<BurnTensor<f32>>>::new();
        let mut observation =
            BurnTensor::<f32>::from_shape_vec(&[2], vec![1.0, 2.0]).expect("valid burn tensor");

        // Precondition: this backend really is on the borrowed path.
        assert!(
            observation
                .with_host_read(<[f32]>::to_vec)
                .expect("no conflict")
                .is_some(),
            "fixture must exercise the borrowed-view path"
        );

        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("borrowed-view normalization must succeed");

        assert_eq!(wrapper.count(), 1);
        assert_eq!(
            observation.to_vec().expect("export normalized values"),
            vec![0.0, 0.0]
        );
    }

    /// The owned fallback against a backend that genuinely reports capability
    /// absence: ranked burn tensors inherit the `Ok(None)` defaults because their
    /// storage is not necessarily a host slice.
    #[cfg(feature = "burn")]
    #[test]
    fn normalization_over_a_backend_without_borrowed_slices() {
        type RankedBurnTensor1 = burn::tensor::Tensor<burn_ndarray::NdArray<f32>, 1>;

        let env = TestEnv::<RankedBurnTensor1>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<RankedBurnTensor1>>::new();
        let mut observation =
            <RankedBurnTensor1 as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.0])
                .expect("valid ranked burn tensor");

        // Precondition: this backend really has no borrowed path.
        assert!(
            <RankedBurnTensor1 as TensorLike<f32>>::with_host_read(&observation, <[f32]>::to_vec)
                .expect("no conflict")
                .is_none(),
            "fixture must exercise the owned fallback"
        );

        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("owned tensor export/import must support normalization");

        assert_eq!(wrapper.count(), 1);
        assert_eq!(
            <RankedBurnTensor1 as TensorLike<f32>>::to_vec(&observation)
                .expect("export normalized values"),
            vec![0.0, 0.0]
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn non_finite_observation_is_rejected_before_mutation() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        // Seed the running mean/variance with a couple of ordinary observations.
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0]))
            .expect("normal observation must normalize successfully");
        wrapper
            .wrap_observation(&env, &mut array(vec![2.0]))
            .expect("normal observation must normalize successfully");

        let state_before = wrapper.state();
        let mut nan_observation = array(vec![f32::NAN]);
        let error = wrapper
            .wrap_observation(&env, &mut nan_observation)
            .expect_err("a NaN observation must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(
            nan_observation[0].is_nan(),
            "the rejected value is unchanged"
        );
        assert_eq!(wrapper.state(), state_before);

        let mut infinite_observation = array(vec![f32::INFINITY]);
        let error = wrapper
            .wrap_observation(&env, &mut infinite_observation)
            .expect_err("an infinite observation must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert!(infinite_observation[0].is_infinite());
        assert_eq!(wrapper.state(), state_before);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn replacement_failure_keeps_observation_and_statistics_unchanged() {
        let env =
            TestEnv::<RejectingReplacementTensor>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<RejectingReplacementTensor>>::new();
        let mut observation = RejectingReplacementTensor {
            shape: vec![2],
            values: vec![1.0, 2.0],
        };

        let error = wrapper
            .wrap_observation(&env, &mut observation)
            .expect_err("replacement must fail");

        assert!(error.to_string().contains("deliberately rejected"));
        assert_eq!(observation.values, vec![1.0, 2.0]);
        assert_eq!(
            wrapper.state(),
            NormalizeObservationState {
                mean: Vec::new(),
                m2: Vec::new(),
                count: 0,
            }
        );
    }

    /// The staging buffers are reused across steps; a refused observation between ordinary ones
    /// must leave no trace in the statistics or in later outputs.
    #[cfg(feature = "ndarray")]
    #[test]
    fn refused_observation_between_updates_matches_an_uninterrupted_run() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut interrupted = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        let mut reference = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        let inputs = [
            vec![1.0, -2.0],
            vec![3.0, 4.0],
            vec![-1.5, 0.5],
            vec![2.0, -3.0],
        ];

        for (step, values) in inputs.into_iter().enumerate() {
            if step == 2 {
                let state_before = interrupted.state();
                interrupted
                    .wrap_observation(&env, &mut array(vec![5.0, f32::NAN]))
                    .expect_err("a NaN observation must be rejected");
                assert_eq!(interrupted.state(), state_before);
            }
            let mut interrupted_values = array(values.clone());
            let mut reference_values = array(values);
            interrupted
                .wrap_observation(&env, &mut interrupted_values)
                .expect("observation must normalize successfully");
            reference
                .wrap_observation(&env, &mut reference_values)
                .expect("observation must normalize successfully");
            assert_eq!(
                interrupted_values.mapv(f32::to_bits),
                reference_values.mapv(f32::to_bits)
            );
            assert_eq!(interrupted.state(), reference.state());
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn state_round_trip_reproduces_bit_identical_normalization() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut original = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        // Fold a handful of observations into the running statistics.
        for values in [vec![1.0, -2.0], vec![3.0, 4.0], vec![-1.5, 0.5]] {
            original
                .wrap_observation(&env, &mut array(values))
                .expect("observation must normalize successfully");
        }

        // Snapshot mid-training, then restore onto a completely fresh wrapper.
        let snapshot = original.state();
        let mut restored = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        restored
            .set_state(snapshot.clone())
            .expect("restoring a freshly snapshotted state must succeed");
        assert_eq!(
            restored.state(),
            snapshot,
            "state() immediately after set_state() must equal the snapshot"
        );

        // Drive both wrappers with identical subsequent inputs and compare outputs bit-for-bit.
        let mut original_next = array(vec![2.0, -3.0]);
        let mut restored_next = array(vec![2.0, -3.0]);
        original
            .wrap_observation(&env, &mut original_next)
            .expect("original wrapper must normalize successfully");
        restored
            .wrap_observation(&env, &mut restored_next)
            .expect("restored wrapper must normalize successfully");

        assert_eq!(
            original_next[0].to_bits(),
            restored_next[0].to_bits(),
            "restored wrapper must reproduce bit-identical output (dim 0)"
        );
        assert_eq!(
            original_next[1].to_bits(),
            restored_next[1].to_bits(),
            "restored wrapper must reproduce bit-identical output (dim 1)"
        );
        assert_eq!(
            original.state(),
            restored.state(),
            "running statistics must stay in lockstep after the restore"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_dimensionality_mismatch_against_established_shape() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0, 2.0]))
            .expect("observation must normalize successfully");

        let mismatched_state = NormalizeObservationState {
            mean: vec![0.0, 0.0, 0.0],
            m2: vec![0.0, 0.0, 0.0],
            count: 3,
        };

        let result = wrapper.set_state(mismatched_state);

        let err = result.expect_err(
            "restoring a state with a different dimensionality than the wrapper's established \
             shape must be rejected, not silently accepted or panicked on",
        );
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_internally_inconsistent_state() {
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();

        let inconsistent_state = NormalizeObservationState {
            mean: vec![0.0, 0.0],
            m2: vec![0.0, 0.0, 0.0],
            count: 1,
        };

        let result = wrapper.set_state(inconsistent_state);

        let err = result
            .expect_err("a state whose mean/m2 lengths disagree with each other must be rejected");
        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_rejects_non_finite_statistics_without_mutation() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0]))
            .expect("observation must normalize successfully");
        let before = wrapper.state();

        let error = wrapper
            .set_state(NormalizeObservationState {
                mean: vec![f64::NAN],
                m2: vec![0.0],
                count: 1,
            })
            .expect_err("non-finite restored statistics must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(wrapper.state(), before);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn try_with_epsilon_rejects_non_finite_configuration() {
        let error = NormalizeObservation::<TestEnv<ArrayF32>>::new()
            .try_with_epsilon(f64::NAN)
            .err()
            .expect("non-finite epsilon must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
    }

    /// The frozen-transform oracle: `(x_f64 - mean) / sqrt(m2/count + epsilon)` narrowed to f32,
    /// entirely in f64 with an f64 denominator. Matches Oniro's `FrozenObsNorm` bit for bit.
    #[cfg(feature = "ndarray")]
    fn frozen_expected(value: f32, state: &NormalizeObservationState, epsilon: f64) -> f32 {
        let variance = state.m2[0] / state.count as f64;
        ((f64::from(value) - state.mean[0]) / (variance + epsilon).sqrt()) as f32
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_wrapper_applies_the_f64_transform_without_touching_statistics() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        assert!(wrapper.update_running_mean(), "updates are on by default");
        for values in [vec![1.0], vec![3.0], vec![-2.0]] {
            wrapper
                .wrap_observation(&env, &mut array(values))
                .expect("observation must normalize successfully");
        }
        let state_before = wrapper.state();

        wrapper.set_update_running_mean(false);
        let mut observation = array(vec![2.5]);
        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("frozen transform must succeed");

        assert_eq!(
            wrapper.state(),
            state_before,
            "frozen statistics must be bit-unchanged"
        );
        assert_eq!(
            observation[0].to_bits(),
            frozen_expected(2.5, &state_before, 1e-8).to_bits(),
            "frozen transform must be the exact f64 path"
        );

        // Toggling updates back on resumes accumulation.
        wrapper.set_update_running_mean(true);
        wrapper
            .wrap_observation(&env, &mut array(vec![0.5]))
            .expect("observation must normalize successfully");
        assert_eq!(wrapper.count(), 4, "unfrozen wrapper resumes updating");
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_wrapper_is_identity_while_count_is_zero() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        wrapper.set_update_running_mean(false);

        let mut observation = array(vec![1.25, -3.5]);
        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("frozen transform must succeed");

        assert_eq!(
            observation[0].to_bits(),
            1.25_f32.to_bits(),
            "count == 0 must be a no-op, not a mean-0/scale-1 transform"
        );
        assert_eq!(observation[1].to_bits(), (-3.5_f32).to_bits());
        assert_eq!(wrapper.count(), 0);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_wrapper_passes_nan_through_untouched() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        for values in [vec![1.0, 2.0], vec![3.0, 6.0]] {
            wrapper
                .wrap_observation(&env, &mut array(values))
                .expect("observation must normalize successfully");
        }
        let state_before = wrapper.state();
        wrapper.set_update_running_mean(false);

        let nan = f32::from_bits(0x7fc0_1234); // NaN with a payload, to prove bit preservation
        let mut observation = array(vec![nan, 4.0]);
        wrapper
            .wrap_observation(&env, &mut observation)
            .expect("a NaN observation must pass through the frozen transform");

        assert_eq!(
            observation[0].to_bits(),
            nan.to_bits(),
            "NaN must pass through bit-untouched"
        );
        let expected = {
            let variance = state_before.m2[1] / state_before.count as f64;
            ((f64::from(4.0_f32) - state_before.mean[1]) / (variance + 1e-8).sqrt()) as f32
        };
        assert_eq!(
            observation[1].to_bits(),
            expected.to_bits(),
            "the non-NaN element is still normalized"
        );
        assert_eq!(wrapper.state(), state_before);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn frozen_wrapper_rejects_a_width_mismatch() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).expect("env construction");
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        wrapper
            .wrap_observation(&env, &mut array(vec![1.0, 2.0]))
            .expect("observation must normalize successfully");
        wrapper.set_update_running_mean(false);

        let mut observation = array(vec![1.0]);
        let error = wrapper
            .wrap_observation(&env, &mut observation)
            .expect_err("a frozen transform over the wrong width must be refused");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(observation[0], 1.0, "the rejected value is unchanged");
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn restored_observation_width_survives_zero_count_and_empty_input_shortcuts() {
        for count in [0, 3] {
            for update in [false, true] {
                let state = NormalizeObservationState {
                    mean: vec![0.0; 2],
                    m2: vec![0.0; 2],
                    count,
                };
                for values in [vec![], vec![1.0]] {
                    let env = TestEnv::<ArrayF32>::new(TestEnvConfig).unwrap();
                    let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
                    wrapper.set_state(state.clone()).unwrap();
                    wrapper.set_update_running_mean(update);
                    let mut observation = array(values.clone());
                    let before = observation.clone();
                    let error = wrapper
                        .wrap_observation(&env, &mut observation)
                        .unwrap_err();
                    assert!(error.to_string().contains("dimensionality"), "{error}");
                    assert_eq!(wrapper.state(), state);
                    assert_eq!(observation, before);

                    let env = TestEnv::<RejectingReplacementTensor>::new(TestEnvConfig).unwrap();
                    let mut wrapper =
                        NormalizeObservation::<TestEnv<RejectingReplacementTensor>>::new();
                    wrapper.set_state(state.clone()).unwrap();
                    wrapper.set_update_running_mean(update);
                    let mut observation = RejectingReplacementTensor {
                        shape: vec![values.len()],
                        values: values.clone(),
                    };
                    let error = wrapper
                        .wrap_observation(&env, &mut observation)
                        .unwrap_err();
                    assert!(error.to_string().contains("dimensionality"), "{error}");
                    assert_eq!(wrapper.state(), state);
                    assert_eq!(observation.values, values);
                }
            }
        }
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn empty_scalar_statistics_allow_empty_input_and_matching_zero_count_identity() {
        let env = TestEnv::<ArrayF32>::new(TestEnvConfig).unwrap();
        for update in [false, true] {
            let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
            wrapper.set_update_running_mean(update);
            let before = wrapper.state();
            wrapper.wrap_observation(&env, &mut array(vec![])).unwrap();
            assert_eq!(wrapper.state(), before);
            wrapper
                .wrap_observation(&env, &mut array(vec![1.0, 2.0]))
                .unwrap();
            assert_eq!(wrapper.count(), u64::from(update));

            let env = TestEnv::<RejectingReplacementTensor>::new(TestEnvConfig).unwrap();
            let mut wrapper = NormalizeObservation::<TestEnv<RejectingReplacementTensor>>::new();
            wrapper.set_update_running_mean(update);
            let before = wrapper.state();
            let mut observation = RejectingReplacementTensor {
                shape: vec![0],
                values: vec![],
            };
            wrapper.wrap_observation(&env, &mut observation).unwrap();
            assert_eq!(wrapper.state(), before);
            assert_eq!(observation.values, [] as [f32; 0]);
        }

        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        let state = NormalizeObservationState {
            mean: vec![0.0; 2],
            m2: vec![0.0; 2],
            count: 0,
        };
        wrapper.set_state(state.clone()).unwrap();
        wrapper.set_update_running_mean(false);
        let mut observation = array(vec![1.0, 2.0]);
        let before = observation.clone();
        wrapper.wrap_observation(&env, &mut observation).unwrap();
        assert_eq!(observation, before);
        assert_eq!(wrapper.state(), state);
    }

    #[cfg(feature = "ndarray")]
    #[test]
    fn set_state_checked_refuses_a_wrong_width_on_a_fresh_wrapper() {
        // The previously-vacuous case: a FRESH wrapper has no established dimensionality, so
        // plain `set_state` adopts any internally consistent width.
        let mut wrapper = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        let three_wide = NormalizeObservationState {
            mean: vec![0.5, 1.5, 2.5],
            m2: vec![0.1, 0.2, 0.3],
            count: 3,
        };

        let err = wrapper
            .set_state_checked(three_wide.clone(), 2)
            .expect_err("a declared width of 2 must refuse a 3-wide state on a fresh wrapper");
        assert!(matches!(err, GymnasiumError::ValueError(_)));
        assert_eq!(
            wrapper.count(),
            0,
            "the refused state must not be installed"
        );

        wrapper
            .set_state_checked(three_wide.clone(), 3)
            .expect("the matching declared width must be accepted");
        assert_eq!(wrapper.state(), three_wide);

        // An empty state declares no width and restores against any declared width.
        let mut fresh = NormalizeObservation::<TestEnv<ArrayF32>>::new();
        fresh
            .set_state_checked(
                NormalizeObservationState {
                    mean: Vec::new(),
                    m2: Vec::new(),
                    count: 0,
                },
                4,
            )
            .expect("an empty state is width-agnostic");
        let err = fresh
            .set_state_checked(three_wide, 0)
            .expect_err("a zero declared width is meaningless and must be refused");
        assert!(matches!(err, GymnasiumError::ValueError(_)));
    }

    #[cfg(feature = "serde")]
    #[test]
    fn state_serde_round_trip() {
        let state = NormalizeObservationState {
            mean: vec![1.0, -2.5, 3.75],
            m2: vec![0.25, 4.0, 0.0],
            count: 7,
        };

        let json = serde_json::to_string(&state).expect("state must serialize");
        let restored: NormalizeObservationState =
            serde_json::from_str(&json).expect("state must deserialize");

        assert_eq!(state, restored, "serde round-trip must be lossless");
    }
}
