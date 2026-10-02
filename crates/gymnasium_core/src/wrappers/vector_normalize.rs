//! Vector-level observation-normalization [`VectorWrapper`].

use core::marker::PhantomData;
use std::borrow::Cow;

use num_traits::{Float, ToPrimitive};

use crate::{
    GymnasiumError, Result,
    backend::TensorLike,
    env::{VectorEnv, VectorResetReturn},
    space::Space,
    wrappers::{
        normalize::NormalizeObservationState,
        stats::{RunningMeanStd, validate_epsilon},
        vector::VectorWrapper,
    },
};

/// Which rows of a batch a normalization pass touches, and whether it advances statistics.
enum Pass<'a> {
    /// Primary observations: the selected worker rows (every row when `None`) update the shared
    /// estimator, then every row is normalized with the resulting statistics.
    Primary(Option<&'a [bool]>),
    /// Final observations: transform-only. Only rows selected by the mask are normalized, with
    /// the current statistics, and no row advances the estimator.
    FinalOnly(&'a [bool]),
}

/// A [`VectorWrapper`] that rescales batched observations to (approximately) zero mean and unit
/// variance with **one** per-dimension running mean/variance estimator shared across *all*
/// `num_envs` worker lanes: `(x - μ) / sqrt(σ² + ε)`. The vectorized analogue of the scalar
/// [`NormalizeObservation`](super::normalize::NormalizeObservation).
///
/// Sharing is the entire point of this type. Attaching the scalar wrapper inside each worker of a
/// [`SyncVectorEnv`](crate::env::SyncVectorEnv) would give every worker its own estimator, each
/// seeing only `1 / num_envs` of the trajectory stream; the estimator here folds every worker row
/// of every batch into a single set of statistics, as Gymnasium's vector `NormalizeObservation`
/// does. Unlike Gymnasium's `RunningMeanStd`, which starts at mean 0, variance 1 and count `1e-4`,
/// the statistics start empty, so the first rows normalize to roughly ±1 (a single row to 0);
/// see the scalar wrapper.
///
/// # Semantics
///
/// - Both [`VectorEnv::step`] and [`VectorEnv::reset`] observations are updated and normalized:
///   [`WrappedVectorEnv`](super::vector::WrappedVectorEnv) routes both through
///   [`VectorWrapper::wrap_batched_observation`].
/// - Within one batch, the counted rows update the estimator first (in worker order), and only
///   then is every row normalized with the resulting statistics. A step counts every row,
///   including autoreset lanes: the scalar wrapper normalizes reset observations too. A masked
///   reset counts only the lanes it reset; the kept lanes' cached observations were counted when
///   first observed, and an all-false mask counts nothing.
/// - [`VectorWrapper::wrap_final_observations`] is transform-only: masked rows are normalized with
///   the statistics as of *after* the primary batch update, but contribute no update of their own.
///   Under `NextStep` a final observation was already counted as that worker's primary
///   observation. Under `SameStep` the terminal observation appears only as a final observation,
///   so it is never counted, and a one-lane `SameStep` vector does not match the scalar wrapper.
///   Gymnasium's vector wrapper supports `NextStep` only.
/// - Statistics accumulate across episodes and are never reset, matching the scalar wrapper and
///   Gymnasium.
/// - Running vectors are sized lazily from the first batch's row length. A later batch whose row
///   length disagrees is rejected with [`GymnasiumError::ValueError`] rather than silently
///   discarding the accumulated statistics.
///
/// A backend that exposes [`TensorLike::with_host_write`] is normalized in place without an owned
/// export/replacement round-trip. Backends without a sound borrowed path fall back to
/// [`TensorLike::to_vec`] plus [`TensorLike::replace_from_vec`]; a detected borrow conflict is
/// propagated instead of silently copied. Any statistics update is staged and every conversion is
/// validated before borrowed storage is touched; statistics are committed only after the tensor
/// write succeeds. Non-finite values in primary or final observation batches are rejected before
/// either the batch or running statistics are changed (updating mode; the frozen mode of
/// [`VectorNormalizeObservation::set_update_running_mean`] instead passes NaN through untouched).
pub struct VectorNormalizeObservation<V: VectorEnv> {
    stats: RunningMeanStd,
    epsilon: f64,
    update_running_mean: bool,
    /// The mask of the reset whose observations come next. A partial reset returns the cached
    /// observations of the lanes it kept, which were counted when first observed.
    reset_mask: Option<Vec<bool>>,
    /// Reused scratch, never part of the state: the widened batch and the estimator the next
    /// staged update is copied into. Installing an update swaps the outgoing statistics back in
    /// here.
    batch_buffer: Vec<f64>,
    spare_stats: RunningMeanStd,
    marker: PhantomData<fn() -> V>,
}

impl<V: VectorEnv> VectorNormalizeObservation<V> {
    /// Create a normalizer with the default numerical-stability epsilon (`1e-8`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            stats: RunningMeanStd::new(),
            epsilon: 1e-8,
            update_running_mean: true,
            reset_mask: None,
            batch_buffer: Vec::new(),
            spare_stats: RunningMeanStd::new(),
            marker: PhantomData,
        }
    }

    /// Set the numerical-stability epsilon added to the variance before the square root.
    ///
    /// This legacy fluent builder retains source compatibility. Use
    /// [`VectorNormalizeObservation::try_with_epsilon`] when invalid configuration should be
    /// rejected at construction time; an invalid value supplied here is rejected by the next
    /// fallible wrapper operation.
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

    /// Number of worker rows folded into the shared running statistics so far.
    ///
    /// This counts *rows*, not batches: after a reset plus `k` steps of an `n`-worker
    /// environment it is `n * (k + 1)`.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.stats.count()
    }

    /// Whether batches currently update the shared running statistics (`true`, the default) or
    /// the statistics are frozen and only the transform is applied (`false`). Kept symmetric with
    /// the scalar
    /// [`NormalizeObservation::update_running_mean`](super::normalize::NormalizeObservation::update_running_mean);
    /// the name follows Python Gymnasium's `update_running_mean` attribute.
    #[must_use]
    pub fn update_running_mean(&self) -> bool {
        self.update_running_mean
    }

    /// Freeze (`false`) or resume (`true`) statistic updates, e.g. to evaluate a policy with the
    /// exact normalization it was trained with, without evaluation batches perturbing the
    /// statistics training is still accumulating.
    ///
    /// # Frozen semantics
    ///
    /// While frozen, both [`VectorWrapper::wrap_batched_observation`] and
    /// [`VectorWrapper::wrap_final_observations`] are transform-only (the final-observation mask
    /// is still respected) and apply the same f64 transform as the updating path — widen each
    /// value to f64, compute `(x - mean) / sqrt(m2/count + epsilon)` entirely in f64 (the
    /// denominator is an f64 square root, never an f32 reciprocal), narrow back — with two
    /// deliberate differences from the updating path beyond skipping the update itself:
    ///
    /// - `count == 0` is the identity (nothing established yet, nothing transformed), exactly as
    ///   `RunningMeanStd::normalize_in_place` treats it.
    /// - NaN values pass through untouched instead of being rejected: a frozen transform declines
    ///   to "fix" (or fail on) upstream NaN it cannot fold into statistics anyway. Non-NaN
    ///   non-finite values flow through the arithmetic unvalidated (`±inf` stays `±inf`), whereas
    ///   the updating path rejects every non-finite batch before touching anything.
    pub fn set_update_running_mean(&mut self, update_running_mean: bool) {
        self.update_running_mean = update_running_mean;
    }

    fn validate_configuration(&self) -> Result<()> {
        validate_epsilon(self.epsilon)
    }

    /// Snapshot the shared running mean/variance statistics for checkpointing.
    ///
    /// Deliberately reuses the scalar wrapper's
    /// [`NormalizeObservationState`]: the two
    /// wrappers maintain the identical estimator, so a single-worker vector run and a scalar run
    /// produce interchangeable snapshots.
    #[must_use]
    pub fn state(&self) -> NormalizeObservationState {
        NormalizeObservationState {
            mean: self.stats.mean().to_vec(),
            m2: self.stats.m2().to_vec(),
            count: self.stats.count(),
        }
    }

    /// Restore previously snapshotted running statistics, e.g. when resuming training from a
    /// checkpoint.
    ///
    /// Returns [`GymnasiumError::ValueError`] instead of panicking when `state` cannot be
    /// installed:
    /// - `state.mean` and `state.m2` disagree in length (an internally inconsistent state), or
    /// - this wrapper has already established a row dimensionality (from a prior batch) that
    ///   differs from `state.mean`'s length.
    ///
    /// A wrapper that has not yet observed anything has no established dimensionality yet, so it
    /// accepts any internally consistent state and adopts its dimensionality.
    pub fn set_state(&mut self, state: NormalizeObservationState) -> Result<()> {
        let staged = RunningMeanStd::from_parts(state.mean, state.m2, state.count)?;
        let established = self.stats.mean().len();
        if established != 0 && established != staged.mean().len() {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: wrapper expects {} \
                 element(s), state has {}",
                established,
                staged.mean().len()
            )));
        }
        self.stats = staged;
        Ok(())
    }

    /// [`VectorNormalizeObservation::set_state`], additionally proving the state against a
    /// caller-declared per-worker observation width.
    ///
    /// [`VectorNormalizeObservation::set_state`]'s own dimensionality guard is vacuous on a fresh
    /// wrapper (no row dimensionality established yet, so any internally consistent state is
    /// adopted) — exactly the checkpoint-restore situation. This variant lets the caller declare
    /// the width it knows from its environment (`observation_space().shape()` element product),
    /// so restoring a checkpoint taken with a different observation layout is refused up front
    /// instead of surfacing later as a normalization mismatch. Empty statistic vectors declare
    /// no width and are accepted against any `expected_dimensions`. Explicitly sized zero-count
    /// vectors still establish that width.
    pub fn set_state_checked(
        &mut self,
        state: NormalizeObservationState,
        expected_dimensions: usize,
    ) -> Result<()> {
        if expected_dimensions == 0 {
            return Err(GymnasiumError::ValueError(
                "VectorNormalizeObservation set_state_checked expects a non-zero observation width"
                    .to_string(),
            ));
        }
        if !state.mean.is_empty() && state.mean.len() != expected_dimensions {
            return Err(GymnasiumError::ValueError(format!(
                "NormalizeObservationState dimensionality mismatch: caller declared \
                 {expected_dimensions} element(s) per worker row, state has {}",
                state.mean.len()
            )));
        }
        self.set_state(state)
    }
}

impl<V: VectorEnv> Default for VectorNormalizeObservation<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: VectorEnv> VectorNormalizeObservation<V>
where
    V::DType: Float,
{
    fn validate_pass(num_envs: usize, pass: &Pass<'_>) -> Result<()> {
        if let Pass::FinalOnly(mask) | Pass::Primary(Some(mask)) = pass
            && mask.len() != num_envs
        {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation final-observation mask has {} element(s), expected {}",
                mask.len(),
                num_envs
            )));
        }
        Ok(())
    }

    fn pass_selects(pass: &Pass<'_>, worker_index: usize) -> bool {
        match pass {
            Pass::Primary(_) => true,
            Pass::FinalOnly(mask) => mask.get(worker_index).copied().unwrap_or(false),
        }
    }

    /// Normalize one logical host slice after its provider guard has been acquired.
    ///
    /// The boolean reports whether values changed. The optional statistics value is committed by
    /// the caller only after an owned fallback has been replaced successfully (or immediately
    /// after this helper returns through the borrowed-write path).
    fn normalize_updating_values(
        &mut self,
        num_envs: usize,
        values: &mut [V::DType],
        pass: &Pass<'_>,
    ) -> Result<(bool, Option<RunningMeanStd>)> {
        let staged_values = &mut self.batch_buffer;
        staged_values.clear();
        for (index, value) in values.iter().enumerate() {
            if !value.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeObservation sample value at index {index} must be finite"
                )));
            }
            let converted = value.to_f64().ok_or_else(|| {
                GymnasiumError::TypeError(format!(
                    "VectorNormalizeObservation sample value at index {index} cannot be converted to f64"
                ))
            })?;
            if !converted.is_finite() {
                return Err(GymnasiumError::ValueError(format!(
                    "VectorNormalizeObservation sample value at index {index} must be finite"
                )));
            }
            staged_values.push(converted);
        }

        if num_envs == 0 {
            return Ok((false, None));
        }
        if values.len() % num_envs != 0 {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation expects a batched observation whose element count is \
                 divisible by num_envs ({num_envs}), got {} element(s)",
                values.len()
            )));
        }
        let row_len = values.len() / num_envs;
        let established = self.stats.mean().len();
        if established != 0 && established != row_len {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation dimensionality mismatch: expected {established} \
                 element(s) per worker row, got {row_len}"
            )));
        }
        if row_len == 0 {
            return Ok((false, None));
        }

        // The primary pass stages the update on a copy of the running statistics, refilling
        // the spare estimator's buffers. The final-observation pass is transform-only and pays
        // no statistics copy.
        let staged = match pass {
            Pass::Primary(update_mask) => {
                let mut staged = std::mem::take(&mut self.spare_stats);
                staged.clone_from(&self.stats);
                // Every counted worker row updates the shared estimator before any row is
                // normalized, so all lanes of one batch are normalized with the same statistics.
                for (worker_index, row) in staged_values.chunks(row_len).enumerate() {
                    if update_mask.is_none_or(|mask| mask[worker_index]) {
                        staged.update(row)?;
                    }
                }
                Some(staged)
            }
            Pass::FinalOnly(_) => None,
        };
        let stats = staged.as_ref().unwrap_or(&self.stats);
        for (worker_index, row) in staged_values.chunks_mut(row_len).enumerate() {
            if Self::pass_selects(pass, worker_index) {
                stats.normalize_in_place(row, self.epsilon)?;
            }
        }

        let changed = (0..num_envs).any(|worker_index| Self::pass_selects(pass, worker_index));
        if !changed {
            return Ok((false, staged));
        }

        // Validate every deterministic cast before touching borrowed provider storage. Repeating
        // the cast in the write pass avoids another full-size converted-values allocation while
        // retaining all-or-nothing mutation.
        for (worker_index, row) in staged_values.chunks(row_len).enumerate() {
            if !Self::pass_selects(pass, worker_index) {
                continue;
            }
            for (index, normalized) in row.iter().enumerate() {
                let converted = num_traits::cast::<f64, V::DType>(*normalized).ok_or_else(|| {
                    GymnasiumError::TypeError(format!(
                        "VectorNormalizeObservation normalized value at row {worker_index}, index {index} cannot be represented by the observation dtype"
                    ))
                })?;
                if !converted.is_finite() {
                    return Err(GymnasiumError::ValueError(format!(
                        "VectorNormalizeObservation normalized value at row {worker_index}, index {index} became non-finite"
                    )));
                }
            }
        }
        for (worker_index, (chunk, row)) in values
            .chunks_mut(row_len)
            .zip(staged_values.chunks(row_len))
            .enumerate()
        {
            if !Self::pass_selects(pass, worker_index) {
                continue;
            }
            for (value, normalized) in chunk.iter_mut().zip(row.iter()) {
                *value = num_traits::cast::<f64, V::DType>(*normalized)
                    .expect("normalized value cast was validated in the preceding pass");
            }
        }

        Ok((true, staged))
    }

    /// Shared body of both observation hooks, so the primary and final-observation paths cannot
    /// drift apart in anything but the row selection and the stat-update policy encoded in
    /// `pass`.
    fn normalize_batch(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        pass: Pass<'_>,
    ) -> Result<()> {
        self.validate_configuration()?;
        let num_envs = env.num_envs();
        Self::validate_pass(num_envs, &pass)?;
        if !self.update_running_mean {
            // Frozen: transform-only for BOTH passes, statistics untouched
            // (see `set_update_running_mean`).
            return self.frozen_normalize_batch(env, observations, &pass);
        }
        if let Some(outcome) = observations
            .with_host_write(|values| self.normalize_updating_values(num_envs, values, &pass))?
        {
            let (_, staged) = outcome?;
            if let Some(staged) = staged {
                self.install(staged);
            }
            return Ok(());
        }

        let mut values = observations.to_vec()?;
        let (changed, staged) = self.normalize_updating_values(num_envs, &mut values, &pass)?;
        if changed {
            observations.replace_from_vec(values)?;
        }
        if let Some(staged) = staged {
            self.install(staged);
        }
        Ok(())
    }

    /// Installs previously staged statistics, keeping the outgoing estimator as the next
    /// update's staging buffers.
    fn install(&mut self, staged: RunningMeanStd) {
        self.spare_stats = std::mem::replace(&mut self.stats, staged);
    }

    fn frozen_normalize_values(
        &self,
        num_envs: usize,
        values: &mut [V::DType],
        pass: &Pass<'_>,
    ) -> Result<bool> {
        if num_envs == 0 {
            return Ok(false);
        }
        if values.len() % num_envs != 0 {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation expects a batched observation whose element count is \
                 divisible by num_envs ({num_envs}), got {} element(s)",
                values.len()
            )));
        }
        let row_len = values.len() / num_envs;
        let established = self.stats.mean().len();
        if established != 0 && established != row_len {
            return Err(GymnasiumError::ValueError(format!(
                "VectorNormalizeObservation dimensionality mismatch: expected {established} \
                 element(s) per worker row, got {row_len}"
            )));
        }
        if row_len == 0 || self.stats.count() == 0 {
            return Ok(false);
        }

        let count = self.stats.count() as f64;
        let mean = self.stats.mean();
        let denominators = self
            .stats
            .m2()
            .iter()
            .map(|m2| (m2 / count + self.epsilon).sqrt())
            .collect::<Vec<f64>>();
        if denominators
            .iter()
            .any(|denominator| !denominator.is_finite() || *denominator <= 0.0)
        {
            return Err(GymnasiumError::ValueError(
                "VectorNormalizeObservation frozen statistics produced a non-finite or \
                 non-positive denominator"
                    .to_string(),
            ));
        }

        let changed = (0..num_envs).any(|worker_index| Self::pass_selects(pass, worker_index));
        if !changed {
            return Ok(false);
        }

        // Validate all conversions before the second, mutation-only pass.
        for (worker_index, row) in values.chunks(row_len).enumerate() {
            if !Self::pass_selects(pass, worker_index) {
                continue;
            }
            for (index, value) in row.iter().enumerate() {
                if value.is_nan() {
                    continue;
                }
                let widened = value.to_f64().ok_or_else(|| {
                    GymnasiumError::TypeError(format!(
                        "VectorNormalizeObservation sample value at row {worker_index}, index {index} cannot be converted to f64"
                    ))
                })?;
                let normalized = (widened - mean[index]) / denominators[index];
                num_traits::cast::<f64, V::DType>(normalized).ok_or_else(|| {
                    GymnasiumError::TypeError(format!(
                        "VectorNormalizeObservation normalized value at row {worker_index}, index {index} cannot be represented by the observation dtype"
                    ))
                })?;
            }
        }
        for (worker_index, row) in values.chunks_mut(row_len).enumerate() {
            if !Self::pass_selects(pass, worker_index) {
                continue;
            }
            for (index, value) in row.iter_mut().enumerate() {
                if value.is_nan() {
                    continue;
                }
                let widened = value
                    .to_f64()
                    .expect("sample conversion was validated in the preceding pass");
                let normalized = (widened - mean[index]) / denominators[index];
                *value = num_traits::cast::<f64, V::DType>(normalized)
                    .expect("normalized value cast was validated in the preceding pass");
            }
        }
        Ok(true)
    }

    /// The frozen counterpart of [`VectorNormalizeObservation::normalize_batch`] (see
    /// [`VectorNormalizeObservation::set_update_running_mean`]): the f64 transform with the
    /// CURRENT statistics over the rows `pass` selects, touching neither the statistics nor NaN
    /// values. The batch is rewritten only after every selected element converted, so an error
    /// leaves the observations unchanged.
    fn frozen_normalize_batch(
        &self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        pass: &Pass<'_>,
    ) -> Result<()> {
        let num_envs = env.num_envs();
        Self::validate_pass(num_envs, pass)?;
        if let Some(applied) = observations
            .with_host_write(|values| self.frozen_normalize_values(num_envs, values, pass))?
        {
            applied?;
            return Ok(());
        }

        let mut values = observations.to_vec()?;
        if self.frozen_normalize_values(num_envs, &mut values, pass)? {
            observations.replace_from_vec(values)?;
        }
        Ok(())
    }
}

impl<V: VectorEnv> VectorWrapper<V> for VectorNormalizeObservation<V>
where
    V::DType: Float,
{
    fn pre_step(&mut self, _env: &V) -> Result<()> {
        self.reset_mask = None;
        self.validate_configuration()
    }

    fn pre_reset(&mut self, _env: &V) -> Result<()> {
        self.reset_mask = None;
        self.validate_configuration()
    }

    fn wrap_reset_return(
        &mut self,
        _env: &V,
        reset_return: &mut VectorResetReturn<V>,
    ) -> Result<()> {
        self.reset_mask = Some(reset_return.reset_mask.clone());
        Ok(())
    }

    fn wrap_batched_observation(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        let reset_mask = self.reset_mask.take();
        self.normalize_batch(env, observations, Pass::Primary(reset_mask.as_deref()))
    }

    fn wrap_final_observations(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        mask: &[bool],
    ) -> Result<()> {
        self.normalize_batch(env, observations, Pass::FinalOnly(mask))
    }

    /// A normalized observation need not inhabit the inner env's bounded box, so declare the
    /// unbounded counterpart when the space has one ([`Space::unbounded_like`]; float boxes do).
    /// A space without an unbounded counterpart is left unchanged — the pre-existing behavior,
    /// in which the inner env's declared bounds may reject normalized values.
    fn observation_space<'a>(
        &self,
        _env: &'a V,
        space: Cow<'a, V::ObservationSpace>,
    ) -> Cow<'a, V::ObservationSpace>
    where
        V::ObservationSpace: Clone,
    {
        match space.unbounded_like() {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }

    /// Batched counterpart of the [`VectorWrapper::observation_space`] override above.
    fn batched_observation_space<'a>(
        &self,
        _env: &'a V,
        space: Cow<'a, V::BatchedObservationSpace>,
    ) -> Cow<'a, V::BatchedObservationSpace>
    where
        V::BatchedObservationSpace: Clone,
    {
        match space.unbounded_like() {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::env::{
        Env, EnvConfig, Info, ResetReturn, StepReturn, SyncVectorEnv, VectorAutoResetMode,
    };
    use crate::space::{BoxSpace, DiscreteSpace};

    type Obs = ndarray::Array<f32, ndarray::IxDyn>;
    type Act = ndarray::Array<usize, ndarray::IxDyn>;

    #[derive(Clone, Copy)]
    struct ProbeConfig;

    impl EnvConfig for ProbeConfig {}

    /// Minimal [`Env`]; `step`/`reset` are never exercised here, the hooks are driven directly
    /// against hand-built batches.
    struct ProbeEnv<T = Obs> {
        action_space: DiscreteSpace,
        observation_space: BoxSpace<f32>,
        marker: PhantomData<fn() -> T>,
    }

    impl<T: TensorLike<f32>> Env for ProbeEnv<T> {
        type DType = f32;
        type TensorLike = T;
        type ActionDType = usize;
        type ActionTensorLike = Act;
        type Config = ProbeConfig;
        type ActionSpace = DiscreteSpace;
        type ObservationSpace = BoxSpace<f32>;
        type RewardType = f32;
        type InfoType = Info;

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
                action_space: DiscreteSpace::new(2)?,
                observation_space: BoxSpace::new_identical_bounds(vec![1], -1_000.0, 1_000.0)?,
                marker: PhantomData,
            })
        }

        fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by VectorNormalizeObservation unit tests")
        }

        fn reset(&mut self) -> Result<ResetReturn<Self>>
        where
            Self: Sized,
        {
            unimplemented!("not exercised by VectorNormalizeObservation unit tests")
        }
    }

    type ProbeVectorEnv<T = Obs> = SyncVectorEnv<ProbeEnv<T>>;

    fn probe_env(num_envs: usize) -> ProbeVectorEnv {
        probe_env_with_tensor::<Obs>(num_envs)
    }

    fn probe_env_with_tensor<T: TensorLike<f32>>(num_envs: usize) -> ProbeVectorEnv<T> {
        SyncVectorEnv::from_envs(
            (0..num_envs)
                .map(|_| ProbeEnv::new(ProbeConfig).expect("probe env"))
                .collect(),
            VectorAutoResetMode::Disabled,
        )
        .expect("probe vector env")
    }

    /// No borrowed host capability, and any attempted replacement fails. Rejection tests must
    /// report a dimension error before reaching this backend failure.
    struct RejectingReplacementTensor {
        shape: Vec<usize>,
        values: Vec<f32>,
    }

    impl TensorLike<f32> for RejectingReplacementTensor {
        fn shape(&self) -> Cow<'_, [usize]> {
            Cow::Borrowed(&self.shape)
        }

        fn from_shape_vec(_shape: &[usize], _values: Vec<f32>) -> Result<Self> {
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

    fn batch(num_envs: usize, values: Vec<f32>) -> Obs {
        let row_len = values.len() / num_envs;
        Obs::from_shape_vec(ndarray::IxDyn(&[num_envs, row_len]), values).expect("valid batch")
    }

    fn flat(observations: &Obs) -> Vec<f32> {
        observations.as_slice().expect("contiguous batch").to_vec()
    }

    #[test]
    fn every_worker_row_updates_the_single_shared_estimator() {
        let env = probe_env(3);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut observations = batch(3, vec![1.0, 2.0, 3.0]);

        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect("batch must normalize");

        assert_eq!(
            wrapper.count(),
            3,
            "one update per worker row, not per batch"
        );
        let state = wrapper.state();
        assert_eq!(
            state.mean.len(),
            1,
            "row dimensionality is elements / num_envs"
        );
        assert!(
            (state.mean[0] - 2.0).abs() < 1e-12,
            "mean over all three lanes"
        );
    }

    #[test]
    fn final_observations_are_transform_only_and_respect_the_mask() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut primary = batch(2, vec![0.0, 4.0]);
        wrapper
            .wrap_batched_observation(&env, &mut primary)
            .expect("primary batch must normalize");
        let stats_after_primary = wrapper.state();

        let mut finals = batch(2, vec![10.0, 20.0]);
        wrapper
            .wrap_final_observations(&env, &mut finals, &[true, false])
            .expect("final batch must normalize");

        assert_eq!(
            wrapper.state(),
            stats_after_primary,
            "final observations must not advance the shared statistics"
        );
        let finals = flat(&finals);
        let variance = stats_after_primary.m2[0] / stats_after_primary.count as f64;
        let expected = ((10.0 - stats_after_primary.mean[0]) / (variance + 1e-8).sqrt()) as f32;
        assert!(
            (finals[0] - expected).abs() <= expected.abs() * 1e-6,
            "masked row must be normalized with the post-primary statistics: \
             got {} expected {expected}",
            finals[0]
        );
        assert_eq!(
            finals[1], 20.0,
            "an unmasked row must be left exactly as the environment produced it"
        );
    }

    #[test]
    fn a_row_length_change_is_rejected_without_discarding_statistics() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0]))
            .expect("first batch establishes the row dimensionality");
        let before = wrapper.state();

        let err = wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0, 3.0, 4.0]))
            .expect_err("a later batch with a different row length must be rejected");

        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
        assert_eq!(
            wrapper.state(),
            before,
            "a rejected batch must leave the statistics unchanged"
        );
    }

    #[test]
    fn a_batch_that_is_not_divisible_by_num_envs_is_rejected() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut ragged =
            Obs::from_shape_vec(ndarray::IxDyn(&[3]), vec![1.0, 2.0, 3.0]).expect("valid tensor");

        let err = wrapper
            .wrap_batched_observation(&env, &mut ragged)
            .expect_err("an element count that is not a multiple of num_envs must be rejected");

        assert!(
            matches!(err, GymnasiumError::ValueError(_)),
            "unexpected error variant: {err:?}"
        );
        assert_eq!(wrapper.count(), 0);
    }

    #[test]
    fn non_finite_batch_is_rejected_before_mutation() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut observations = batch(2, vec![1.0, f32::NAN]);

        let error = wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect_err("a non-finite observation must be rejected");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(flat(&observations)[0], 1.0);
        assert!(flat(&observations)[1].is_nan());
        assert_eq!(wrapper.count(), 0);
    }

    #[test]
    fn stats_failure_after_one_row_leaves_tensor_and_state_unchanged() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .set_state(NormalizeObservationState {
                mean: vec![0.0],
                m2: vec![0.0],
                count: u64::MAX - 1,
            })
            .expect("a max-minus-one count is a valid restored state");
        let state_before = wrapper.state();
        let mut observations = batch(2, vec![0.0, 0.0]);
        let values_before = flat(&observations);

        let error = wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect_err("the second row must report count overflow");

        assert!(matches!(error, GymnasiumError::ValueError(_)));
        assert_eq!(flat(&observations), values_before);
        assert_eq!(wrapper.state(), state_before);
    }

    /// The staging buffers are reused across batches; a refused batch and a transform-only
    /// final pass between ordinary batches must leave no trace in later statistics or outputs.
    #[test]
    fn refused_batch_between_updates_matches_an_uninterrupted_run() {
        let env = probe_env(2);
        let mut interrupted = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let mut reference = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        let inputs = [
            vec![1.0, -2.0, 3.0, 4.0],
            vec![-1.5, 0.5, 2.0, -3.0],
            vec![7.0, 1.0, -4.0, 0.25],
        ];

        for (step, values) in inputs.into_iter().enumerate() {
            if step == 1 {
                let state_before = interrupted.state();
                interrupted
                    .wrap_batched_observation(&env, &mut batch(2, vec![5.0, 1.0, f32::NAN, 2.0]))
                    .expect_err("a non-finite batch must be rejected");
                interrupted
                    .wrap_final_observations(
                        &env,
                        &mut batch(2, vec![9.0, 8.0, 7.0, 6.0]),
                        &[true, false],
                    )
                    .expect("final batch must normalize");
                assert_eq!(interrupted.state(), state_before);
            }
            let mut interrupted_values = batch(2, values.clone());
            let mut reference_values = batch(2, values);
            interrupted
                .wrap_batched_observation(&env, &mut interrupted_values)
                .expect("batch must normalize");
            reference
                .wrap_batched_observation(&env, &mut reference_values)
                .expect("batch must normalize");
            assert_eq!(
                interrupted_values.mapv(f32::to_bits),
                reference_values.mapv(f32::to_bits)
            );
            assert_eq!(interrupted.state(), reference.state());
        }
    }

    #[test]
    fn cast_failure_leaves_tensor_and_state_unchanged() {
        let env = probe_env(1);
        let max = f64::from(f32::MAX);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .set_state(NormalizeObservationState {
                mean: vec![-max],
                m2: vec![1.0 - 1e-8],
                count: 1,
            })
            .expect("finite restored statistics must be accepted");
        let state_before = wrapper.state();
        let mut observations = batch(1, vec![f32::MAX]);
        let values_before = flat(&observations);

        let error = wrapper
            .wrap_final_observations(&env, &mut observations, &[true])
            .expect_err("a normalized value outside f32 must be rejected");

        assert!(matches!(
            error,
            GymnasiumError::TypeError(_) | GymnasiumError::ValueError(_)
        ));
        assert!(
            error.to_string().contains("normalized value"),
            "unexpected cast error: {error}"
        );
        assert_eq!(flat(&observations), values_before);
        assert_eq!(wrapper.state(), state_before);
    }

    #[test]
    fn set_state_rejects_a_dimensionality_mismatch_and_an_inconsistent_state() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0]))
            .expect("first batch establishes the row dimensionality");

        let mismatched = NormalizeObservationState {
            mean: vec![0.0, 0.0],
            m2: vec![0.0, 0.0],
            count: 2,
        };
        assert!(
            matches!(
                wrapper.set_state(mismatched),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state whose dimensionality differs from the established one must be rejected"
        );

        let inconsistent = NormalizeObservationState {
            mean: vec![0.0],
            m2: vec![0.0, 0.0],
            count: 1,
        };
        assert!(
            matches!(
                VectorNormalizeObservation::<ProbeVectorEnv>::new().set_state(inconsistent),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state whose mean/m2 lengths disagree must be rejected"
        );

        let before = wrapper.state();
        let invalid = NormalizeObservationState {
            mean: vec![f64::NAN, 0.0],
            m2: vec![0.0, 0.0],
            count: 2,
        };
        assert!(
            matches!(
                wrapper.set_state(invalid),
                Err(GymnasiumError::ValueError(_))
            ),
            "a state with a non-finite mean must be rejected"
        );
        assert_eq!(
            wrapper.state(),
            before,
            "rejected state must not mutate the wrapper"
        );
    }

    #[test]
    fn with_epsilon_overrides_the_default_variance_floor() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new().with_epsilon(1.0);
        let mut observations = batch(2, vec![0.0, 0.0]);

        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect("batch must normalize");

        // Zero variance plus epsilon 1.0 leaves the centered value unscaled.
        assert_eq!(flat(&observations), vec![0.0, 0.0]);

        let mut next = batch(2, vec![2.0, 2.0]);
        wrapper
            .wrap_batched_observation(&env, &mut next)
            .expect("batch must normalize");
        let state = wrapper.state();
        let variance = state.m2[0] / state.count as f64;
        let expected = ((2.0 - state.mean[0]) / (variance + 1.0).sqrt()) as f32;
        assert!((flat(&next)[0] - expected).abs() < 1e-6);
    }

    #[test]
    fn try_with_epsilon_rejects_non_finite_configuration() {
        let error = VectorNormalizeObservation::<ProbeVectorEnv>::new()
            .try_with_epsilon(f64::INFINITY)
            .err()
            .expect("non-finite epsilon must be rejected");
        assert!(matches!(error, GymnasiumError::ValueError(_)));
    }

    /// The frozen-transform oracle: `(x_f64 - mean) / sqrt(m2/count + epsilon)` narrowed to f32,
    /// entirely in f64 with an f64 denominator. Matches Oniro's `FrozenObsNorm` bit for bit.
    fn frozen_expected(value: f32, state: &NormalizeObservationState, dim: usize) -> f32 {
        let variance = state.m2[dim] / state.count as f64;
        ((f64::from(value) - state.mean[dim]) / (variance + 1e-8).sqrt()) as f32
    }

    #[test]
    fn frozen_wrapper_transforms_batches_without_advancing_statistics() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        assert!(wrapper.update_running_mean(), "updates are on by default");
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![0.0, 4.0]))
            .expect("primary batch must normalize");
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![2.0, 6.0]))
            .expect("primary batch must normalize");
        let state_before = wrapper.state();

        wrapper.set_update_running_mean(false);
        let mut frozen_batch = batch(2, vec![5.0, -1.0]);
        wrapper
            .wrap_batched_observation(&env, &mut frozen_batch)
            .expect("frozen batch must transform");

        assert_eq!(
            wrapper.state(),
            state_before,
            "frozen statistics must be bit-unchanged"
        );
        let frozen = flat(&frozen_batch);
        assert_eq!(
            frozen[0].to_bits(),
            frozen_expected(5.0, &state_before, 0).to_bits(),
            "frozen transform must be the exact f64 path (row 0)"
        );
        assert_eq!(
            frozen[1].to_bits(),
            frozen_expected(-1.0, &state_before, 0).to_bits(),
            "frozen transform must be the exact f64 path (row 1)"
        );

        // Toggling updates back on resumes accumulation.
        wrapper.set_update_running_mean(true);
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 1.0]))
            .expect("primary batch must normalize");
        assert_eq!(wrapper.count(), 6, "unfrozen wrapper resumes updating");
    }

    #[test]
    fn frozen_wrapper_is_identity_while_count_is_zero() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper.set_update_running_mean(false);

        let mut observations = batch(2, vec![1.25, -3.5]);
        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .expect("frozen batch must transform");

        let frozen = flat(&observations);
        assert_eq!(
            frozen[0].to_bits(),
            1.25_f32.to_bits(),
            "count == 0 must be a no-op, not a mean-0/scale-1 transform"
        );
        assert_eq!(frozen[1].to_bits(), (-3.5_f32).to_bits());
        assert_eq!(wrapper.count(), 0);
    }

    #[test]
    fn restored_vector_width_survives_zero_count_and_empty_input_shortcuts() {
        let env = probe_env(2);
        for count in [0, 3] {
            for update in [false, true] {
                for finals in [false, true] {
                    let state = NormalizeObservationState {
                        mean: vec![0.0; 2],
                        m2: vec![0.0; 2],
                        count,
                    };
                    for values in [vec![], vec![1.0, 2.0]] {
                        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
                        wrapper.set_state(state.clone()).unwrap();
                        wrapper.set_update_running_mean(update);
                        let mut observations = batch(2, values.clone());
                        let before = observations.clone();
                        let result = if finals {
                            wrapper.wrap_final_observations(&env, &mut observations, &[true, false])
                        } else {
                            wrapper.wrap_batched_observation(&env, &mut observations)
                        };
                        let error = result.unwrap_err();
                        assert!(error.to_string().contains("dimensionality"), "{error}");
                        assert_eq!(wrapper.state(), state);
                        assert_eq!(observations, before);

                        let env = probe_env_with_tensor::<RejectingReplacementTensor>(2);
                        let mut wrapper = VectorNormalizeObservation::<
                            ProbeVectorEnv<RejectingReplacementTensor>,
                        >::new();
                        wrapper.set_state(state.clone()).unwrap();
                        wrapper.set_update_running_mean(update);
                        let mut observations = RejectingReplacementTensor {
                            shape: vec![2, values.len() / 2],
                            values: values.clone(),
                        };
                        let result = if finals {
                            wrapper.wrap_final_observations(&env, &mut observations, &[true, false])
                        } else {
                            wrapper.wrap_batched_observation(&env, &mut observations)
                        };
                        let error = result.unwrap_err();
                        assert!(error.to_string().contains("dimensionality"), "{error}");
                        assert_eq!(wrapper.state(), state);
                        assert_eq!(observations.values, values);
                    }
                }
            }
        }
    }

    #[test]
    fn empty_vector_statistics_allow_empty_rows_and_matching_zero_count_identity() {
        let env = probe_env(2);
        for update in [false, true] {
            let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
            wrapper.set_update_running_mean(update);
            let before = wrapper.state();
            wrapper
                .wrap_batched_observation(&env, &mut batch(2, vec![]))
                .unwrap();
            wrapper
                .wrap_final_observations(&env, &mut batch(2, vec![]), &[true, false])
                .unwrap();
            assert_eq!(wrapper.state(), before);
            wrapper
                .wrap_batched_observation(&env, &mut batch(2, vec![1.0, 2.0, 3.0, 4.0]))
                .unwrap();
            assert_eq!(wrapper.count(), if update { 2 } else { 0 });
        }

        let env = probe_env_with_tensor::<RejectingReplacementTensor>(2);
        let mut wrapper =
            VectorNormalizeObservation::<ProbeVectorEnv<RejectingReplacementTensor>>::new();
        let state = NormalizeObservationState {
            mean: vec![0.0; 2],
            m2: vec![0.0; 2],
            count: 0,
        };
        wrapper.set_state(state.clone()).unwrap();
        wrapper.set_update_running_mean(false);
        let values = vec![1.0, 2.0, 3.0, 4.0];
        let mut observations = RejectingReplacementTensor {
            shape: vec![2, 2],
            values: values.clone(),
        };
        wrapper
            .wrap_batched_observation(&env, &mut observations)
            .unwrap();
        wrapper
            .wrap_final_observations(&env, &mut observations, &[true, false])
            .unwrap();
        assert_eq!(observations.values, values);
        assert_eq!(wrapper.state(), state);
    }

    #[test]
    fn frozen_final_observations_respect_the_mask_and_pass_nan_through() {
        let env = probe_env(2);
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        wrapper
            .wrap_batched_observation(&env, &mut batch(2, vec![0.0, 4.0]))
            .expect("primary batch must normalize");
        let state_before = wrapper.state();
        wrapper.set_update_running_mean(false);

        let nan = f32::from_bits(0x7fc0_1234); // NaN with a payload, to prove bit preservation
        let mut finals = batch(2, vec![nan, 20.0]);
        wrapper
            .wrap_final_observations(&env, &mut finals, &[true, false])
            .expect("a NaN final observation must pass through the frozen transform");

        let frozen = flat(&finals);
        assert_eq!(
            frozen[0].to_bits(),
            nan.to_bits(),
            "NaN in a masked row must pass through bit-untouched"
        );
        assert_eq!(
            frozen[1].to_bits(),
            20.0_f32.to_bits(),
            "an unmasked row must be left exactly as the environment produced it"
        );
        assert_eq!(wrapper.state(), state_before);

        // A masked non-NaN row still gets the exact frozen transform.
        let mut finals = batch(2, vec![10.0, 20.0]);
        wrapper
            .wrap_final_observations(&env, &mut finals, &[true, false])
            .expect("frozen final batch must transform");
        assert_eq!(
            flat(&finals)[0].to_bits(),
            frozen_expected(10.0, &state_before, 0).to_bits()
        );
    }

    #[test]
    fn frozen_scalar_and_vector_transforms_agree_bit_for_bit() {
        use crate::wrappers::Wrapper;
        use crate::wrappers::normalize::NormalizeObservation;

        // Same snapshot into both wrappers; the snapshot formats are documented as
        // interchangeable.
        let snapshot = NormalizeObservationState {
            mean: vec![1.5],
            m2: vec![7.25],
            count: 5,
        };
        let scalar_probe = ProbeEnv::new(ProbeConfig).expect("probe env");
        let mut scalar = NormalizeObservation::<ProbeEnv>::new();
        scalar
            .set_state(snapshot.clone())
            .expect("scalar restore must succeed");
        scalar.set_update_running_mean(false);
        let env = probe_env(2);
        let mut vector = VectorNormalizeObservation::<ProbeVectorEnv>::new();
        vector
            .set_state(snapshot)
            .expect("vector restore must succeed");
        vector.set_update_running_mean(false);

        let inputs = [0.125_f32, -42.0];
        let mut scalar_outputs = Vec::new();
        for input in inputs {
            let mut observation =
                Obs::from_shape_vec(ndarray::IxDyn(&[1]), vec![input]).expect("valid tensor");
            Wrapper::wrap_observation(&mut scalar, &scalar_probe, &mut observation)
                .expect("scalar frozen transform must succeed");
            scalar_outputs.push(observation[0]);
        }
        let mut vector_batch = batch(2, inputs.to_vec());
        vector
            .wrap_batched_observation(&env, &mut vector_batch)
            .expect("vector frozen transform must succeed");

        let vector_outputs = flat(&vector_batch);
        for (scalar_output, vector_output) in scalar_outputs.iter().zip(vector_outputs.iter()) {
            assert_eq!(
                scalar_output.to_bits(),
                vector_output.to_bits(),
                "scalar and vector frozen transforms must agree bit for bit"
            );
        }
    }

    #[test]
    fn set_state_checked_refuses_a_wrong_width_on_a_fresh_wrapper() {
        // The previously-vacuous case: a FRESH wrapper has no established row dimensionality, so
        // plain `set_state` adopts any internally consistent width.
        let three_wide = NormalizeObservationState {
            mean: vec![0.5, 1.5, 2.5],
            m2: vec![0.1, 0.2, 0.3],
            count: 3,
        };
        let mut wrapper = VectorNormalizeObservation::<ProbeVectorEnv>::new();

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
        let mut fresh = VectorNormalizeObservation::<ProbeVectorEnv>::new();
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

    #[test]
    fn wrapped_vector_env_reports_the_unbounded_observation_space() {
        use crate::space::BoxBounds;
        use crate::wrappers::vector::WrappedVectorEnv;

        let wrapped = WrappedVectorEnv::new(
            probe_env(2),
            VectorNormalizeObservation::<ProbeVectorEnv>::new(),
        );

        assert_eq!(
            wrapped.observation_space().bounds(),
            &BoxBounds::Identical((f32::NEG_INFINITY, f32::INFINITY)),
            "the wrapper declares an unbounded per-worker observation space"
        );
        assert_eq!(
            wrapped.batched_observation_space().single_space().bounds(),
            &BoxBounds::Identical((f32::NEG_INFINITY, f32::INFINITY)),
            "the batched space is the unbounded single space re-batched"
        );
        assert_eq!(
            Space::<f32, Obs>::shape(wrapped.batched_observation_space()),
            &[2, 1],
            "the leading num_envs dimension is preserved"
        );
        assert_eq!(
            wrapped.env.observation_space().bounds(),
            &BoxBounds::Identical((-1_000.0, 1_000.0)),
            "the inner env's own space is untouched"
        );
    }

    #[test]
    fn a_non_overriding_wrapper_leaves_the_reported_space_unchanged() {
        use crate::space::BoxBounds;
        use crate::wrappers::vector::WrappedVectorEnv;

        /// A wrapper made entirely of default hooks.
        struct Passive;
        impl<V: VectorEnv> VectorWrapper<V> for Passive {}

        let wrapped = WrappedVectorEnv::new(probe_env(2), Passive);
        assert_eq!(
            wrapped.observation_space().bounds(),
            &BoxBounds::Identical((-1_000.0, 1_000.0)),
            "the default observation_space hook is the identity"
        );
        assert_eq!(
            wrapped.batched_observation_space().single_space().bounds(),
            &BoxBounds::Identical((-1_000.0, 1_000.0))
        );
    }

    /// End to end through `WrappedVectorEnv` + `SyncVectorEnv`: normalized observations that
    /// leave the inner env's tight bounds are accepted, because the post-wrap validation proves
    /// them against the wrapper-declared (unbounded) space. This is the exact failure mode that
    /// previously forced consumers to hoist observation normalization out of the wrapper stack.
    #[test]
    fn normalized_observations_may_leave_the_inner_envs_bounds() {
        use crate::env::VectorResetOptions;
        use crate::wrappers::vector::WrappedVectorEnv;

        #[derive(Clone, Copy)]
        struct DriftConfig;
        impl EnvConfig for DriftConfig {}

        /// Observations 0.0 (reset), then 8.0, 2.0, ... — all inside the env's `[0, 10]` bounds,
        /// but their normalized values are not.
        struct DriftEnv {
            action_space: DiscreteSpace,
            observation_space: BoxSpace<f32>,
            state: usize,
        }

        impl Env for DriftEnv {
            type DType = f32;
            type TensorLike = Obs;
            type ActionDType = usize;
            type ActionTensorLike = Act;
            type Config = DriftConfig;
            type ActionSpace = DiscreteSpace;
            type ObservationSpace = BoxSpace<f32>;
            type RewardType = f32;
            type InfoType = Info;

            fn action_space(&self) -> &Self::ActionSpace {
                &self.action_space
            }
            fn observation_space(&self) -> &Self::ObservationSpace {
                &self.observation_space
            }
            fn new(_cfg: Self::Config) -> Result<Self> {
                Ok(Self {
                    action_space: DiscreteSpace::new(2)?,
                    observation_space: BoxSpace::new_identical_bounds(vec![1], 0.0, 10.0)?,
                    state: 0,
                })
            }
            fn step(&mut self, _action: Self::ActionTensorLike) -> Result<StepReturn<Self>> {
                self.state += 1;
                let value = if self.state % 2 == 1 { 8.0 } else { 2.0 };
                Ok(StepReturn {
                    observation: Obs::from_shape_vec(ndarray::IxDyn(&[1]), vec![value])?,
                    reward: 0.0,
                    terminated: false,
                    truncated: false,
                    info: Info::new(),
                })
            }
            fn reset(&mut self) -> Result<ResetReturn<Self>> {
                self.state = 0;
                Ok(ResetReturn {
                    observation: Obs::from_shape_vec(ndarray::IxDyn(&[1]), vec![0.0])?,
                    info: Info::new(),
                })
            }
        }

        let env = SyncVectorEnv::from_envs(
            vec![
                DriftEnv::new(DriftConfig).expect("drift env"),
                DriftEnv::new(DriftConfig).expect("drift env"),
            ],
            VectorAutoResetMode::Disabled,
        )
        .expect("drift vector env");
        let mut wrapped = WrappedVectorEnv::new(
            env,
            VectorNormalizeObservation::<SyncVectorEnv<DriftEnv>>::new(),
        );

        wrapped
            .reset(VectorResetOptions::new())
            .expect("reset must pass the declared-space validation");
        let action =
            Act::from_shape_vec(ndarray::IxDyn(&[2, 1]), vec![0, 0]).expect("valid actions");
        wrapped
            .step(action.clone())
            .expect("a first step must pass the declared-space validation");
        let step = wrapped
            .step(action)
            .expect("normalized observations outside [0, 10] must be accepted");

        let observed = flat(&step.observations);
        assert!(
            observed.iter().any(|value| *value < 0.0),
            "the fixture must actually produce a normalized value below the inner lower bound, \
             got {observed:?}"
        );
    }
}
