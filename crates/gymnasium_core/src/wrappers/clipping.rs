//! Clips actions and observations to configured bounds.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt::Debug;

use num_traits::Float;
use rand::distr::uniform::SampleUniform;

use super::wrapper;
use crate::backend::{DType, TensorLike};
use crate::env::BatchSpace;
use crate::space::{BoxBounds, BoxSpace, Space};
use crate::{Env, GymnasiumError, Result, VectorEnv, VectorWrapper, Wrapper};

/// Clip scalar observations to an inclusive interval.
///
/// Infinite float bounds express one-sided clipping. The published space is the image of the
/// inner box under the clip: each inner bound is clamped into `[min, max]` element by element,
/// which equals the intersection of the two ranges whenever they overlap. When an inner range
/// lies entirely outside the clip range, every clipped value collapses onto the nearer clip bound,
/// so that coordinate publishes the singleton `[bound, bound]` rather than an empty (invalid)
/// intersection or a range wider than what the wrapper can emit.
#[derive(Debug)]
pub struct ClipObservation<T: PartialOrd + Copy> {
    min: T,
    max: T,
}

impl<T: PartialOrd + Copy> ClipObservation<T> {
    /// Create an observation clipper with ordered bounds.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `min > max` or the bounds are
    /// unordered (a NaN float bound).
    pub fn try_new(min: T, max: T) -> Result<Self> {
        Self::ordered("ClipObservation", min, max)
    }

    /// Accept `[min, max]` only when the bounds are ordered, naming `wrapper` in the refusal.
    fn ordered(wrapper: &str, min: T, max: T) -> Result<Self> {
        match min.partial_cmp(&max) {
            Some(Ordering::Less | Ordering::Equal) => Ok(Self { min, max }),
            _ => Err(GymnasiumError::ValueError(format!(
                "{wrapper} requires ordered bounds"
            ))),
        }
    }

    fn apply(&self, values: &mut [T]) {
        for value in values.iter_mut() {
            *value = clamp_partial(*value, self.min, self.max);
        }
    }
}

/// Clamp `value` into `[min, max]`; an unordered value (NaN) compares false and is kept.
#[must_use]
pub(super) fn clamp_partial<T: PartialOrd + Copy>(value: T, min: T, max: T) -> T {
    if value < min {
        min
    } else if value > max {
        max
    } else {
        value
    }
}

impl<E, T> Wrapper<E> for ClipObservation<T>
where
    E: Env<DType = T, ObservationSpace = BoxSpace<T>>,
    T: PartialOrd + Copy + DType + Debug + SampleUniform,
    <T as SampleUniform>::Sampler: Clone,
{
    fn wrap_observation(&mut self, _env: &E, observation: &mut E::TensorLike) -> Result<()> {
        wrapper::update_host(observation, |values| self.apply(values))
    }

    fn observation_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, BoxSpace<T>>,
    ) -> Cow<'env, BoxSpace<T>> {
        clipped_box_space(space, self.min, self.max)
    }
}

/// Clip scalar rewards to an inclusive interval.
#[derive(Debug)]
pub struct ClipReward<T: Float> {
    min: Option<T>,
    max: Option<T>,
}

impl<T: Float> ClipReward<T> {
    /// Create a reward clipper with at least one inclusive bound.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if both bounds are `None`, either
    /// bound is NaN, or `min > max`.
    pub fn try_new(min: Option<T>, max: Option<T>) -> Result<Self> {
        validate_reward_bounds("ClipReward", min, max)?;
        Ok(Self { min, max })
    }
}

/// Require at least one non-NaN reward bound and `min <= max`, naming `wrapper` in the refusal.
fn validate_reward_bounds<T: Float>(wrapper: &str, min: Option<T>, max: Option<T>) -> Result<()> {
    if min.is_none() && max.is_none()
        || min.is_some_and(Float::is_nan)
        || max.is_some_and(Float::is_nan)
        || min.zip(max).is_some_and(|(min, max)| min > max)
    {
        return Err(GymnasiumError::ValueError(format!(
            "{wrapper} requires at least one non-NaN bound and min <= max"
        )));
    }
    Ok(())
}

impl<E: Env<RewardType = T>, T: Float> Wrapper<E> for ClipReward<T> {
    fn wrap_reward(&mut self, _env: &E, reward: &mut T) -> Result<()> {
        *reward = clip_value(*reward, self.min, self.max);
        Ok(())
    }
}

/// Clip every element of scalar observations with a shared inclusive interval.
///
/// Publishes the same per-element clipped space as [`ClipObservation`]. Final observations are
/// clipped in every row, not only the masked ones: the autoreset layer fills rows without a final
/// observation with that worker's raw primary observation, and the whole final batch is validated
/// against the clipped batched space. Clipping is stateless and idempotent, so such a row equals
/// the worker's already-clipped primary observation.
#[derive(Debug)]
pub struct VectorClipObservation<T: PartialOrd + Copy> {
    clip: ClipObservation<T>,
}

impl<T: PartialOrd + Copy> VectorClipObservation<T> {
    /// Create a vector observation clipper with ordered bounds.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `min > max` or the bounds are
    /// unordered (a NaN float bound).
    pub fn try_new(min: T, max: T) -> Result<Self> {
        Ok(Self {
            clip: ClipObservation::ordered("VectorClipObservation", min, max)?,
        })
    }
}

impl<V, T> VectorWrapper<V> for VectorClipObservation<T>
where
    V: VectorEnv<
            DType = T,
            ObservationSpace = BoxSpace<T>,
            BatchedObservationSpace = BatchSpace<BoxSpace<T>>,
        >,
    T: PartialOrd + Copy + DType + Debug + SampleUniform,
    <T as SampleUniform>::Sampler: Clone,
{
    fn wrap_batched_observation(
        &mut self,
        _env: &V,
        observations: &mut V::BatchedTensorLike,
    ) -> Result<()> {
        wrapper::update_host(observations, |values| self.clip.apply(values))
    }
    fn wrap_final_observations(
        &mut self,
        env: &V,
        observations: &mut V::BatchedTensorLike,
        mask: &[bool],
    ) -> Result<()> {
        let clip = &self.clip;
        let num_envs = env.num_envs();
        if let Some(result) =
            observations.with_host_write(|values| clip_final_rows(values, num_envs, mask, clip))?
        {
            return result;
        }
        let mut values = observations.to_vec()?;
        clip_final_rows(&mut values, num_envs, mask, clip)?;
        observations.replace_from_vec(values)
    }

    fn observation_space<'env>(
        &self,
        _env: &'env V,
        space: Cow<'env, BoxSpace<T>>,
    ) -> Cow<'env, BoxSpace<T>> {
        clipped_box_space(space, self.clip.min, self.clip.max)
    }

    fn batched_observation_space<'env>(
        &self,
        env: &'env V,
        space: Cow<'env, BatchSpace<BoxSpace<T>>>,
    ) -> Cow<'env, BatchSpace<BoxSpace<T>>> {
        let single = clipped_box_space(
            Cow::Borrowed(space.single_space()),
            self.clip.min,
            self.clip.max,
        );
        match BatchSpace::new::<T, V::BatchedTensorLike>(single.into_owned(), env.num_envs()) {
            Ok(batched) => Cow::Owned(batched),
            Err(_) => space,
        }
    }
}

/// Clip a whole final batch after checking it against the mask and worker count. Every row is
/// clipped, including unmasked rows that carry the worker's primary observation (see
/// [`VectorClipObservation`]).
fn clip_final_rows<T: PartialOrd + Copy>(
    values: &mut [T],
    num_envs: usize,
    mask: &[bool],
    clip: &ClipObservation<T>,
) -> Result<()> {
    if mask.len() != num_envs || num_envs == 0 || !values.len().is_multiple_of(num_envs) {
        return Err(GymnasiumError::ValueError(
            "VectorClipObservation final batch shape does not match its mask and worker count"
                .to_string(),
        ));
    }
    clip.apply(values);
    Ok(())
}

/// The image of `space` under clipping to `[min, max]`: each inner bound is clamped into the clip
/// range per element. Clamping is monotone and `min <= max`, so every clamped pair stays ordered
/// and the result is never empty; see [`ClipObservation`] for the disjoint-range case.
#[must_use]
fn clipped_box_space<T>(space: Cow<'_, BoxSpace<T>>, min: T, max: T) -> Cow<'_, BoxSpace<T>>
where
    T: DType + PartialOrd + Debug + Copy + SampleUniform,
    <T as SampleUniform>::Sampler: Clone,
{
    let clamp = |value: T| clamp_partial(value, min, max);
    let bounds = match space.bounds() {
        BoxBounds::Identical((low, high)) => BoxBounds::Identical((clamp(*low), clamp(*high))),
        BoxBounds::Independent(bounds) => BoxBounds::Independent(
            bounds
                .iter()
                .map(|(low, high)| (clamp(*low), clamp(*high)))
                .collect(),
        ),
    };
    // The metadata hook is infallible. Valid inner bounds always clamp to valid bounds, so a
    // rejection can only stem from metadata the inner space already holds; keep it unchanged.
    BoxSpace::new(space.shape().to_vec(), bounds).map_or(space, Cow::Owned)
}

/// Clip each reward in a vector step to an inclusive interval.
#[derive(Debug)]
pub struct VectorClipReward<T: Float> {
    min: Option<T>,
    max: Option<T>,
}

impl<T: Float> VectorClipReward<T> {
    /// Create a vector reward clipper with at least one inclusive bound.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if both bounds are `None`, either
    /// bound is NaN, or `min > max`.
    pub fn try_new(min: Option<T>, max: Option<T>) -> Result<Self> {
        validate_reward_bounds("VectorClipReward", min, max)?;
        Ok(Self { min, max })
    }
}

impl<V: VectorEnv<RewardType = T>, T: Float> VectorWrapper<V> for VectorClipReward<T> {
    fn wrap_rewards(&mut self, _env: &V, rewards: &mut Vec<T>) -> Result<()> {
        for reward in rewards {
            *reward = clip_value(*reward, self.min, self.max);
        }
        Ok(())
    }
}

#[must_use]
fn clip_value<T: PartialOrd + Copy>(value: T, min: Option<T>, max: Option<T>) -> T {
    let value = match min {
        Some(min) if value < min => min,
        _ => value,
    };
    match max {
        Some(max) if value > max => max,
        _ => value,
    }
}

/// Wrapper that clips actions to a fixed range.
///
/// The wrapper accepts the full input domain of the inner action space and clamps each value
/// before stepping. When that space provides [`Space::unbounded_like`], the wrapper publishes its
/// unbounded counterpart so accepted out-of-bounds inputs are represented accurately; spaces
/// without such a counterpart remain unchanged. An unbounded box checks membership but cannot be
/// sampled, unlike Gymnasium's, which samples a normal distribution: a random policy samples
/// the inner environment's action space instead.
#[derive(Debug)]
pub struct ActionClipping<T: PartialOrd + Copy> {
    /// Minimum value for each action.
    min: T,
    /// Maximum value for each action.
    max: T,
}

impl<T: PartialOrd + Copy> ActionClipping<T> {
    /// Creates a new [`ActionClipping`] instance.
    ///
    /// This legacy constructor retains source compatibility and does not
    /// validate the bounds. Use [`ActionClipping::try_new`] when an invalid
    /// range should be rejected at construction time; an invalid range supplied
    /// here is rejected by [`Wrapper::wrap_action`] before the action is
    /// touched.
    ///
    /// # Arguments
    ///
    /// * `min` - The minimum value for each action.
    /// * `max` - The maximum value for each action.
    ///
    /// # Returns
    ///
    /// * The newly created [`ActionClipping`] instance.
    #[must_use]
    pub fn new(min: T, max: T) -> Self {
        Self { min, max }
    }

    /// Creates a new [`ActionClipping`] instance, rejecting an invalid range
    /// immediately.
    ///
    /// The bounds must form an ordered range: `min <= max` and both comparable
    /// (a NaN float bound compares as unordered and is rejected). Infinite
    /// float bounds remain valid so one-sided clipping (e.g. `[0, +inf)`) stays
    /// expressible.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `min > max` or the bounds are
    /// unordered (a NaN float bound).
    pub fn try_new(min: T, max: T) -> Result<Self> {
        let clipping = Self { min, max };
        clipping.validate_bounds()?;
        Ok(clipping)
    }

    /// Validate the configured range without touching any action. The
    /// [`Wrapper::wrap_action`] implementation calls this before mutating, so a
    /// misconfigured wrapper fails instead of silently mis-clipping.
    fn validate_bounds(&self) -> Result<()> {
        match self.min.partial_cmp(&self.max) {
            Some(Ordering::Less | Ordering::Equal) => Ok(()),
            Some(Ordering::Greater) => Err(GymnasiumError::ValueError(
                "ActionClipping bounds are inverted (min > max); the action was not modified"
                    .to_string(),
            )),
            None => Err(GymnasiumError::ValueError(
                "ActionClipping bounds are unordered (NaN); the action was not modified"
                    .to_string(),
            )),
        }
    }
}

impl<T: PartialOrd + Copy> ActionClipping<T> {
    /// Clamps every element of `values` into `[min, max]`.
    fn clamp_slice(&self, values: &mut [T]) {
        for a in values.iter_mut() {
            *a = clamp_partial(*a, self.min, self.max);
        }
    }
}

impl<E: Env<ActionDType = T>, T: PartialOrd + Copy + DType> Wrapper<E> for ActionClipping<T> {
    /// Clipping accepts values outside a bounded inner space, so publish an unbounded counterpart
    /// when the inner space can provide one and otherwise preserve the existing metadata.
    fn action_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ActionSpace>,
    ) -> Cow<'env, E::ActionSpace>
    where
        E::ActionSpace: Clone,
    {
        match space.unbounded_like() {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }

    fn wrap_action(&self, _env: &E, action: &mut <E as Env>::ActionTensorLike) -> Result<()> {
        // An invalid range (inverted or NaN) is rejected before the action is
        // read or written, so the caller's action tensor is untouched on error.
        self.validate_bounds()?;

        // Borrowed-host fast path: clamp in place without an owned round-trip.
        // `Ok(None)` means the backend has no sound borrowed path, so fall back
        // to the owned export/import; an `Err` is a detected aliasing conflict
        // and must propagate rather than degrade into a silent copy.
        //
        // Zero-length caveat (documented in `with_host_write`): providers may
        // hand out an empty view without probing writeability, so an empty
        // read-only tensor returns here instead of rebinding through
        // `replace_from_vec`. Clamping no elements is a no-op either way.
        wrapper::update_host(action, |values| self.clamp_slice(values))
    }
}

#[cfg(test)]
mod transform_tests {
    use super::*;

    #[test]
    fn observation_clip_is_inclusive_and_preserves_unordered_values() {
        let clip = ClipObservation::try_new(-1.0_f32, 2.0).unwrap();
        let nan = f32::from_bits(0x7fc0_1234);
        let mut values = vec![-4.0, -1.0, 0.5, 2.0, 9.0, nan];
        clip.apply(&mut values);
        assert_eq!(&values[..5], &[-1.0, -1.0, 0.5, 2.0, 2.0]);
        assert_eq!(values[5].to_bits(), nan.to_bits());
    }

    #[test]
    fn observation_clip_publishes_the_clipped_box_domain() {
        let inner = BoxSpace::new_identical_bounds(vec![2], -10.0_f32, 10.0).unwrap();
        let published = clipped_box_space(Cow::Borrowed(&inner), -1.0, 1.0);
        assert_eq!(published.shape(), &[2]);
        assert_eq!(published.bounds(), &BoxBounds::Identical((-1.0, 1.0)));
    }

    #[test]
    fn observation_clip_space_narrower_inner_box_keeps_inner_bounds() {
        let inner = BoxSpace::new_identical_bounds(vec![3], -0.5_f32, 0.25).unwrap();
        let published = clipped_box_space(Cow::Borrowed(&inner), -1.0, 1.0);
        assert_eq!(published.bounds(), &BoxBounds::Identical((-0.5, 0.25)));
    }

    #[test]
    fn observation_clip_space_intersects_each_independent_bound() {
        let inner = BoxSpace::new_independent_bounds(
            vec![2, 2],
            vec![(-5.0_f32, 0.5), (0.0, 3.0), (-0.5, 0.5), (2.0, 7.0)],
        )
        .unwrap();
        let published = clipped_box_space(Cow::Borrowed(&inner), -1.0, 1.0);
        assert_eq!(published.shape(), &[2, 2]);
        // The last coordinate lies entirely above the clip range, so every clipped value is 1.0.
        assert_eq!(
            published.bounds(),
            &BoxBounds::Independent(vec![(-1.0, 0.5), (0.0, 1.0), (-0.5, 0.5), (1.0, 1.0)])
        );
    }

    #[test]
    fn observation_clip_space_supports_one_sided_clips() {
        let inner = BoxSpace::new_independent_bounds(
            vec![2],
            vec![(f32::NEG_INFINITY, 4.0), (-3.0, f32::INFINITY)],
        )
        .unwrap();
        let lower_only = clipped_box_space(Cow::Borrowed(&inner), 0.0, f32::INFINITY);
        assert_eq!(
            lower_only.bounds(),
            &BoxBounds::Independent(vec![(0.0, 4.0), (0.0, f32::INFINITY)])
        );
        let upper_only = clipped_box_space(Cow::Borrowed(&inner), f32::NEG_INFINITY, 1.0);
        assert_eq!(
            upper_only.bounds(),
            &BoxBounds::Independent(vec![(f32::NEG_INFINITY, 1.0), (-3.0, 1.0)])
        );
    }

    #[test]
    fn vector_final_clip_clips_every_row_after_checking_the_mask() {
        let clip = ClipObservation::try_new(-1.0_f32, 1.0).unwrap();
        let mut values = vec![9.0, -9.0, 99.0, -99.0];
        clip_final_rows(&mut values, 2, &[true, false], &clip).unwrap();
        assert_eq!(values, vec![1.0, -1.0, 1.0, -1.0]);
        assert!(clip_final_rows(&mut values, 2, &[true], &clip).is_err());
        assert!(clip_final_rows(&mut [1.0, 2.0, 3.0], 2, &[true, false], &clip).is_err());
    }

    #[test]
    fn clip_configurations_reject_inverted_and_nan_bounds() {
        assert!(ClipObservation::try_new(2.0_f32, 1.0).is_err());
        assert!(ClipObservation::try_new(f32::NAN, 1.0).is_err());
        assert!(ClipReward::try_new(Some(2.0_f32), Some(1.0)).is_err());
        assert!(VectorClipReward::try_new(Some(f64::NAN), None).is_err());
        assert!(ClipReward::<f32>::try_new(None, None).is_err());
    }

    #[test]
    fn reward_clip_is_inclusive_and_leaves_nan_unchanged() {
        assert_eq!(clip_value(-3.0_f64, Some(-1.0), Some(1.0)), -1.0);
        assert_eq!(clip_value(0.25_f64, Some(-1.0), Some(1.0)), 0.25);
        assert_eq!(clip_value(3.0_f64, Some(-1.0), Some(1.0)), 1.0);
        assert_eq!(clip_value(-3.0_f64, None, Some(1.0)), -3.0);
        assert_eq!(clip_value(3.0_f64, Some(-1.0), None), 3.0);
        assert!(clip_value(f64::NAN, Some(-1.0), Some(1.0)).is_nan());
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod vector_integration_tests {
    use super::*;
    use crate::env::{ResetReturn, StepReturn, SyncVectorEnv};
    use crate::space::DiscreteSpace;
    use crate::wrappers::vector::WrappedVectorEnv;
    use crate::{EnvConfig, Info, VectorAutoResetMode, VectorResetOptions};
    use ndarray::{Array, IxDyn};

    type Tensor<T> = Array<T, IxDyn>;

    #[derive(Clone, Copy)]
    struct Config;
    impl EnvConfig for Config {}

    struct TerminalEnv {
        action_space: DiscreteSpace,
        observation_space: BoxSpace<f32>,
        state: bool,
        terminates: bool,
        step_value: f32,
    }

    impl TerminalEnv {
        fn make() -> Self {
            Self::stepping(true, 9.0)
        }

        fn stepping(terminates: bool, step_value: f32) -> Self {
            Self {
                action_space: DiscreteSpace::new(1).expect("positive discrete action count"),
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)
                    .expect("valid observation bounds fixture"),
                state: false,
                terminates,
                step_value,
            }
        }
    }

    impl Env for TerminalEnv {
        type DType = f32;
        type TensorLike = Tensor<f32>;
        type ActionDType = usize;
        type ActionTensorLike = Tensor<usize>;
        type Config = Config;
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
        fn new(_: Config) -> Result<Self> {
            Ok(Self::make())
        }
        fn step(&mut self, _: Self::ActionTensorLike) -> Result<StepReturn<Self>> {
            self.state = true;
            Ok(StepReturn {
                observation: Array::from_elem(IxDyn(&[1]), self.step_value),
                reward: 5.0,
                terminated: self.terminates,
                truncated: false,
                info: Info::new(),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.state = false;
            Ok(ResetReturn {
                observation: Array::from_elem(IxDyn(&[1]), -9.0),
                info: Info::new(),
            })
        }
    }

    fn vector(
        mode: VectorAutoResetMode,
    ) -> WrappedVectorEnv<
        WrappedVectorEnv<SyncVectorEnv<TerminalEnv>, VectorClipObservation<f32>>,
        VectorClipReward<f32>,
    > {
        let base = SyncVectorEnv::from_envs(vec![TerminalEnv::make()], mode)
            .expect("valid terminal environment fixture");
        WrappedVectorEnv::new(
            base,
            VectorClipObservation::try_new(-1.0, 1.0).expect("ordered observation clip bounds"),
        )
        .wrap(VectorClipReward::try_new(Some(-1.0), Some(1.0)).expect("ordered reward clip bounds"))
    }

    fn action() -> Tensor<usize> {
        Array::from_elem(IxDyn(&[1, 1]), 0)
    }

    #[test]
    fn same_step_terminal_final_observation_is_clipped_and_masked() {
        let mut env = vector(VectorAutoResetMode::SameStep);
        env.reset(VectorResetOptions::new()).unwrap();
        let step = env.step(action()).unwrap();
        assert_eq!(step.rewards, vec![1.0]);
        assert_eq!(
            step.observations.iter().copied().collect::<Vec<_>>(),
            vec![-1.0]
        );
        assert_eq!(step.final_observation_mask, vec![true]);
        assert_eq!(
            step.final_observations
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![1.0]
        );
    }

    #[test]
    fn next_step_terminal_observation_and_synthetic_reset_are_clipped() {
        let mut env = vector(VectorAutoResetMode::NextStep);
        env.reset(VectorResetOptions::new()).unwrap();
        let terminal = env.step(action()).unwrap();
        assert_eq!(terminal.rewards, vec![1.0]);
        assert_eq!(
            terminal.observations.iter().copied().collect::<Vec<_>>(),
            vec![1.0]
        );
        assert_eq!(terminal.final_observation_mask, vec![true]);
        assert_eq!(
            terminal
                .final_observations
                .unwrap()
                .iter()
                .copied()
                .collect::<Vec<_>>(),
            vec![1.0]
        );

        let reset = env.step(action()).unwrap();
        assert_eq!(reset.rewards, vec![0.0]);
        assert_eq!(
            reset.observations.iter().copied().collect::<Vec<_>>(),
            vec![-1.0]
        );
        assert!(reset.final_observations.is_none());
    }

    fn values(tensor: &Tensor<f32>) -> Vec<f32> {
        tensor.iter().copied().collect()
    }

    /// Two workers where only worker 0 ends its episode, so the autoreset layer fills worker 1's
    /// final row with its raw primary observation. The wrapped stack validates every final row
    /// against the clipped batched space, so the unmasked row must be clipped too.
    fn mixed_vector(
        mode: VectorAutoResetMode,
    ) -> WrappedVectorEnv<SyncVectorEnv<TerminalEnv>, VectorClipObservation<f32>> {
        let base = SyncVectorEnv::from_envs(
            vec![
                TerminalEnv::stepping(true, 9.0),
                TerminalEnv::stepping(false, 5.0),
            ],
            mode,
        )
        .expect("valid mixed terminal environment fixtures");
        WrappedVectorEnv::new(
            base,
            VectorClipObservation::try_new(-1.0, 1.0).expect("ordered observation clip bounds"),
        )
    }

    fn two_worker_action() -> Tensor<usize> {
        Array::from_elem(IxDyn(&[2, 1]), 0)
    }

    #[test]
    fn same_step_final_batch_clips_unmasked_rows_with_two_workers() {
        let mut env = mixed_vector(VectorAutoResetMode::SameStep);
        env.reset(VectorResetOptions::new()).unwrap();
        let step = env.step(two_worker_action()).unwrap();
        assert_eq!(values(&step.observations), vec![-1.0, 1.0]);
        assert_eq!(step.final_observation_mask, vec![true, false]);
        assert_eq!(
            values(step.final_observations.as_ref().unwrap()),
            vec![1.0, 1.0]
        );
    }

    #[test]
    fn next_step_final_batch_clips_unmasked_rows_with_two_workers() {
        let mut env = mixed_vector(VectorAutoResetMode::NextStep);
        env.reset(VectorResetOptions::new()).unwrap();
        let terminal = env.step(two_worker_action()).unwrap();
        assert_eq!(values(&terminal.observations), vec![1.0, 1.0]);
        assert_eq!(terminal.final_observation_mask, vec![true, false]);
        assert_eq!(
            values(terminal.final_observations.as_ref().unwrap()),
            vec![1.0, 1.0]
        );

        let reset = env.step(two_worker_action()).unwrap();
        assert_eq!(values(&reset.observations), vec![-1.0, 1.0]);
        assert!(reset.final_observations.is_none());
    }

    #[test]
    fn vector_reward_clip_accepts_one_sided_bounds() {
        let mut clip = VectorClipReward::try_new(Some(-1.0_f32), None).unwrap();
        let env =
            SyncVectorEnv::from_envs(vec![TerminalEnv::make()], VectorAutoResetMode::Disabled)
                .unwrap();
        let mut rewards = vec![-5.0, 0.5];
        clip.wrap_rewards(&env, &mut rewards).unwrap();
        assert_eq!(rewards, vec![-1.0, 0.5]);
    }
}
