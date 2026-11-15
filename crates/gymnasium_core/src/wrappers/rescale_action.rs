//! Affine action rescaling for bounded `f32` box spaces.

use std::borrow::Cow;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::result;

use crate::backend::TensorLike;
use crate::space::{BoxBounds, BoxSpace, checked_element_count};
use crate::utils::error::environment_operation_error;
use crate::{Env, EnvironmentOperation, GymnasiumError, MutationDisposition, Result, Wrapper};

/// A scalar or per-coordinate endpoint for [`RescaleAction`].
#[derive(Clone, Debug, PartialEq)]
pub enum RescaleActionBound {
    /// Broadcast one value to every action coordinate.
    Scalar(f32),
    /// Supply one value for every coordinate of a rank-one action tensor.
    PerElement(Vec<f32>),
    /// Supply one value per coordinate with the exact action tensor shape.
    Shaped {
        /// Tensor shape associated with `values`.
        shape: Vec<usize>,
        /// Flattened values in tensor order.
        values: Vec<f32>,
    },
}

impl From<f32> for RescaleActionBound {
    fn from(value: f32) -> Self {
        Self::Scalar(value)
    }
}

impl RescaleActionBound {
    /// Build a shaped bound vector; `RescaleAction::try_new` verifies shape and width.
    #[must_use]
    pub fn shaped(shape: Vec<usize>, values: Vec<f32>) -> Self {
        Self::Shaped { shape, values }
    }
}

impl From<Vec<f32>> for RescaleActionBound {
    fn from(values: Vec<f32>) -> Self {
        Self::PerElement(values)
    }
}

impl<const N: usize> From<[f32; N]> for RescaleActionBound {
    fn from(values: [f32; N]) -> Self {
        Self::PerElement(values.into())
    }
}

/// Maps actions in a configured policy box to the wrapped `f32` box.
///
/// Construction takes the inner environment only for its action shape, against which it validates
/// the policy bounds and rejects non-finite or unordered ones before this wrapper can publish its
/// policy space. Values outside the policy box extrapolate affinely; they are not clipped.
///
/// The target box is the action space this wrapper actually wraps. In a
/// [`WrappedEnv`](crate::WrappedEnv) stack that is the space published by the wrappers added
/// before it, which [`Wrapper::action_space`] hands over when the wrapper is added, so an inner
/// environment with unbounded actions can be rescaled once an earlier wrapper publishes a finite
/// box. The inner environment's own space is only the default for a wrapper driven outside a
/// stack. Because neither construction nor that hook rejects a target, a space this wrapper cannot
/// rescale into (a different shape, or a non-finite bound such as the raw inner box or the
/// unbounded box published by an earlier [`ActionClipping`](crate::ActionClipping)) is recorded
/// and reported as a [`GymnasiumError::SpaceError`]: by reset before the inner environment runs,
/// with the provider reported unchanged, and by every action.
#[derive(Debug)]
pub struct RescaleAction<E: Env<ActionDType = f32>> {
    shape: Vec<usize>,
    min_action: Vec<f32>,
    max_action: Vec<f32>,
    action_space: BoxSpace<f32>,
    /// Per-coordinate bounds of the wrapped box, re-derived from the incoming space by
    /// [`Wrapper::action_space`], or the reason that space cannot be a rescaling target.
    target_bounds: RefCell<result::Result<Vec<(f32, f32)>, String>>,
    marker: PhantomData<fn() -> E>,
}

impl<E> RescaleAction<E>
where
    E: Env<ActionDType = f32, ActionSpace = BoxSpace<f32>>,
    E::ActionTensorLike: TensorLike<f32>,
{
    /// Create a rescaler after validating its bounds against the inner Box shape.
    ///
    /// Each endpoint may be one scalar broadcast to all coordinates or a vector whose length
    /// exactly matches the flattened action shape. The inner Box bounds are only the initial
    /// rescaling target; one that cannot be a target is deferred rather than refused (see
    /// [`RescaleAction`]).
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the inner action shape has zero
    /// elements or its element count overflows `usize`; if a bound does not match
    /// the action shape (a [`RescaleActionBound::PerElement`] bound is accepted
    /// only for a one-dimensional shape of the same length, and a
    /// [`RescaleActionBound::Shaped`] bound needs the exact shape and width); or if
    /// any coordinate has a non-finite bound or `min_action >= max_action`.
    /// Propagates errors from [`BoxSpace::new`] when building the published policy
    /// space.
    pub fn try_new(
        env: &E,
        min_action: impl Into<RescaleActionBound>,
        max_action: impl Into<RescaleActionBound>,
    ) -> Result<Self> {
        let space = env.action_space();
        let shape = space.shape().to_vec();
        let width = checked_element_count(&shape).ok_or_else(|| {
            GymnasiumError::ValueError("RescaleAction action shape overflows usize".to_string())
        })?;
        if width == 0 {
            return Err(GymnasiumError::ValueError(
                "RescaleAction requires at least one action coordinate".to_string(),
            ));
        }
        // Only the default target: a stack replaces it with the incoming space.
        let inner_bounds = target_bounds(space, width);
        let min_action = expand_policy_bound(min_action.into(), &shape, width, "min_action")?;
        let max_action = expand_policy_bound(max_action.into(), &shape, width, "max_action")?;
        for (index, (&min, &max)) in min_action.iter().zip(&max_action).enumerate() {
            if !min.is_finite() || !max.is_finite() || min >= max {
                return Err(GymnasiumError::ValueError(format!(
                    "RescaleAction requires finite min_action < max_action at coordinate {index}"
                )));
            }
        }
        let policy_bounds = if min_action.iter().all(|&min| min == min_action[0])
            && max_action.iter().all(|&max| max == max_action[0])
        {
            BoxBounds::Identical((min_action[0], max_action[0]))
        } else {
            BoxBounds::Independent(
                min_action
                    .iter()
                    .copied()
                    .zip(max_action.iter().copied())
                    .collect(),
            )
        };
        let action_space = BoxSpace::new(shape.clone(), policy_bounds)?;
        Ok(Self {
            shape,
            min_action,
            max_action,
            action_space,
            target_bounds: RefCell::new(inner_bounds),
            marker: PhantomData,
        })
    }

    /// Coordinate-wise lower bounds of the policy action box.
    #[must_use]
    pub fn min_action(&self) -> &[f32] {
        &self.min_action
    }

    /// Coordinate-wise upper bounds of the policy action box.
    #[must_use]
    pub fn max_action(&self) -> &[f32] {
        &self.max_action
    }
}

fn expand_policy_bound(
    bound: RescaleActionBound,
    expected_shape: &[usize],
    width: usize,
    name: &str,
) -> Result<Vec<f32>> {
    match bound {
        RescaleActionBound::Scalar(value) => Ok(vec![value; width]),
        RescaleActionBound::PerElement(values)
            if expected_shape == [values.len()] && values.len() == width =>
        {
            Ok(values)
        }
        RescaleActionBound::PerElement(values) => Err(GymnasiumError::ValueError(format!(
            "RescaleAction {name} has {} coordinates, expected {width}",
            values.len()
        ))),
        RescaleActionBound::Shaped { shape, values }
            if shape == expected_shape && values.len() == width =>
        {
            Ok(values)
        }
        RescaleActionBound::Shaped { shape, values } => Err(GymnasiumError::ValueError(format!(
            "RescaleAction {name} shape/width mismatch: got {shape:?} with {} coordinates, expected {expected_shape:?} with {width}",
            values.len()
        ))),
    }
}

/// Per-coordinate bounds of a rescaling target, which must be finite and ordered so the affine
/// map stays finite, or the reason `space` cannot be a target.
fn target_bounds(space: &BoxSpace<f32>, width: usize) -> result::Result<Vec<(f32, f32)>, String> {
    let bounds = match space.bounds() {
        BoxBounds::Identical(pair) => vec![*pair; width],
        BoxBounds::Independent(bounds) if bounds.len() == width => bounds.clone(),
        BoxBounds::Independent(bounds) => {
            return Err(format!(
                "RescaleAction inner Box has {} bound pairs, expected {width}",
                bounds.len()
            ));
        }
    };
    for (index, (low, high)) in bounds.iter().enumerate() {
        if !low.is_finite() || !high.is_finite() || low > high {
            return Err(format!(
                "RescaleAction requires finite ordered inner bounds at coordinate {index}"
            ));
        }
    }
    Ok(bounds)
}

impl<E> Wrapper<E> for RescaleAction<E>
where
    E: Env<ActionDType = f32, ActionSpace = BoxSpace<f32>>,
    E::ActionTensorLike: TensorLike<f32>,
{
    /// Adopts the incoming space as the rescaling target (see [`RescaleAction`]) and publishes
    /// the configured policy box.
    fn action_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, BoxSpace<f32>>,
    ) -> Cow<'env, BoxSpace<f32>> {
        let target = if space.shape() == self.shape.as_slice() {
            target_bounds(&space, self.min_action.len())
        } else {
            Err(format!(
                "RescaleAction was configured for action shape {:?} but wraps an action space of shape {:?}",
                self.shape,
                space.shape()
            ))
        };
        *self.target_bounds.borrow_mut() = target;
        Cow::Owned(self.action_space.clone())
    }

    /// Refuses a reset before the inner environment runs when the wrapped space cannot be a
    /// rescaling target; nothing has changed, so the provider is reported unchanged.
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        match &*self.target_bounds.borrow() {
            Ok(_) => Ok(()),
            Err(message) => Err(environment_operation_error(
                EnvironmentOperation::Reset,
                MutationDisposition::Unchanged,
                GymnasiumError::SpaceError(message.clone()),
            )),
        }
    }

    fn wrap_action(&self, _env: &E, action: &mut E::ActionTensorLike) -> Result<()> {
        let target_bounds = self.target_bounds.borrow();
        let target_bounds = target_bounds
            .as_ref()
            .map_err(|message| GymnasiumError::SpaceError(message.clone()))?;
        if action.shape().as_ref() != self.shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "RescaleAction action shape mismatch: expected {:?}, got {:?}",
                self.shape,
                action.shape()
            )));
        }
        let mut values = action.to_vec()?;
        if values.len() != target_bounds.len() {
            return Err(GymnasiumError::ValueError(format!(
                "RescaleAction action has {} values, expected {}",
                values.len(),
                target_bounds.len()
            )));
        }
        for (((value, policy_min), policy_max), (env_min, env_max)) in values
            .iter_mut()
            .zip(self.min_action.iter().copied())
            .zip(self.max_action.iter().copied())
            .zip(target_bounds.iter().copied())
        {
            *value = map_value(*value, policy_min, policy_max, env_min, env_max)?;
        }
        action.replace_from_vec(values)
    }
}

fn map_value(
    value: f32,
    policy_min: f32,
    policy_max: f32,
    env_min: f32,
    env_max: f32,
) -> Result<f32> {
    if !value.is_finite() {
        return Err(GymnasiumError::ValueError(
            "RescaleAction refuses non-finite action values".to_string(),
        ));
    }
    let unit = (f64::from(value) - f64::from(policy_min))
        / (f64::from(policy_max) - f64::from(policy_min));
    let mapped = (f64::from(env_min) + unit * (f64::from(env_max) - f64::from(env_min))) as f32;
    if !mapped.is_finite() {
        return Err(GymnasiumError::ValueError(
            "RescaleAction produced a non-finite action".to_string(),
        ));
    }
    Ok(mapped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rescale_maps_each_coordinate_and_extrapolates_without_clipping() {
        assert_eq!(map_value(-1.0, -1.0, 1.0, -2.0, 4.0).unwrap(), -2.0);
        assert_eq!(map_value(1.0, -1.0, 1.0, -2.0, 4.0).unwrap(), 4.0);
        assert_eq!(map_value(2.0, -1.0, 1.0, -2.0, 4.0).unwrap(), 7.0);
        assert_eq!(map_value(0.0, -2.0, 2.0, 1.0, 5.0).unwrap(), 3.0);
    }

    #[test]
    fn rescale_refuses_non_finite_values() {
        assert!(map_value(f32::NAN, -1.0, 1.0, -2.0, 2.0).is_err());
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod integration_tests {
    use super::*;
    use crate::{EnvConfig, Info, ResetReturn, StepReturn, WrappedEnv};
    use ndarray::{Array, IxDyn};

    type Tensor = Array<f32, IxDyn>;

    #[derive(Clone)]
    struct Config;
    impl EnvConfig for Config {}

    struct ProbeEnv {
        action_space: BoxSpace<f32>,
        observation_space: BoxSpace<f32>,
        received: Vec<f32>,
        steps: usize,
    }

    impl ProbeEnv {
        fn make() -> Self {
            Self {
                action_space: BoxSpace::new_independent_bounds(
                    vec![2],
                    vec![(-2.0, 4.0), (1.0, 5.0)],
                )
                .expect("valid action bounds fixture"),
                observation_space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)
                    .expect("valid observation bounds fixture"),
                received: Vec::new(),
                steps: 0,
            }
        }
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
            &self.action_space
        }
        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.observation_space
        }
        fn new(_: Config) -> Result<Self> {
            Ok(Self::make())
        }
        fn step(&mut self, action: Tensor) -> Result<StepReturn<Self>> {
            self.received = action.to_vec()?;
            self.steps += 1;
            Ok(StepReturn {
                observation: Array::zeros(IxDyn(&[1])),
                reward: -1.0,
                terminated: false,
                truncated: false,
                info: Info::new(),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            Ok(ResetReturn {
                observation: Array::zeros(IxDyn(&[1])),
                info: Info::new(),
            })
        }
    }

    #[test]
    fn wrapped_rescale_publishes_per_coordinate_box_and_maps_a_real_step() {
        use crate::space::Space;

        let inner = ProbeEnv::make();
        let rescale = RescaleAction::try_new(&inner, vec![-1.0, -2.0], vec![1.0, 2.0]).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(rescale);
        let policy_action = Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 0.0]).unwrap();
        assert!(env.action_space().contains(&policy_action));
        env.reset().unwrap();
        env.step(policy_action).unwrap();
        assert_eq!(env.inner().received, vec![1.0, 3.0]);
        assert_eq!(env.inner().steps, 1);
    }

    #[test]
    fn rescale_rejects_bad_bound_width_and_action_shape_before_inner_step() {
        let inner = ProbeEnv::make();
        assert!(RescaleAction::try_new(&inner, vec![-1.0], vec![1.0, 2.0]).is_err());
        assert!(RescaleAction::try_new(&inner, [-1.0, 1.0], [1.0, 1.0]).is_err());

        let mut rank_two = ProbeEnv::make();
        rank_two.action_space =
            BoxSpace::new_independent_bounds(vec![1, 2], vec![(-2.0, 4.0), (1.0, 5.0)]).unwrap();
        assert!(RescaleAction::try_new(&rank_two, vec![-1.0, -2.0], vec![1.0, 2.0]).is_err());
        assert!(
            RescaleAction::try_new(
                &rank_two,
                RescaleActionBound::shaped(vec![2], vec![-1.0, -2.0]),
                RescaleActionBound::shaped(vec![2], vec![1.0, 2.0]),
            )
            .is_err()
        );
        assert!(
            RescaleAction::try_new(
                &rank_two,
                RescaleActionBound::shaped(vec![1, 2], vec![-1.0, -2.0]),
                RescaleActionBound::shaped(vec![1, 2], vec![1.0, 2.0]),
            )
            .is_ok()
        );

        // An unbounded inner box is only a deferred default target, so construction succeeds and
        // the wrapper refuses reset and actions when driven directly against that box.
        let mut unbounded = ProbeEnv::make();
        unbounded.action_space =
            BoxSpace::new_independent_bounds(vec![2], vec![(f32::NEG_INFINITY, 4.0), (1.0, 5.0)])
                .unwrap();
        let mut rescale = RescaleAction::try_new(&unbounded, -1.0, 1.0).unwrap();
        let Err(error) = rescale.pre_reset(&unbounded) else {
            panic!("reset must be refused");
        };
        assert!(
            error
                .to_string()
                .contains("finite ordered inner bounds at coordinate 0"),
            "{error}"
        );
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                disposition: MutationDisposition::Unchanged,
                ..
            }
        ));
        let mut action = Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 0.0]).unwrap();
        assert!(matches!(
            rescale.wrap_action(&unbounded, &mut action),
            Err(GymnasiumError::SpaceError(_))
        ));

        for (shape, values) in [(vec![1], vec![0.0]), (vec![1, 2], vec![0.0, 0.0])] {
            let inner = ProbeEnv::make();
            let rescale = RescaleAction::try_new(&inner, -1.0, 1.0).unwrap();
            let mut env = WrappedEnv::new(inner).with_wrapper(rescale);
            env.reset().unwrap();
            let bad_shape = Array::from_shape_vec(IxDyn(&shape), values).unwrap();
            assert!(matches!(
                env.step(bad_shape),
                Err(GymnasiumError::EnvironmentOperationError {
                    disposition: MutationDisposition::Unchanged,
                    ..
                })
            ));
            assert_eq!(env.inner().steps, 0);
            // The refusal reached no provider, so no recovery reset is needed.
            assert_eq!(env.disposition(), MutationDisposition::Unchanged);
            env.step(Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 0.0]).unwrap())
                .expect("the stack stays usable");
            assert_eq!(env.inner().steps, 1);
        }
    }

    #[test]
    fn rescale_targets_the_space_published_by_earlier_wrappers() {
        use crate::space::Space;
        use crate::wrappers::transform::TransformAction;

        let inner = ProbeEnv::make();
        // TransformAction accepts actions in [0, 10] and scales them by 0.1 for the inner env.
        let transformed_space = BoxSpace::new_identical_bounds(vec![2], 0.0, 10.0).unwrap();
        let transform = TransformAction::new(transformed_space, |action: &mut Tensor| {
            action
                .with_host_write(|values| {
                    for value in values {
                        *value *= 0.1;
                    }
                })
                .unwrap();
        });
        let rescale = RescaleAction::try_new(&inner, -1.0, 1.0).unwrap();
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(transform)
            .with_wrapper(rescale);
        let policy_action = Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 1.0]).unwrap();
        assert!(env.action_space().contains(&policy_action));
        env.reset().unwrap();
        env.step(policy_action).unwrap();
        // [0, 1] in [-1, 1] maps to [5, 10] in [0, 10], which the transform scales to [0.5, 1].
        // Rescaling into the raw inner box would instead have produced [1, 5] * 0.1.
        assert_eq!(env.inner().received, vec![0.5, 1.0]);
    }

    #[test]
    fn rescale_accepts_an_unbounded_inner_box_behind_a_bounding_wrapper() {
        use crate::space::Space;
        use crate::wrappers::transform::TransformAction;

        let mut inner = ProbeEnv::make();
        inner.action_space =
            BoxSpace::new_identical_bounds(vec![2], f32::NEG_INFINITY, f32::INFINITY).unwrap();
        // TransformAction publishes [-1, 1] and doubles actions for the unbounded inner env.
        let bounded = BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap();
        let transform = TransformAction::new(bounded, |action: &mut Tensor| {
            action
                .with_host_write(|values| {
                    for value in values {
                        *value *= 2.0;
                    }
                })
                .unwrap();
        });
        let rescale = RescaleAction::try_new(&inner, 0.0, 4.0).unwrap();
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(transform)
            .with_wrapper(rescale);
        let policy_action = Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 3.0]).unwrap();
        assert!(env.action_space().contains(&policy_action));
        env.reset().unwrap();
        env.step(policy_action).unwrap();
        // [0, 3] in [0, 4] maps to [-1, 0.5] in [-1, 1], which the transform doubles.
        assert_eq!(env.inner().received, vec![-2.0, 1.0]);

        // Without a bounding wrapper the same inner box is refused before the inner reset.
        let mut inner = ProbeEnv::make();
        inner.action_space =
            BoxSpace::new_identical_bounds(vec![2], f32::NEG_INFINITY, f32::INFINITY).unwrap();
        let rescale = RescaleAction::try_new(&inner, 0.0, 4.0).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(rescale);
        assert!(matches!(
            env.reset(),
            Err(GymnasiumError::EnvironmentOperationError {
                disposition: MutationDisposition::Unchanged,
                ..
            })
        ));
        assert_eq!(env.inner().steps, 0);
    }

    #[test]
    fn rescale_refuses_an_incoming_space_it_cannot_target() {
        use crate::wrappers::transform::TransformAction;
        use crate::{ActionClipping, MutationDisposition};

        // An earlier ActionClipping publishes an unbounded box, which has no finite target.
        let inner = ProbeEnv::make();
        let rescale = RescaleAction::try_new(&inner, -1.0, 1.0).unwrap();
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(ActionClipping::try_new(-2.0_f32, 5.0).unwrap())
            .with_wrapper(rescale);
        let Err(error) = env.reset() else {
            panic!("reset must be refused");
        };
        assert!(
            error
                .to_string()
                .contains("finite ordered inner bounds at coordinate 0"),
            "{error}"
        );
        assert!(matches!(
            error,
            GymnasiumError::EnvironmentOperationError {
                disposition: MutationDisposition::Unchanged,
                ..
            }
        ));
        assert_eq!(env.disposition(), MutationDisposition::Unchanged);
        assert!(
            env.step(Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 0.0]).unwrap())
                .is_err()
        );
        assert_eq!(env.inner().steps, 0);

        // An earlier wrapper that publishes a different action shape is refused the same way.
        let inner = ProbeEnv::make();
        let reshaped = BoxSpace::new_identical_bounds(vec![1, 2], 0.0, 1.0).unwrap();
        let rescale = RescaleAction::try_new(&inner, -1.0, 1.0).unwrap();
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(TransformAction::new(reshaped, |_: &mut Tensor| {}))
            .with_wrapper(rescale);
        let Err(error) = env.reset() else {
            panic!("reset must be refused");
        };
        assert!(
            error
                .to_string()
                .contains("wraps an action space of shape [1, 2]"),
            "{error}"
        );
    }

    #[test]
    fn scalar_clip_wrappers_transform_real_reset_and_step_returns() {
        use crate::wrappers::clipping::{ClipObservation, ClipReward};

        let mut env = WrappedEnv::new(ProbeEnv::make());
        env.add_wrapper(ClipObservation::try_new(2.0_f32, 3.0).unwrap());
        env.add_wrapper(ClipReward::try_new(Some(0.0_f32), None).unwrap());
        assert_eq!(env.reset().unwrap().observation[0], 2.0);
        let step = env
            .step(Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 2.0]).unwrap())
            .unwrap();
        assert_eq!(step.observation[0], 2.0);
        assert_eq!(step.reward, 0.0);
    }

    #[test]
    fn transform_action_publishes_replacement_space_and_runs_in_wrapped_step() {
        use crate::space::Space;
        use crate::wrappers::transform::TransformAction;

        let inner = ProbeEnv::make();
        let policy_space =
            BoxSpace::new_independent_bounds(vec![2], vec![(-1.0, 1.0), (-2.0, 2.0)]).unwrap();
        let transform = TransformAction::new(policy_space, |action: &mut Tensor| {
            action
                .with_host_write(|values| {
                    for value in values {
                        *value += 0.5;
                    }
                })
                .unwrap();
        });
        let mut env = WrappedEnv::new(inner).with_wrapper(transform);
        let policy_action = Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 1.5]).unwrap();
        assert!(env.action_space().contains(&policy_action));
        env.reset().unwrap();
        env.step(policy_action).unwrap();
        assert_eq!(env.inner().received, vec![0.5, 2.0]);
    }

    #[test]
    fn transform_observation_publishes_optional_replacement_space() {
        use crate::wrappers::transform::TransformObservation;

        let replacement_space = BoxSpace::new_identical_bounds(vec![1], 0.0, 2.0).unwrap();
        let transform = TransformObservation::<ProbeEnv, _>::new(|observation: &mut Tensor| {
            observation
                .with_host_write(|values| {
                    for value in values {
                        *value += 2.0;
                    }
                })
                .unwrap();
        })
        .with_observation_space(replacement_space.clone());
        let mut env = WrappedEnv::new(ProbeEnv::make()).with_wrapper(transform);

        assert_eq!(env.observation_space().bounds(), replacement_space.bounds());
        assert_eq!(env.reset().unwrap().observation[0], 2.0);
        assert_eq!(
            env.step(Array::from_shape_vec(IxDyn(&[2]), vec![0.0, 2.0]).unwrap())
                .unwrap()
                .observation[0],
            2.0
        );
    }
}
