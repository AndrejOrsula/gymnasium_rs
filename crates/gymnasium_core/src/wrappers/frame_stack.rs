//! Stack recent observations along a new leading axis.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::result;

use num_traits::Zero;
use rand::distr::uniform::SampleUniform;

use crate::backend::TensorLike;
use crate::space::{BoxBounds, BoxSpace, checked_element_count};
use crate::utils::error::environment_operation_error;
use crate::{
    Env, EnvironmentOperation, GymnasiumError, MutationDisposition, Result, Space, Wrapper,
};

/// How [`FrameStackObservation`] fills frames before the first observation of an episode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FrameStackPadding<T> {
    /// Repeat the first observation across the initial stack.
    Reset,
    /// Fill older frames with the space member closest to zero: zero clamped into each element's
    /// `[low, high]`, as Gymnasium's `create_zero_array` does, so padding stays inside the space.
    Zero,
    /// Fill older frames with this flattened observation, which must belong to the wrapped space.
    Custom(Vec<T>),
}

/// A [`Wrapper`] that stacks the latest observations on a new leading axis.
///
/// The wrapped observation space must be a [`BoxSpace`]. Its shape `[a, b]` becomes
/// `[stack_size, a, b]`, and each bound is repeated once for every frame. Padding applies only
/// after reset: `Reset` repeats the reset observation, while `Zero` and `Custom` fill older frames
/// with a fixed frame that must belong to the wrapped space.
///
/// The wrapped space is the one this wrapper receives in [`Wrapper::observation_space`], i.e. after
/// earlier wrappers in a [`WrappedEnv`](crate::WrappedEnv) stack, not the raw inner environment's.
/// That hook is the earliest point the space is known, so the fixed padding frame is resolved
/// there. The hook is infallible, so an invalid `Custom` frame is recorded and reported as a
/// [`GymnasiumError::SpaceError`] by the next reset, before the inner environment is reset and
/// with the provider reported unchanged. When the hook never ran (the wrapper is driven directly
/// rather than through a stack), nothing is recorded: padding is resolved against the inner
/// environment's space again on every reset, when [`Wrapper::wrap_observation`] receives the reset
/// observation. The inner environment has already reset by then, so an invalid `Custom` frame is
/// reported only as a [`GymnasiumError::SpaceError`] from that hook, after the provider changed.
///
/// History is cleared after every reset passed through the scalar wrapper hooks.
#[derive(Debug)]
pub struct FrameStackObservation<E: Env> {
    stack_size: usize,
    padding: FrameStackPadding<E::DType>,
    /// Fixed padding frame resolved against the wrapped space by the space hook, or the reason it
    /// could not be. `None` until the hook runs; also `None` for [`FrameStackPadding::Reset`].
    resolved_padding: RefCell<Option<result::Result<Vec<E::DType>, String>>>,
    /// The `stack_size - 1` frames before the current one, oldest first.
    history: VecDeque<Vec<E::DType>>,
    reset_pending: bool,
    marker: PhantomData<fn() -> E>,
}

impl<E: Env> FrameStackObservation<E> {
    /// Create a frame stack with reset-observation padding, rejecting a zero stack size.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `stack_size` is zero.
    pub fn new(stack_size: usize) -> Result<Self> {
        if stack_size == 0 {
            return Err(GymnasiumError::ValueError(
                "FrameStackObservation stack_size must be at least 1".to_owned(),
            ));
        }
        Ok(Self {
            stack_size,
            padding: FrameStackPadding::Reset,
            resolved_padding: RefCell::new(None),
            history: VecDeque::new(),
            reset_pending: false,
            marker: PhantomData,
        })
    }

    /// Select how the older frames are initialized after reset.
    #[must_use]
    pub fn with_padding(mut self, padding: FrameStackPadding<E::DType>) -> Self {
        self.padding = padding;
        // A frame resolved for the previous padding no longer applies.
        *self.resolved_padding.get_mut() = None;
        self
    }

    /// Number of observations in the output stack.
    #[must_use]
    pub const fn stack_size(&self) -> usize {
        self.stack_size
    }

    fn stack(
        &self,
        history: &VecDeque<Vec<E::DType>>,
        current: &[E::DType],
    ) -> Result<Vec<E::DType>> {
        let capacity = current.len().checked_mul(self.stack_size).ok_or_else(|| {
            GymnasiumError::ValueError(
                "FrameStackObservation output size overflows usize".to_owned(),
            )
        })?;
        let mut values = Vec::with_capacity(capacity);
        for frame in history {
            values.extend_from_slice(frame);
        }
        values.extend_from_slice(current);
        Ok(values)
    }

    fn push_frame(&mut self, frame: Vec<E::DType>) {
        let history_size = self.stack_size.saturating_sub(1);
        if history_size == 0 {
            self.history.clear();
            return;
        }
        if self.history.len() == history_size {
            self.history.pop_front();
        }
        self.history.push_back(frame);
    }
}

/// The member of a box closest to zero, element by element: zero clamped into each element's
/// `[low, high]`, as Gymnasium's `create_zero_array` builds it. `element_count` sizes identical
/// bounds; independent bounds already hold one pair per element.
pub(super) fn closest_to_zero_frame<V: Zero + PartialOrd + Copy>(
    bounds: &BoxBounds<V>,
    element_count: usize,
) -> Vec<V> {
    let zero = V::zero();
    let closest_to_zero = |&(low, high): &(V, V)| {
        if low > zero {
            low
        } else if high < zero {
            high
        } else {
            zero
        }
    };
    match bounds {
        BoxBounds::Identical(bounds) => vec![closest_to_zero(bounds); element_count],
        BoxBounds::Independent(bounds) => bounds.iter().map(closest_to_zero).collect(),
    }
}

impl<E> FrameStackObservation<E>
where
    E: Env<ObservationSpace = BoxSpace<<E as Env>::DType>>,
    <E as Env>::DType: Zero + SampleUniform + PartialOrd + fmt::Debug + Copy,
    <<E as Env>::DType as SampleUniform>::Sampler: Clone,
{
    /// The fixed padding frame for `space`, or `None` when padding repeats the reset observation.
    fn padding_frame(&self, space: &BoxSpace<E::DType>) -> Result<Option<Vec<E::DType>>> {
        let element_count = checked_element_count(space.shape()).ok_or_else(|| {
            GymnasiumError::SpaceError(
                "FrameStackObservation observation space size overflows usize".to_owned(),
            )
        })?;
        match &self.padding {
            FrameStackPadding::Reset => Ok(None),
            FrameStackPadding::Zero => {
                Ok(Some(closest_to_zero_frame(space.bounds(), element_count)))
            }
            FrameStackPadding::Custom(values) => {
                if values.len() != element_count {
                    return Err(GymnasiumError::SpaceError(format!(
                        "FrameStackObservation custom padding has {} values; expected {element_count}",
                        values.len()
                    )));
                }
                let custom = E::TensorLike::from_shape_vec(space.shape(), values.clone())?;
                if !space.contains(&custom) {
                    return Err(GymnasiumError::SpaceError(
                        "FrameStackObservation custom padding is outside the wrapped observation space"
                            .to_owned(),
                    ));
                }
                Ok(Some(values.clone()))
            }
        }
    }

    /// The padding frame recorded by the space hook, falling back to the inner environment's
    /// space when the hook never ran.
    fn resolved_padding_frame(&self, env: &E) -> Result<Option<Vec<E::DType>>> {
        match &*self.resolved_padding.borrow() {
            Some(Ok(frame)) => return Ok(Some(frame.clone())),
            Some(Err(message)) => return Err(GymnasiumError::SpaceError(message.clone())),
            None => {}
        }
        self.padding_frame(env.observation_space())
    }
}

impl<E> Wrapper<E> for FrameStackObservation<E>
where
    E: Env<ObservationSpace = BoxSpace<<E as Env>::DType>>,
    <E as Env>::DType: Zero + SampleUniform + PartialOrd + fmt::Debug + Copy,
    <<E as Env>::DType as SampleUniform>::Sampler: Clone,
{
    /// Refuse a reset before the inner environment runs when the space hook recorded an invalid
    /// padding frame; nothing has changed, so the provider is reported unchanged.
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        match &*self.resolved_padding.borrow() {
            Some(Err(message)) => Err(environment_operation_error(
                EnvironmentOperation::Reset,
                MutationDisposition::Unchanged,
                GymnasiumError::SpaceError(message.clone()),
            )),
            _ => Ok(()),
        }
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.history.clear();
        self.reset_pending = true;
        Ok(())
    }

    fn wrap_observation(&mut self, env: &E, observation: &mut E::TensorLike) -> Result<()> {
        let shape = observation.shape().into_owned();
        let element_count = checked_element_count(&shape).ok_or_else(|| {
            GymnasiumError::ValueError(
                "FrameStackObservation input shape overflows usize".to_owned(),
            )
        })?;
        let frame = observation.to_vec()?;
        if frame.len() != element_count {
            return Err(GymnasiumError::ValueError(format!(
                "FrameStackObservation tensor has {} values for shape {shape:?}",
                frame.len()
            )));
        }

        let reset_history = if self.reset_pending {
            let padding = self
                .resolved_padding_frame(env)?
                .unwrap_or_else(|| frame.clone());
            if padding.len() != frame.len() {
                return Err(GymnasiumError::SpaceError(format!(
                    "FrameStackObservation padding has {} values; expected {}",
                    padding.len(),
                    frame.len()
                )));
            }
            Some(VecDeque::from(vec![padding; self.stack_size - 1]))
        } else {
            None
        };

        // Construct first so a backend failure neither consumes the pending reset padding nor
        // advances the rolling history.
        let stacked_values = self.stack(reset_history.as_ref().unwrap_or(&self.history), &frame)?;
        let mut stacked_shape = Vec::with_capacity(shape.len() + 1);
        stacked_shape.push(self.stack_size);
        stacked_shape.extend_from_slice(&shape);
        let stacked = E::TensorLike::from_shape_vec(&stacked_shape, stacked_values)?;
        if let Some(history) = reset_history {
            self.history = history;
            self.reset_pending = false;
        }
        self.push_frame(frame);
        *observation = stacked;
        Ok(())
    }

    /// Publishes the stacked space and, as the earliest point the wrapped space is known, resolves
    /// the fixed padding frame against it (see [`FrameStackObservation`]).
    fn observation_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ObservationSpace>,
    ) -> Cow<'env, E::ObservationSpace> {
        *self.resolved_padding.borrow_mut() = match self.padding_frame(&space) {
            Ok(Some(frame)) => Some(Ok(frame)),
            Ok(None) => None,
            // Keep the bare message so the reported `SpaceError` is not prefixed twice.
            Err(GymnasiumError::SpaceError(message)) => Some(Err(message)),
            Err(error) => Some(Err(error.to_string())),
        };
        let mut shape = Vec::with_capacity(space.shape().len() + 1);
        shape.push(self.stack_size);
        shape.extend_from_slice(space.shape());
        let bounds = match space.bounds() {
            BoxBounds::Identical(bounds) => BoxBounds::Identical(*bounds),
            BoxBounds::Independent(bounds) => BoxBounds::Independent(
                (0..self.stack_size)
                    .flat_map(|_| bounds.iter().copied())
                    .collect(),
            ),
        };
        // An invalid/overflowing configured stack is rejected by wrapper operations. The trait's
        // metadata hook is infallible, so retain the inner space if its impossible metadata cannot
        // be represented.
        BoxSpace::new(shape, bounds).map_or(space, Cow::Owned)
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::{
        ClipObservation, EnvConfig, Info, ResetReturn, StepReturn, SyncVectorEnv,
        VectorAutoResetMode, VectorEnv, VectorResetOptions, WrappedEnv,
    };

    type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

    #[derive(Clone)]
    struct Config;
    impl EnvConfig for Config {}

    struct TestEnv {
        space: BoxSpace<f32>,
    }

    impl Env for TestEnv {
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
            &self.space
        }
        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.space
        }
        fn new(_: Config) -> Result<Self> {
            Ok(Self {
                space: BoxSpace::new_independent_bounds(vec![2], vec![(-1.0, 1.0), (0.0, 2.0)])?,
            })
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
                observation: tensor(&[0.5, 1.0]),
                info: Info::new(),
            })
        }
    }

    fn tensor(values: &[f32]) -> Tensor {
        Tensor::from_shape_vec(ndarray::IxDyn(&[2]), values.to_vec())
            .expect("tensor shape matches two fixture values")
    }

    #[test]
    fn reset_zero_and_custom_padding_initialize_leading_stack() {
        for (padding, expected) in [
            (FrameStackPadding::Reset, vec![0.5, 1.0, 0.5, 1.0]),
            (FrameStackPadding::Zero, vec![0.0, 0.0, 0.5, 1.0]),
            (
                FrameStackPadding::Custom(vec![-1.0, 2.0]),
                vec![-1.0, 2.0, 0.5, 1.0],
            ),
        ] {
            let mut env = TestEnv::new(Config).unwrap();
            let mut wrapper = FrameStackObservation::<TestEnv>::new(2)
                .unwrap()
                .with_padding(padding);
            wrapper.post_reset(&env).unwrap();
            let mut observation = env.reset().unwrap().observation;
            wrapper.wrap_observation(&env, &mut observation).unwrap();
            let shape = observation.shape();
            assert_eq!(shape, &[2, 2]);
            assert_eq!(observation.to_vec().unwrap(), expected);
        }
    }

    #[test]
    fn reset_clears_previous_episode_history() {
        let env = TestEnv::new(Config).unwrap();
        let mut wrapper = FrameStackObservation::<TestEnv>::new(2).unwrap();
        wrapper.post_reset(&env).unwrap();
        let mut observation = tensor(&[0.5, 1.0]);
        wrapper.wrap_observation(&env, &mut observation).unwrap();
        let mut observation = tensor(&[-0.5, 0.0]);
        wrapper.wrap_observation(&env, &mut observation).unwrap();
        assert_eq!(observation.to_vec().unwrap(), [0.5, 1.0, -0.5, 0.0]);
        wrapper.post_reset(&env).unwrap();
        let mut observation = tensor(&[0.5, 1.0]);
        wrapper.wrap_observation(&env, &mut observation).unwrap();
        assert_eq!(observation.to_vec().unwrap(), [0.5, 1.0, 0.5, 1.0]);
    }

    #[test]
    fn stacked_box_shape_and_independent_bounds_repeat_per_frame() {
        let env = TestEnv::new(Config).unwrap();
        let wrapper = FrameStackObservation::<TestEnv>::new(3).unwrap();
        let space = wrapper.observation_space(&env, Cow::Borrowed(env.observation_space()));
        assert_eq!(space.shape(), &[3, 2]);
        assert_eq!(
            space.bounds(),
            &BoxBounds::Independent(vec![
                (-1.0, 1.0),
                (0.0, 2.0),
                (-1.0, 1.0),
                (0.0, 2.0),
                (-1.0, 1.0),
                (0.0, 2.0),
            ])
        );
    }

    #[test]
    fn custom_padding_must_belong_to_inner_space() {
        let env = TestEnv::new(Config).unwrap();
        let mut wrapper = FrameStackObservation::<TestEnv>::new(2)
            .unwrap()
            .with_padding(FrameStackPadding::Custom(vec![5.0, 1.0]));
        wrapper.post_reset(&env).unwrap();
        let mut observation = tensor(&[0.5, 1.0]);
        assert!(wrapper.wrap_observation(&env, &mut observation).is_err());
    }

    #[test]
    fn zero_stack_size_is_rejected_at_construction() {
        assert!(FrameStackObservation::<TestEnv>::new(0).is_err());
    }

    fn values(observation: &Tensor) -> Vec<f32> {
        observation.iter().copied().collect()
    }

    #[test]
    fn wrapped_stack_rolls_frames_and_publishes_the_stacked_space() {
        let mut env = WrappedEnv::new(TestEnv::new(Config).unwrap())
            .with_wrapper(FrameStackObservation::<TestEnv>::new(3).unwrap());
        assert_eq!(env.observation_space().shape(), &[3, 2]);
        let reset = env.reset().unwrap().observation;
        assert_eq!(values(&reset), [0.5, 1.0, 0.5, 1.0, 0.5, 1.0]);
        assert!(env.observation_space().contains(&reset));
        let step = env.step(tensor(&[-0.5, 0.0])).unwrap().observation;
        assert_eq!(values(&step), [0.5, 1.0, 0.5, 1.0, -0.5, 0.0]);
        let step = env.step(tensor(&[1.0, 2.0])).unwrap().observation;
        assert_eq!(values(&step), [0.5, 1.0, -0.5, 0.0, 1.0, 2.0]);
        assert!(env.observation_space().contains(&step));
    }

    #[test]
    fn rolling_history_keeps_the_latest_frames_for_every_stack_size() {
        for stack_size in 1..=4 {
            let mut env = WrappedEnv::new(TestEnv::new(Config).unwrap())
                .with_wrapper(FrameStackObservation::<TestEnv>::new(stack_size).unwrap());
            // Reset padding repeats the reset observation across the whole initial stack.
            let mut timeline = vec![[0.5_f32, 1.0]; stack_size];
            let latest = |timeline: &[[f32; 2]]| timeline[timeline.len() - stack_size..].concat();
            assert_eq!(values(&env.reset().unwrap().observation), latest(&timeline));
            // Roll well past the history length so the oldest frame is evicted repeatedly.
            for step in 0_u8..12 {
                let frame = [f32::from(step) / 20.0, 1.0];
                timeline.push(frame);
                let observation = env.step(tensor(&frame)).unwrap().observation;
                assert_eq!(
                    values(&observation),
                    latest(&timeline),
                    "stack_size {stack_size}, step {step}"
                );
            }
        }
    }

    #[test]
    fn zero_padding_clamps_zero_into_bounds_that_exclude_it() {
        let mut inner = TestEnv::new(Config).unwrap();
        inner.space =
            BoxSpace::new_independent_bounds(vec![2], vec![(0.25, 3.0), (-4.0, -2.0)]).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(
            FrameStackObservation::<TestEnv>::new(2)
                .unwrap()
                .with_padding(FrameStackPadding::Zero),
        );
        assert_eq!(
            values(&env.reset().unwrap().observation),
            [0.25, -2.0, 0.5, 1.0]
        );

        let mut inner = TestEnv::new(Config).unwrap();
        inner.space = BoxSpace::new_identical_bounds(vec![2], -3.0, -1.0).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(
            FrameStackObservation::<TestEnv>::new(2)
                .unwrap()
                .with_padding(FrameStackPadding::Zero),
        );
        assert_eq!(
            values(&env.reset().unwrap().observation),
            [-1.0, -1.0, 0.5, 1.0]
        );
    }

    #[test]
    fn zero_padding_uses_the_space_published_by_earlier_wrappers() {
        let mut env = WrappedEnv::new(TestEnv::new(Config).unwrap());
        env.add_wrapper(ClipObservation::try_new(0.25_f32, 0.75).unwrap());
        env.add_wrapper(
            FrameStackObservation::<TestEnv>::new(2)
                .unwrap()
                .with_padding(FrameStackPadding::Zero),
        );
        let reset = env.reset().unwrap().observation;
        // The raw inner space admits zero, but the clipped space it wraps does not.
        assert_eq!(values(&reset), [0.25, 0.25, 0.5, 0.75]);
        assert!(env.observation_space().contains(&reset));
    }

    #[test]
    fn custom_padding_is_validated_against_the_wrapped_space_before_reset() {
        for (padding, message) in [
            // Inside the raw inner space but outside the clipped space this wrapper receives.
            (vec![-1.0, 2.0], "outside the wrapped observation space"),
            (vec![0.5], "has 1 values; expected 2"),
        ] {
            let mut env = WrappedEnv::new(TestEnv::new(Config).unwrap());
            env.add_wrapper(ClipObservation::try_new(0.25_f32, 0.75).unwrap());
            env.add_wrapper(
                FrameStackObservation::<TestEnv>::new(2)
                    .unwrap()
                    .with_padding(FrameStackPadding::Custom(padding)),
            );
            let Err(error) = env.reset() else {
                panic!("reset must be refused");
            };
            assert!(error.to_string().contains(message), "{error}");
            assert!(matches!(
                error,
                GymnasiumError::EnvironmentOperationError {
                    disposition: MutationDisposition::Unchanged,
                    ..
                }
            ));
            assert_eq!(env.disposition(), MutationDisposition::Unchanged);
        }

        let mut env = WrappedEnv::new(TestEnv::new(Config).unwrap());
        env.add_wrapper(ClipObservation::try_new(0.25_f32, 0.75).unwrap());
        env.add_wrapper(
            FrameStackObservation::<TestEnv>::new(2)
                .unwrap()
                .with_padding(FrameStackPadding::Custom(vec![0.25, 0.75])),
        );
        assert_eq!(
            values(&env.reset().unwrap().observation),
            [0.25, 0.75, 0.5, 0.75]
        );
    }

    /// Observes its step count and terminates on the second step.
    struct CounterEnv {
        space: BoxSpace<f32>,
        count: f32,
    }

    impl Env for CounterEnv {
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
            &self.space
        }
        fn observation_space(&self) -> &Self::ObservationSpace {
            &self.space
        }
        fn new(_: Config) -> Result<Self> {
            Ok(Self {
                space: BoxSpace::new_identical_bounds(vec![1], -10.0, 10.0)?,
                count: 0.0,
            })
        }
        fn step(&mut self, _: Tensor) -> Result<StepReturn<Self>> {
            self.count += 1.0;
            Ok(StepReturn {
                observation: Tensor::from_elem(ndarray::IxDyn(&[1]), self.count),
                reward: 0.0,
                terminated: self.count >= 2.0,
                truncated: false,
                info: Info::new(),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.count = 0.0;
            Ok(ResetReturn {
                observation: Tensor::from_elem(ndarray::IxDyn(&[1]), 0.0),
                info: Info::new(),
            })
        }
    }

    fn stacked_vector(mode: VectorAutoResetMode) -> SyncVectorEnv<WrappedEnv<CounterEnv>> {
        let worker = || {
            WrappedEnv::new(CounterEnv::new(Config).expect("valid counter environment fixture"))
                .with_wrapper(
                    FrameStackObservation::<CounterEnv>::new(2).expect("positive frame stack size"),
                )
        };
        SyncVectorEnv::from_envs(vec![worker(), worker()], mode)
            .expect("valid wrapped worker fixtures")
    }

    fn vector_action() -> Tensor {
        Tensor::zeros(ndarray::IxDyn(&[2, 1]))
    }

    #[test]
    fn vector_same_step_autoreset_restarts_the_stack_and_keeps_the_final_stack() {
        let mut env = stacked_vector(VectorAutoResetMode::SameStep);
        let reset = env.reset(VectorResetOptions::new()).unwrap();
        assert_eq!(reset.observations.shape(), &[2, 2, 1]);
        assert_eq!(values(&reset.observations), [0.0, 0.0, 0.0, 0.0]);
        let step = env.step(vector_action()).unwrap();
        assert_eq!(values(&step.observations), [0.0, 1.0, 0.0, 1.0]);
        assert!(step.final_observations.is_none());

        let terminal = env.step(vector_action()).unwrap();
        assert_eq!(terminal.final_observation_mask, vec![true, true]);
        assert_eq!(
            values(terminal.final_observations.as_ref().unwrap()),
            [1.0, 2.0, 1.0, 2.0]
        );
        // The autoreset passes through the stack's reset hooks, so no frame leaks across episodes.
        assert_eq!(values(&terminal.observations), [0.0, 0.0, 0.0, 0.0]);
        let step = env.step(vector_action()).unwrap();
        assert_eq!(values(&step.observations), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn vector_next_step_autoreset_restarts_the_stack() {
        let mut env = stacked_vector(VectorAutoResetMode::NextStep);
        env.reset(VectorResetOptions::new()).unwrap();
        env.step(vector_action()).unwrap();
        let terminal = env.step(vector_action()).unwrap();
        assert_eq!(values(&terminal.observations), [1.0, 2.0, 1.0, 2.0]);
        let reset = env.step(vector_action()).unwrap();
        assert_eq!(values(&reset.observations), [0.0, 0.0, 0.0, 0.0]);
        let step = env.step(vector_action()).unwrap();
        assert_eq!(values(&step.observations), [0.0, 1.0, 0.0, 1.0]);
    }
}
