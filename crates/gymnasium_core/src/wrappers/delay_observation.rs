//! Delay observations by a fixed number of steps.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt;
use std::marker::PhantomData;
use std::result;

use num_traits::Zero;
use rand::distr::uniform::SampleUniform;

use super::frame_stack::closest_to_zero_frame;
use crate::backend::{DType, TensorLike};
use crate::space::{BoxSpace, checked_element_count};
use crate::utils::error::environment_operation_error;
use crate::{Env, EnvironmentOperation, GymnasiumError, MutationDisposition, Result, Wrapper};

/// The shape of an observation space and its closest-to-zero member, flattened.
type ZeroFrame<V> = (Vec<usize>, Vec<V>);

/// A [`Wrapper`] that returns each observation `delay` observations late, mirroring Gymnasium's
/// `DelayObservation`.
///
/// The reset observation counts as the first observation of an episode. Until `delay`
/// observations have been seen, the wrapper returns the member of the observation space closest
/// to zero (zero clamped into each element's bounds, Gymnasium's `create_zero_array`); after that
/// it returns the observation from `delay` calls earlier. Every reset passed through the wrapper
/// hooks clears the queue, and a `delay` of zero returns each observation unchanged. The
/// observation space is unchanged.
///
/// The space used for the zero observation is the one this wrapper receives in
/// [`Wrapper::observation_space`], i.e. after earlier wrappers in a
/// [`WrappedEnv`](crate::WrappedEnv) stack; a wrapper driven directly uses the inner environment's
/// space. An observation whose shape differs from that space is refused before the queue changes.
///
/// Like Gymnasium's, this wrapper has no vector counterpart.
#[derive(Debug)]
pub struct DelayObservation<E: Env> {
    delay: usize,
    /// Closest-to-zero member of the wrapped space, with its shape, or the reason the space hook
    /// could not size it; `None` until that hook runs.
    zero_frame: RefCell<Option<result::Result<ZeroFrame<E::DType>, String>>>,
    /// The most recent observations, oldest first; never longer than `delay`.
    queue: VecDeque<Vec<E::DType>>,
    marker: PhantomData<fn() -> E>,
}

impl<E: Env> DelayObservation<E> {
    /// Delay observations by `delay` steps.
    #[must_use]
    pub fn new(delay: usize) -> Self {
        Self {
            delay,
            zero_frame: RefCell::new(None),
            queue: VecDeque::new(),
            marker: PhantomData,
        }
    }

    /// The number of observations each returned observation lags behind.
    #[must_use]
    pub const fn delay(&self) -> usize {
        self.delay
    }
}

/// The shape and closest-to-zero member of `space`.
fn zero_frame<V>(space: &BoxSpace<V>) -> Result<ZeroFrame<V>>
where
    V: DType + Zero + SampleUniform + PartialOrd + fmt::Debug + Copy,
    <V as SampleUniform>::Sampler: Clone,
{
    let shape = space.shape().to_vec();
    let element_count = checked_element_count(&shape).ok_or_else(|| {
        GymnasiumError::SpaceError(
            "DelayObservation observation space size overflows usize".to_owned(),
        )
    })?;
    let frame = closest_to_zero_frame(space.bounds(), element_count);
    Ok((shape, frame))
}

impl<E> Wrapper<E> for DelayObservation<E>
where
    E: Env<ObservationSpace = BoxSpace<<E as Env>::DType>>,
    <E as Env>::DType: Zero + SampleUniform + PartialOrd + fmt::Debug + Copy,
    <<E as Env>::DType as SampleUniform>::Sampler: Clone,
{
    /// Refuse a reset before the inner environment runs when the space hook could not size the
    /// wrapped space; nothing has changed, so the provider is reported unchanged.
    fn pre_reset(&mut self, _env: &E) -> Result<()> {
        match &*self.zero_frame.borrow() {
            Some(Err(message)) if self.delay > 0 => Err(environment_operation_error(
                EnvironmentOperation::Reset,
                MutationDisposition::Unchanged,
                GymnasiumError::SpaceError(message.clone()),
            )),
            _ => Ok(()),
        }
    }

    fn post_reset(&mut self, _env: &E) -> Result<()> {
        self.queue.clear();
        Ok(())
    }

    fn wrap_observation(&mut self, env: &E, observation: &mut E::TensorLike) -> Result<()> {
        if self.delay == 0 {
            return Ok(());
        }
        let recorded = self.zero_frame.borrow();
        let fallback;
        let (shape, zero) = match &*recorded {
            Some(Ok((shape, zero))) => (shape, zero),
            Some(Err(message)) => return Err(GymnasiumError::SpaceError(message.clone())),
            None => {
                fallback = zero_frame(env.observation_space())?;
                (&fallback.0, &fallback.1)
            }
        };
        if observation.shape().as_ref() != shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "DelayObservation observation shape {:?} differs from the observation space shape {shape:?}",
                observation.shape()
            )));
        }
        let frame = observation.to_vec()?;
        if frame.len() != zero.len() {
            return Err(GymnasiumError::ValueError(format!(
                "DelayObservation tensor has {} values for shape {shape:?}",
                frame.len()
            )));
        }

        // Build the output first so a backend failure leaves the queue untouched; that costs one
        // copy of the delayed (or placeholder) frame per call.
        let delayed = match self.queue.front() {
            Some(front) if self.queue.len() >= self.delay => front.clone(),
            _ => zero.clone(),
        };
        let delayed = E::TensorLike::from_shape_vec(shape, delayed)?;
        self.queue.push_back(frame);
        if self.queue.len() > self.delay {
            self.queue.pop_front();
        }
        *observation = delayed;
        Ok(())
    }

    /// Records the closest-to-zero member of the wrapped space and publishes that space unchanged.
    fn observation_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, E::ObservationSpace>,
    ) -> Cow<'env, E::ObservationSpace> {
        // The hook is infallible, so a space too large to size is recorded and reported by the
        // next reset (before the inner environment runs) or observation, without the
        // `SpaceError` prefix twice.
        *self.zero_frame.borrow_mut() = Some(zero_frame(&space).map_err(|error| match error {
            GymnasiumError::SpaceError(message) => message,
            error => error.to_string(),
        }));
        space
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::{ClipObservation, EnvConfig, Info, ResetReturn, StepReturn, WrappedEnv};

    type Tensor = ndarray::Array<f32, ndarray::IxDyn>;

    #[derive(Clone)]
    struct Config;
    impl EnvConfig for Config {}

    /// Observes `[counter, counter + 0.5]`, where the counter restarts at `start` on reset and
    /// advances by one per step.
    struct CounterEnv {
        space: BoxSpace<f32>,
        start: f32,
        counter: f32,
    }

    impl CounterEnv {
        fn make(space: BoxSpace<f32>) -> Self {
            Self {
                space,
                start: 10.0,
                counter: 10.0,
            }
        }

        fn observation(&self) -> Tensor {
            Tensor::from_shape_vec(ndarray::IxDyn(&[2]), vec![self.counter, self.counter + 0.5])
                .expect("observation shape matches two fixture values")
        }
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
            Ok(Self::make(BoxSpace::new_identical_bounds(
                vec![2],
                -100.0,
                100.0,
            )?))
        }
        fn step(&mut self, _action: Tensor) -> Result<StepReturn<Self>> {
            self.counter += 1.0;
            Ok(StepReturn {
                observation: self.observation(),
                reward: 0.0,
                terminated: false,
                truncated: false,
                info: Info::new(),
            })
        }
        fn reset(&mut self) -> Result<ResetReturn<Self>> {
            self.counter = self.start;
            Ok(ResetReturn {
                observation: self.observation(),
                info: Info::new(),
            })
        }
    }

    fn values(tensor: &Tensor) -> Vec<f32> {
        tensor.iter().copied().collect()
    }

    fn action() -> Tensor {
        Tensor::zeros(ndarray::IxDyn(&[2]))
    }

    /// The sequence Gymnasium's `DelayObservation(env, delay=2)` returns: zeros for the reset and
    /// first step, then each observation two calls late; a reset starts over.
    #[test]
    fn delayed_observations_follow_gymnasium_and_restart_on_reset() {
        let inner = CounterEnv::new(Config).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(DelayObservation::new(2));
        assert_eq!(values(&env.reset().unwrap().observation), [0.0, 0.0]);
        let mut seen = Vec::new();
        for _ in 0..4 {
            seen.push(values(&env.step(action()).unwrap().observation));
        }
        assert_eq!(
            seen,
            [
                vec![0.0, 0.0],
                vec![10.0, 10.5],
                vec![11.0, 11.5],
                vec![12.0, 12.5]
            ]
        );
        assert_eq!(values(&env.reset().unwrap().observation), [0.0, 0.0]);
        assert_eq!(values(&env.step(action()).unwrap().observation), [0.0, 0.0]);
        assert_eq!(
            values(&env.step(action()).unwrap().observation),
            [10.0, 10.5]
        );
    }

    #[test]
    fn zero_delay_returns_every_observation_unchanged() {
        let inner = CounterEnv::new(Config).unwrap();
        let mut env = WrappedEnv::new(inner).with_wrapper(DelayObservation::new(0));
        assert_eq!(values(&env.reset().unwrap().observation), [10.0, 10.5]);
        assert_eq!(
            values(&env.step(action()).unwrap().observation),
            [11.0, 11.5]
        );
    }

    /// The placeholder is the member of the wrapped space closest to zero, taken from the space
    /// published by earlier wrappers when the wrapper sits in a stack.
    #[test]
    fn placeholder_is_the_space_member_closest_to_zero() {
        let space =
            BoxSpace::new_independent_bounds(vec![2], vec![(2.0, 5.0), (-9.0, -3.0)]).unwrap();
        let mut direct = DelayObservation::<CounterEnv>::new(1);
        let inner = CounterEnv::make(space);
        let mut observation = inner.observation();
        direct.wrap_observation(&inner, &mut observation).unwrap();
        assert_eq!(values(&observation), [2.0, -3.0]);

        // ClipObservation publishes [1, 4]; its intersection with [-100, 100] is the wrapped space.
        let inner = CounterEnv::new(Config).unwrap();
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(ClipObservation::try_new(1.0_f32, 4.0).unwrap())
            .with_wrapper(DelayObservation::new(1));
        assert_eq!(values(&env.reset().unwrap().observation), [1.0, 1.0]);
        assert_eq!(values(&env.step(action()).unwrap().observation), [4.0, 4.0]);
    }

    #[test]
    fn a_wrong_shape_is_refused_before_the_queue_changes() {
        let inner = CounterEnv::new(Config).unwrap();
        let mut wrapper = DelayObservation::<CounterEnv>::new(1);
        let mut wrong = Tensor::zeros(ndarray::IxDyn(&[3]));
        assert!(matches!(
            wrapper.wrap_observation(&inner, &mut wrong),
            Err(GymnasiumError::ValueError(_))
        ));
        assert!(wrapper.queue.is_empty());
        let mut observation = inner.observation();
        wrapper.wrap_observation(&inner, &mut observation).unwrap();
        assert_eq!(values(&observation), [0.0, 0.0]);
        assert_eq!(wrapper.delay(), 1);
    }
}
