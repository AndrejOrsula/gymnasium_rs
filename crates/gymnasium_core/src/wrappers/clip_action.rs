//! Clip actions to the bounds of the wrapped box action space.

use std::borrow::Cow;
use std::cell::RefCell;
use std::fmt::Debug;

use rand::distr::uniform::SampleUniform;

use super::clipping::clamp_partial;
use super::update_host;
use crate::backend::{DType, TensorLike};
use crate::space::{BoxBounds, BoxSpace, Space};
use crate::{Env, GymnasiumError, Result, Wrapper};

/// Clips every action element into the bounds of the box action space this wrapper wraps,
/// mirroring Gymnasium's `ClipAction`.
///
/// The bounds are those of the space the wrapper actually receives: the inner environment's
/// action space when driven directly, or the space published by the wrappers added before it in a
/// [`WrappedEnv`](crate::WrappedEnv) stack, which [`Wrapper::action_space`] hands over. Float
/// boxes publish their unbounded `-inf..inf` counterpart, so any finite action is accepted and
/// clipped; an unbounded box checks membership but cannot be sampled, so a random policy samples
/// the inner action space instead, and [`check_env`](crate::check_env) on such a stack reports
/// that the published space cannot be sampled. Integer boxes have no unbounded counterpart and
/// keep their space, where Gymnasium's infinite-bound box becomes the full range of a signed
/// dtype and is refused for an unsigned one. NaN elements pass through unchanged, as with
/// `np.clip`.
///
/// Unlike [`ActionClipping`](crate::ActionClipping), which clamps to one fixed range, the bounds
/// here are per element and come from the space.
///
/// Gymnasium's vector `ClipAction` corresponds to wrapping each worker of a
/// [`SyncVectorEnv`](crate::SyncVectorEnv): every float worker publishes the unbounded box, so the
/// batched action space admits out-of-bounds rows, and each worker clips its own row. Integer
/// workers keep their bounded box, so the batched space still refuses out-of-bounds rows.
#[derive(Debug)]
pub struct ClipAction<E: Env> {
    /// Shape and bounds of the wrapped box, re-read from the incoming space by
    /// [`Wrapper::action_space`]. A box's independent bounds always hold one pair per element of
    /// its shape, so an action of this shape has exactly one pair per value.
    target: RefCell<(Vec<usize>, BoxBounds<E::ActionDType>)>,
}

impl<E, V> ClipAction<E>
where
    E: Env<ActionDType = V, ActionSpace = BoxSpace<V>>,
    E::ActionTensorLike: TensorLike<V>,
    V: DType + SampleUniform + PartialOrd + Copy + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    /// Create a clipper whose default bounds are the inner environment's action space.
    #[must_use]
    pub fn new(env: &E) -> Self {
        let space = env.action_space();
        Self {
            target: RefCell::new((
                Space::<V, E::ActionTensorLike>::shape(space).to_vec(),
                space.bounds().clone(),
            )),
        }
    }
}

/// Clamp `value` into `[low, high]`; an unordered value (NaN) compares false and is kept.
fn clamp_element<V: PartialOrd + Copy>(value: &mut V, (low, high): (V, V)) {
    *value = clamp_partial(*value, low, high);
}

impl<E, V> Wrapper<E> for ClipAction<E>
where
    E: Env<ActionDType = V, ActionSpace = BoxSpace<V>>,
    E::ActionTensorLike: TensorLike<V>,
    V: DType + SampleUniform + PartialOrd + Copy + Debug,
    <V as SampleUniform>::Sampler: Clone,
{
    /// Adopts the incoming box's bounds and publishes its unbounded counterpart, or the box
    /// itself when it has none.
    fn action_space<'env>(
        &self,
        _env: &'env E,
        space: Cow<'env, BoxSpace<V>>,
    ) -> Cow<'env, BoxSpace<V>> {
        *self.target.borrow_mut() = (
            Space::<V, E::ActionTensorLike>::shape(space.as_ref()).to_vec(),
            space.bounds().clone(),
        );
        match Space::<V, E::ActionTensorLike>::unbounded_like(space.as_ref()) {
            Some(unbounded) => Cow::Owned(unbounded),
            None => space,
        }
    }

    fn wrap_action(&self, _env: &E, action: &mut E::ActionTensorLike) -> Result<()> {
        let target = self.target.borrow();
        let (shape, bounds) = &*target;
        if action.shape().as_ref() != shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "ClipAction action shape mismatch: expected {shape:?}, got {:?}",
                action.shape()
            )));
        }
        let clip = |values: &mut [V]| match bounds {
            BoxBounds::Identical(pair) => {
                for value in values.iter_mut() {
                    clamp_element(value, *pair);
                }
            }
            BoxBounds::Independent(bounds) => {
                for (value, pair) in values.iter_mut().zip(bounds) {
                    clamp_element(value, *pair);
                }
            }
        };

        // Borrowed-host fast path, as in `ActionClipping`: `Ok(None)` means the backend has no
        // sound borrowed path, so fall back to the owned export/import.
        update_host(action, clip)
    }
}

#[cfg(all(test, feature = "ndarray"))]
mod tests {
    use super::*;
    use crate::wrappers::TransformAction;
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
                    vec![3],
                    vec![(-2.0, 4.0), (1.0, 5.0), (0.0, 0.5)],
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
                reward: 0.0,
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

    fn tensor(values: Vec<f32>) -> Tensor {
        Array::from_shape_vec(IxDyn(&[values.len()]), values)
            .expect("tensor shape matches fixture values")
    }

    #[test]
    fn wrapped_clip_publishes_unbounded_box_and_clips_each_element_to_its_bounds() {
        let inner = ProbeEnv::make();
        let clip = ClipAction::new(&inner);
        let mut env = WrappedEnv::new(inner).with_wrapper(clip);
        assert_eq!(
            env.action_space().bounds(),
            &BoxBounds::Identical((f32::NEG_INFINITY, f32::INFINITY))
        );
        let action = tensor(vec![-7.0, 3.0, 9.0]);
        assert!(env.action_space().contains(&action));
        env.reset().unwrap();
        env.step(action).unwrap();
        assert_eq!(env.inner().received, vec![-2.0, 3.0, 0.5]);
        assert_eq!(env.inner().steps, 1);
    }

    /// Gymnasium's vector `ClipAction` is per-worker clipping here: each worker publishes the
    /// unbounded box, so the batched space admits out-of-bounds rows and every worker clips its
    /// own row to its own bounds.
    #[test]
    fn per_worker_clip_clips_every_row_of_a_vector_step() {
        use crate::{SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorResetOptions};

        let worker = || {
            let inner = ProbeEnv::make();
            let clip = ClipAction::new(&inner);
            WrappedEnv::new(inner).with_wrapper(clip)
        };
        let mut vector =
            SyncVectorEnv::from_envs(vec![worker(), worker()], VectorAutoResetMode::Disabled)
                .unwrap();
        let actions =
            Array::from_shape_vec(IxDyn(&[2, 3]), vec![-7.0, 3.0, 9.0, 1.0, 0.0, -0.25]).unwrap();
        assert!(vector.batched_action_space().contains(&actions));
        vector.reset(VectorResetOptions::new()).unwrap();
        vector.step(actions).unwrap();
        let received = vector
            .envs()
            .iter()
            .map(|env| env.inner().received.clone())
            .collect::<Vec<_>>();
        assert_eq!(received, vec![vec![-2.0, 3.0, 0.5], vec![1.0, 1.0, 0.0]]);
    }

    #[test]
    fn clip_keeps_nan_and_infinite_values_follow_the_bounds() {
        let inner = ProbeEnv::make();
        let clip = ClipAction::new(&inner);
        let mut action = tensor(vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        clip.wrap_action(&inner, &mut action).unwrap();
        let values = action.to_vec().unwrap();
        assert!(values[0].is_nan());
        assert_eq!(&values[1..], &[5.0, 0.0]);
    }

    #[test]
    fn clip_uses_the_space_published_by_earlier_wrappers() {
        let inner = ProbeEnv::make();
        // TransformAction publishes [0, 1] for every element and passes actions through.
        let narrowed = BoxSpace::new_identical_bounds(vec![3], 0.0, 1.0).unwrap();
        let transform = TransformAction::new(narrowed, |_: &mut Tensor| {});
        let clip = ClipAction::new(&inner);
        let mut env = WrappedEnv::new(inner)
            .with_wrapper(transform)
            .with_wrapper(clip);
        env.reset().unwrap();
        env.step(tensor(vec![-1.0, 0.25, 2.0])).unwrap();
        assert_eq!(env.inner().received, vec![0.0, 0.25, 1.0]);
    }

    #[test]
    fn clip_rejects_a_wrong_shape_before_the_inner_step() {
        let inner = ProbeEnv::make();
        let clip = ClipAction::new(&inner);
        let mut action = tensor(vec![0.0, 0.0]);
        let error = clip.wrap_action(&inner, &mut action).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("ClipAction action shape mismatch")
        );
        assert_eq!(action.to_vec().unwrap(), vec![0.0, 0.0]);

        // The refusal reaches no provider, so the stack reports it unchanged and stays usable.
        let mut env = WrappedEnv::new(inner).with_wrapper(clip);
        env.reset().unwrap();
        assert!(matches!(
            env.step(tensor(vec![0.0, 0.0])),
            Err(GymnasiumError::EnvironmentOperationError {
                disposition: crate::MutationDisposition::Unchanged,
                ..
            })
        ));
        assert_eq!(env.inner().steps, 0);
        assert_eq!(env.disposition(), crate::MutationDisposition::Unchanged);
        env.step(tensor(vec![0.0, 0.0, 0.0]))
            .expect("no recovery reset is needed");
        assert_eq!(env.inner().steps, 1);
    }
}
