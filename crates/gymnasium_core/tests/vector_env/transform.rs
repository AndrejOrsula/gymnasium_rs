//! Closure transforms: scalar action/observation/reward and vector observation/reward wrappers,
//! including published-space overrides and final-observation masks.

use std::sync::{Arc, Mutex};

use gymnasium_core::space::{BoxSpace, DiscreteSpace, Space};
use gymnasium_core::{
    EnvironmentOperation, GymnasiumError, MutationDisposition, TransformAction,
    TransformObservation, TransformReward, VectorAutoResetMode, VectorResetOptions,
    VectorTransformObservation, VectorTransformReward, WrappedEnv, WrappedVectorEnv,
};

use crate::{Act, CounterEnv, Obs};

#[test]
fn transform_action_publishes_its_space_and_maps_actions_before_the_inner_check() {
    let transform = TransformAction::<CounterEnv, _>::new(
        DiscreteSpace::new(4).unwrap(),
        |action: &mut Act| action.mapv_inplace(|value| value % 2),
    );
    let rendered = format!("{transform:?}");
    assert!(rendered.starts_with("TransformAction"), "{rendered}");
    assert!(rendered.contains("action_space"), "{rendered}");

    let mut env = WrappedEnv::new(CounterEnv::with(0, 10).unwrap()).with_wrapper(transform);
    assert_eq!(env.action_space().end(), 4);
    env.reset().unwrap();
    // 3 is outside the inner Discrete(2) space but inside the published Discrete(4) space;
    // the transform maps it to 1 before the inner provider checks it.
    let step = env.step(crate::scalar_action(3)).unwrap();
    assert_eq!(crate::values(&step.observation), vec![1.0]);
    assert_eq!(step.reward, 1.0);

    let step = env.step(crate::scalar_action(2)).unwrap();
    assert_eq!(crate::values(&step.observation), vec![2.0]);
    assert_eq!(env.disposition(), MutationDisposition::Unchanged);

    // Without the mapping the same action reaches the inner Discrete(2) check and is refused.
    let mut identity =
        WrappedEnv::new(CounterEnv::with(0, 10).unwrap()).with_wrapper(TransformAction::<
            CounterEnv,
            _,
        >::new(
            DiscreteSpace::new(4).unwrap(),
            |_: &mut Act| {},
        ));
    identity.reset().unwrap();
    let error = identity
        .step(crate::scalar_action(3))
        .expect_err("unmapped action is outside the inner space");
    match error {
        GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Step,
            disposition: MutationDisposition::ProviderUnknown,
            source,
        } => assert!(
            matches!(
                &*source,
                GymnasiumError::SpaceError(message)
                    if message == "value at index 0 is outside the space bounds"
            ),
            "{source:?}"
        ),
        other => panic!("expected the inner space refusal, got {other:?}"),
    }
}

#[test]
fn transform_observation_keeps_or_overrides_the_inner_space() {
    let preserved = TransformObservation::<CounterEnv, _>::new(|observation: &mut Obs| {
        observation.mapv_inplace(|value| -value);
    });
    assert!(format!("{preserved:?}").contains("observation_space: None"));
    let mut env = WrappedEnv::new(CounterEnv::with(0, 10).unwrap()).with_wrapper(preserved);
    // The inner [-1000, 1000] space is still published.
    assert!(
        env.observation_space()
            .check(&crate::obs(1_000))
            .issue()
            .is_none()
    );
    assert!(
        env.observation_space()
            .check(&crate::obs(1_001))
            .issue()
            .is_some()
    );
    assert_eq!(crate::values(&env.reset().unwrap().observation), vec![-0.0]);
    let step = env.step(crate::scalar_action(1)).unwrap();
    assert_eq!(crate::values(&step.observation), vec![-1.0]);

    let scaled = TransformObservation::<CounterEnv, _>::new(|observation: &mut Obs| {
        observation.mapv_inplace(|value| value * 10_000.0);
    })
    .with_observation_space(BoxSpace::new_identical_bounds(vec![1], 0.0, 1.0e7).unwrap());
    assert!(format!("{scaled:?}").contains("observation_space: Some"));
    let mut env = WrappedEnv::new(CounterEnv::with(0, 10).unwrap()).with_wrapper(scaled);
    assert!(
        env.observation_space()
            .check(&crate::obs(10_000))
            .issue()
            .is_none()
    );
    env.reset().unwrap();
    // 10_000 lies outside the inner [-1000, 1000] space and inside the declared override.
    let step = env.step(crate::scalar_action(1)).unwrap();
    assert_eq!(crate::values(&step.observation), vec![10_000.0]);
}

#[test]
fn transform_reward_applies_once_per_step() {
    let transform = TransformReward::<CounterEnv, _>::new(|reward: f32| reward * 2.0 + 0.5);
    assert_eq!(format!("{transform:?}"), "TransformReward { .. }");
    let mut env = WrappedEnv::new(CounterEnv::with(0, 10).unwrap()).with_wrapper(transform);
    env.reset().unwrap();
    assert_eq!(env.step(crate::scalar_action(0)).unwrap().reward, 2.5);
    assert_eq!(env.step(crate::scalar_action(0)).unwrap().reward, 4.5);
}

#[test]
fn vector_transform_observation_receives_the_final_observation_mask() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let transform = VectorTransformObservation::new({
        let calls = Arc::clone(&calls);
        move |observations: &mut Obs, mask: Option<&[bool]>| {
            calls.lock().unwrap().push(mask.map(<[bool]>::to_vec));
            observations.mapv_inplace(|value| value + 100.0);
        }
    });
    assert_eq!(
        format!("{transform:?}"),
        "VectorTransformObservation { .. }"
    );
    let mut env = WrappedVectorEnv::new(
        crate::split_env(1, 3, VectorAutoResetMode::SameStep),
        transform,
    );
    let reset = env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(crate::values(&reset.observations), vec![100.0, 100.0]);

    let step = env.step(crate::actions(&[0, 0])).unwrap();
    assert_eq!(step.final_observation_mask, vec![true, false]);
    // Lane 0 terminated at state 1 and was reset in the same step.
    assert_eq!(crate::values(&step.observations), vec![100.0, 101.0]);
    let finals = step
        .final_observations
        .expect("lane 0 has a final observation");
    assert_eq!(crate::values(&finals)[0], 101.0);
    assert_eq!(
        *calls.lock().unwrap(),
        vec![None, None, Some(vec![true, false])]
    );
}

#[test]
fn vector_transform_reward_rewrites_the_reward_batch() {
    let transform = VectorTransformReward::new(|rewards: &mut Vec<f32>| {
        for (lane, reward) in rewards.iter_mut().enumerate() {
            *reward = -*reward - lane as f32;
        }
    });
    assert_eq!(format!("{transform:?}"), "VectorTransformReward { .. }");
    let mut env =
        WrappedVectorEnv::new(crate::sync_env(5, VectorAutoResetMode::NextStep), transform);
    env.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(
        env.step(crate::actions(&[0, 1])).unwrap().rewards,
        vec![-1.0, -2.0]
    );

    // A refused action batch surfaces as an unchanged admission error and leaves the stack usable.
    match env.step(crate::actions(&[0, 7])).unwrap_err() {
        GymnasiumError::VectorOperationError {
            failed_worker: None,
            committed_workers,
            disposition: MutationDisposition::Unchanged,
            source,
            ..
        } => {
            assert_eq!(committed_workers, [] as [usize; 0]);
            assert!(
                matches!(
                    &*source,
                    GymnasiumError::SpaceError(message)
                        if message.starts_with("Vector action rejected by batched_action_space")
                ),
                "{source:?}"
            );
        }
        other => panic!("expected an unchanged admission refusal, got {other:?}"),
    }
    assert_eq!(
        env.step(crate::actions(&[1, 1])).unwrap().rewards,
        vec![-2.0, -3.0]
    );
}
