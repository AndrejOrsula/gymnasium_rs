//! Cross-worker data model: `VectorInfo` dict-of-arrays <-> list-of-dicts round-trip, `BatchSpace` sampling/validation (including zero-element tensors and unbatchable spaces), and semantic space compatibility at construction.

use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace, Space, SpaceSampleUniform, TextSpace},
    split_batched_tensor, BatchSpace, GymnasiumError, Info, InfoValue, SyncVectorEnv,
    VectorAutoResetMode, VectorInfo,
};
use ndarray::{Array, IxDyn};

use crate::{actions, Act, CounterEnv, Obs};

#[test]
fn vector_info_round_trips_between_dict_of_arrays_and_list_of_dicts() {
    let mut worker_zero = Info::new();
    worker_zero.insert("score", 1_u64);
    worker_zero.insert("shared", true);
    let mut worker_one = Info::new();
    worker_one.insert("score", 2_u64);

    let vector_info = VectorInfo::from_infos([worker_zero, worker_one]);
    assert_eq!(
        vector_info.get("score").unwrap(),
        &[Some(InfoValue::U64(1)), Some(InfoValue::U64(2))]
    );
    assert_eq!(
        vector_info.get("shared").unwrap(),
        &[Some(InfoValue::Bool(true)), None]
    );

    let infos = vector_info.to_infos();
    assert_eq!(infos[0].get("score"), Some(&InfoValue::U64(1)));
    assert_eq!(infos[0].get("shared"), Some(&InfoValue::Bool(true)));
    assert_eq!(infos[1].get("score"), Some(&InfoValue::U64(2)));
    assert!(infos[1].get("shared").is_none());
}

#[test]
fn batched_space_samples_and_rejects_wrong_worker_values() {
    let action_space = DiscreteSpace::new(2).unwrap();
    let batched = BatchSpace::new::<usize, Act>(action_space, 2).unwrap();
    let sample: Act = batched.sample_seeded(4).unwrap();
    assert_eq!(sample.shape(), &[2, 1]);

    let invalid = actions(&[0, 7]);
    assert!(batched.check(&invalid).is_invalid());
}

#[test]
fn zero_element_tensors_split_and_validate_in_batch_space() {
    let batched: Obs = Array::from_shape_vec(IxDyn(&[3, 0, 2]), Vec::new()).unwrap();
    let workers = split_batched_tensor::<f32, Obs>(&batched, 3, &[0, 2]).unwrap();

    assert_eq!(workers.len(), 3);
    for worker in &workers {
        assert_eq!(worker.shape(), &[0, 2]);
        assert!(worker.as_slice().unwrap().is_empty());
    }

    let space = BoxSpace::new_identical_bounds(vec![0, 2], -1.0, 1.0).unwrap();
    let batched_space = BatchSpace::new::<f32, Obs>(space, 3).unwrap();
    assert!(batched_space.check(&batched).is_valid());

    let text = TextSpace::<u8>::new(3).unwrap();
    let error = match BatchSpace::new::<u8, Array<u8, IxDyn>>(text, 2) {
        Ok(_) => panic!("variable-length text must not be batchable"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        GymnasiumError::SpaceError(message)
            if message.contains("BatchSpace") && message.contains("variable length")
    ));
}

#[test]
fn sync_vector_rejects_equal_shaped_incompatible_box_and_discrete_spaces() {
    let mut discrete_mismatch = CounterEnv::with(1, 10).unwrap();
    discrete_mismatch.action_space = DiscreteSpace::new_at(1, 2).unwrap();
    let action_error = match SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 10).unwrap(), discrete_mismatch],
        VectorAutoResetMode::Disabled,
    ) {
        Ok(_) => panic!("equal-shaped incompatible discrete spaces must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        action_error,
        GymnasiumError::InvalidConfigError(message)
            if message.contains("Worker 1 action space")
                && message.contains("semantically incompatible")
    ));

    let mut box_mismatch = CounterEnv::with(1, 10).unwrap();
    box_mismatch.observation_space = BoxSpace::new_identical_bounds(vec![1], -2.0, 1.0).unwrap();
    let observation_error = match SyncVectorEnv::from_envs(
        vec![CounterEnv::with(0, 10).unwrap(), box_mismatch],
        VectorAutoResetMode::Disabled,
    ) {
        Ok(_) => panic!("equal-shaped incompatible box spaces must be rejected"),
        Err(error) => error,
    };
    assert!(matches!(
        observation_error,
        GymnasiumError::InvalidConfigError(message)
            if message.contains("Worker 1 observation space")
                && message.contains("semantically incompatible")
    ));
}
