//! Cross-worker data model: `VectorInfo` dict-of-arrays <-> list-of-dicts round-trip, `BatchSpace` sampling/validation (including zero-element tensors and unbatchable spaces), and semantic space compatibility at construction.

use gymnasium_core::{
    space::{BoxSpace, DiscreteSpace, Space, SpaceSampleUniform, TextSpace},
    split_batched_tensor, BatchSpace, GymnasiumError, Info, InfoValue, SpaceCheckIssue,
    SyncVectorEnv, VectorAutoResetMode, VectorInfo, ELAPSED_STEPS_KEY,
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

/// The elapsed-steps CONTRACT (consumed downstream for `gamma^dt` discounting): the key string is
/// pinned — downstream crates compile against this constant, and a silent rename would desynchronize
/// emitters from consumers — and the value travels the vector info path as a per-lane `U64` with
/// per-lane absence intact (absence means `dt = 1` to every consumer). The pre/post-reset SPLIT of
/// the channel itself (`final_infos` carries the pre-reset step's info) is pinned by
/// `same_step_autoreset_preserves_final_observation_and_returns_reset_observation`, key-agnostic,
/// which is what makes a wrapper-emitted `elapsed_steps` reach a truncated transition's consumer
/// correctly.
#[test]
fn elapsed_steps_key_is_pinned_and_travels_per_lane() {
    assert_eq!(ELAPSED_STEPS_KEY, "elapsed_steps");

    let mut repeat_lane = Info::new();
    repeat_lane.insert(ELAPSED_STEPS_KEY, 4_u64);
    let vector_info = VectorInfo::from_infos([Info::new(), repeat_lane]);
    assert_eq!(
        vector_info.get(ELAPSED_STEPS_KEY).unwrap(),
        &[None, Some(InfoValue::U64(4))],
        "a per-lane elapsed-step count must ride its lane slot, with the silent lane ABSENT \
         rather than defaulted — absence is the consumer's dt = 1 backfill, not the emitter's"
    );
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
fn batch_space_sample_reserves_worker_collection_before_sampling() {
    let single = BoxSpace::<f32>::new_identical_bounds(vec![0], 0.0, 0.0).unwrap();
    let batched = BatchSpace::new::<f32, Obs>(single, usize::MAX).unwrap();

    let result: gymnasium_core::GymnasiumResult<Obs> = batched.sample_seeded(0);
    let error = result.expect_err("an impossible worker collection must return a typed error");
    assert!(matches!(error, GymnasiumError::ValueError(message) if message.contains("reserve")));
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

#[test]
fn batch_space_reports_the_offending_worker_index_for_every_worker_position() {
    // Batched validation checks each worker over a borrowed run of the batch
    // rather than splitting it into owned per-worker tensors. Every worker
    // position must still be reported by its own index, and a fully valid batch
    // must still pass.
    let single = BoxSpace::new_identical_bounds(vec![2], -1.0_f32, 1.0).unwrap();
    let batched_space = BatchSpace::new::<f32, Obs>(single, 3).unwrap();

    let valid = Obs::from_shape_vec(IxDyn(&[3, 2]), vec![0.0_f32; 6]).unwrap();
    assert!(batched_space.check(&valid).is_valid());

    for worker_index in 0..3 {
        let mut values = vec![0.0_f32; 6];
        values[worker_index * 2 + 1] = 5.0;
        let batch = Obs::from_shape_vec(IxDyn(&[3, 2]), values).unwrap();
        let issue = batched_space
            .check(&batch)
            .issue()
            .cloned()
            .expect("an out-of-bounds worker must be rejected");
        assert!(
            matches!(issue, SpaceCheckIssue::InvalidValue { index } if index == worker_index),
            "worker {worker_index} must be named by the reported issue, got {issue:?}"
        );
    }
}

#[test]
fn batch_space_rejects_a_non_contiguous_batch_instead_of_reading_memory_order() {
    // Batched validation may only take its borrowed route for a contiguous
    // batch. A transposed view has the right shape but the wrong element order,
    // and must still be rejected outright rather than validated in memory order.
    let single = BoxSpace::new_identical_bounds(vec![2], 0.0_f32, 1.0).unwrap();
    let batched_space = BatchSpace::new::<f32, Obs>(single, 2).unwrap();

    // Logical rows after transposing are [0.0, 9.0] and [0.0, 0.0]: the 9.0 is
    // out of bounds, so a memory-order read must not be able to call this valid.
    let source = Array::from_shape_vec(IxDyn(&[2, 2]), vec![0.0_f32, 0.0, 9.0, 0.0]).unwrap();
    let transposed: Obs = source.reversed_axes();
    assert_eq!(transposed.shape(), &[2, 2]);
    assert!(
        !transposed.is_standard_layout(),
        "the fixture must be non-contiguous for this test to mean anything"
    );

    let issue = batched_space
        .check(&transposed)
        .issue()
        .cloned()
        .expect("a non-contiguous batch must not be accepted");
    assert!(
        matches!(issue, SpaceCheckIssue::Rejected),
        "a non-contiguous batch must be rejected as a whole, got {issue:?}"
    );
}

#[test]
fn batch_space_unbounded_like_delegates_to_the_single_space() {
    use gymnasium_core::space::BoxBounds;

    let bounded = BoxSpace::<f32>::new_identical_bounds(vec![3], -1.0, 1.0).unwrap();
    let batch = BatchSpace::new::<f32, Obs>(bounded, 4).unwrap();

    let unbounded = Space::<f32, Obs>::unbounded_like(&batch)
        .expect("a batch of float boxes has an unbounded counterpart");
    assert_eq!(Space::<f32, Obs>::shape(&unbounded), &[4, 3]);
    assert_eq!(unbounded.num_envs(), 4);
    assert_eq!(
        unbounded.single_space().bounds(),
        &BoxBounds::Identical((f32::NEG_INFINITY, f32::INFINITY))
    );
    let out_of_bounds = Array::from_shape_vec(IxDyn(&[4, 3]), vec![1_000.0_f32; 12]).unwrap();
    assert!(Space::<f32, Obs>::contains(&unbounded, &out_of_bounds));

    // A batch over a space without an unbounded counterpart has none either.
    let discrete_batch = BatchSpace::new::<usize, Act>(DiscreteSpace::new(2).unwrap(), 4).unwrap();
    assert!(Space::<usize, Act>::unbounded_like(&discrete_batch).is_none());
}
