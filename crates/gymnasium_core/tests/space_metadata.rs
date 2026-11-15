//! Regression tests for metadata and batchability reported by spaces.
#![cfg(feature = "ndarray")]

use gymnasium_core::space::{
    BoxSpace, DictSpace, DiscreteSpace, DynSpaceSampleUniform, SpaceBatchabilityIssue,
    SpaceSampleUniform, SpaceSemantics, TextSpace, TupleSpace,
};
use gymnasium_core::wrappers::clipping::ActionClipping;
use gymnasium_core::wrappers::normalize::NormalizeObservation;
use gymnasium_core::wrappers::vector::{VectorWrapper, WrappedVectorEnv};
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;
use gymnasium_core::wrappers::{WrappedEnv, Wrapper};
use gymnasium_core::{
    BatchSpace, Env, EnvConfig, GymnasiumError, GymnasiumResult, Info, ResetReturn, Space,
    StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
};
use ndarray::{Array, IxDyn};
use rand::rngs::StdRng;
use std::borrow::Cow;

type Tensor = Array<f32, IxDyn>;
type DynSpace = DynSpaceSampleUniform<f32, Tensor>;

fn tensor(shape: &[usize], values: Vec<f32>) -> Tensor {
    Tensor::from_shape_vec(IxDyn(shape), values).expect("valid test tensor")
}

fn bounded_space() -> BoxSpace<f32> {
    BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).expect("valid bounded space")
}

fn unbounded_semantics() -> SpaceSemantics<f32> {
    <BoxSpace<f32> as Space<f32, Tensor>>::semantics(
        &BoxSpace::new_identical_bounds(vec![1], f32::NEG_INFINITY, f32::INFINITY)
            .expect("valid unbounded space"),
    )
}

fn bounded_tuple_space() -> TupleSpace<f32, Tensor> {
    TupleSpace::new(vec![
        DynSpace::new(DynSpace::new(bounded_space())),
        DynSpace::new(bounded_space()),
    ])
    .expect("valid tuple space")
}

fn bounded_dict_space() -> DictSpace<f32, Tensor> {
    DictSpace::new(vec![
        (
            "z_position".to_string(),
            DynSpace::new(DynSpace::new(bounded_space())),
        ),
        ("a_velocity".to_string(), DynSpace::new(bounded_space())),
    ])
    .expect("valid dict space")
}

fn shape_only_dyn_space() -> DynSpace {
    DynSpace::new(ShapeOnlySpace { shape: vec![1] })
}

fn tuple_unbounded_semantics() -> SpaceSemantics<f32> {
    SpaceSemantics::Tuple {
        members: vec![unbounded_semantics(), unbounded_semantics()],
    }
}

fn dict_unbounded_semantics() -> SpaceSemantics<f32> {
    SpaceSemantics::Dict {
        entries: vec![
            ("z_position".to_string(), unbounded_semantics()),
            ("a_velocity".to_string(), unbounded_semantics()),
        ],
    }
}

#[derive(Clone)]
struct ShapeOnlySpace {
    shape: Vec<usize>,
}

impl Space<f32, Tensor> for ShapeOnlySpace {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &Tensor) -> bool {
        value.shape() == self.shape.as_slice()
    }
}

impl SpaceSampleUniform<f32, Tensor> for ShapeOnlySpace {
    fn sample(&self, _rng: &mut StdRng) -> GymnasiumResult<Tensor> {
        Tensor::from_shape_vec(IxDyn(&self.shape), vec![0.0; self.shape.iter().product()])
            .map_err(|err| GymnasiumError::SpaceError(err.to_string()))
    }
}

#[test]
fn composites_compare_child_shapes_before_shape_only_semantic_hooks() {
    for (left_shape, right_shape) in [
        (vec![2, 3], vec![1, 6]),
        (vec![0, 3], vec![0, 4]),
        (vec![1], vec![]),
    ] {
        for right_builtin in [false, true] {
            let make_member = |shape: Vec<usize>, builtin: bool| -> DynSpace {
                if builtin {
                    DynSpace::new(
                        BoxSpace::new_identical_bounds(shape, -1.0, 1.0)
                            .expect("identical bounds define a valid box space"),
                    )
                } else {
                    DynSpace::new(ShapeOnlySpace { shape })
                }
            };
            let left_member = make_member(left_shape.clone(), false);
            let right_member = make_member(right_shape.clone(), right_builtin);
            let equal_member = make_member(left_shape.clone(), right_builtin);
            let left =
                TupleSpace::new(vec![left_member.clone()]).expect("the tuple has one valid member");
            let right = TupleSpace::new(vec![right_member.clone()])
                .expect("the tuple has one valid member");
            assert_eq!(
                left.shape(),
                right.shape(),
                "the outer flattened size cannot reveal this mismatch"
            );
            assert!(left.compatibility(&right).is_incompatible());
            assert!(right.compatibility(&left).is_incompatible());
            assert!(
                left.compatibility(
                    &TupleSpace::new(vec![equal_member.clone()])
                        .expect("the tuple space accepts this distinct member"),
                )
                .is_compatible()
            );

            let left = DictSpace::new(vec![("value".into(), left_member)]).unwrap();
            let right = DictSpace::new(vec![("value".into(), right_member)]).unwrap();
            assert_eq!(left.shape(), right.shape());
            assert!(left.compatibility(&right).is_incompatible());
            assert!(right.compatibility(&left).is_incompatible());
            assert!(
                left.compatibility(&DictSpace::new(vec![("value".into(), equal_member)]).unwrap())
                    .is_compatible()
            );
        }
    }
}

#[test]
fn shape_only_children_compare_against_nested_composite_layouts() {
    let nested = DynSpace::new(
        DictSpace::new(vec![(
            "inner".into(),
            DynSpace::new(BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0).unwrap()),
        )])
        .unwrap(),
    );
    let right = TupleSpace::new(vec![nested]).unwrap();
    let wrong = TupleSpace::new(vec![DynSpace::new(ShapeOnlySpace { shape: vec![1, 6] })]).unwrap();
    let same = TupleSpace::new(vec![DynSpace::new(ShapeOnlySpace { shape: vec![6] })]).unwrap();
    assert_eq!(wrong.shape(), right.shape());
    assert!(wrong.compatibility(&right).is_incompatible());
    assert!(right.compatibility(&wrong).is_incompatible());
    assert!(same.compatibility(&right).is_compatible());
    assert!(right.compatibility(&same).is_compatible());
}

#[derive(Clone, Copy)]
struct MetadataConfig;

impl EnvConfig for MetadataConfig {}

struct MetadataEnv<O, A = BoxSpace<f32>> {
    action_space: A,
    observation_space: O,
}

impl<O> MetadataEnv<O> {
    fn new_fixture(observation_space: O) -> Self {
        Self {
            action_space: bounded_space(),
            observation_space,
        }
    }
}

impl<O, A> MetadataEnv<O, A> {
    fn with_spaces(action_space: A, observation_space: O) -> Self {
        Self {
            action_space,
            observation_space,
        }
    }
}

impl<O, A> Env for MetadataEnv<O, A>
where
    O: Space<f32, Tensor> + Clone,
    A: Space<f32, Tensor> + Clone,
{
    type DType = f32;
    type TensorLike = Tensor;
    type ActionDType = f32;
    type ActionTensorLike = Tensor;
    type Config = MetadataConfig;
    type ActionSpace = A;
    type ObservationSpace = O;
    type RewardType = f32;
    type InfoType = Info;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(_cfg: Self::Config) -> GymnasiumResult<Self>
    where
        Self: Sized,
    {
        Err(GymnasiumError::InvalidConfigError(
            "metadata fixture requires an explicit space".to_string(),
        ))
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> GymnasiumResult<StepReturn<Self>>
    where
        Self: Sized,
    {
        self.action_space.check(&action).into_result()?;
        Ok(StepReturn {
            observation: tensor(&[1], vec![0.0]),
            reward: 0.0,
            terminated: false,
            truncated: false,
            info: Info::new(),
        })
    }

    fn reset(&mut self) -> GymnasiumResult<ResetReturn<Self>>
    where
        Self: Sized,
    {
        Ok(ResetReturn {
            observation: tensor(&[1], vec![0.0]),
            info: Info::new(),
        })
    }
}

#[test]
fn dyn_float_box_forwards_unbounded_like_and_keeps_inner_space() {
    let bounded = bounded_space();
    let dynamic = DynSpace::new(bounded.clone());
    let outside = tensor(&[1], vec![100.0]);

    let bounded_semantics = <BoxSpace<f32> as Space<f32, Tensor>>::semantics(&bounded);
    assert_eq!(dynamic.semantics(), bounded_semantics);
    assert!(!dynamic.contains(&outside));

    let unbounded = dynamic
        .unbounded_like()
        .expect("dynamic float box has an unbounded counterpart");
    assert_eq!(unbounded.shape(), &[1]);
    assert_eq!(unbounded.semantics(), unbounded_semantics());
    assert!(unbounded.contains(&outside));
    assert!(unbounded.sample_seeded(0).is_err());
    assert_eq!(dynamic.semantics(), bounded_semantics);
}

#[test]
fn batch_dyn_forwards_unbounded_like_and_preserves_batch_shape() {
    let dynamic = DynSpace::new(bounded_space());
    let batch = BatchSpace::new::<f32, Tensor>(dynamic, 2).expect("valid batch space");
    let unbounded = batch
        .unbounded_like()
        .expect("batch of dynamic float boxes has an unbounded counterpart");

    assert_eq!(batch.shape(), &[2, 1]);
    assert_eq!(unbounded.shape(), &[2, 1]);
    assert_eq!(unbounded.single_space().semantics(), unbounded_semantics());
    let outside = tensor(&[2, 1], vec![100.0, -100.0]);
    assert!(!batch.contains(&outside));
    assert!(unbounded.contains(&outside));
    assert!(batch.compatibility(&unbounded).is_incompatible());
    assert!(unbounded.compatibility(&batch).is_incompatible());
}

fn batch_member(shape: Vec<usize>, high: f32, workers: usize) -> DynSpace {
    DynSpace::new(
        BatchSpace::new::<f32, Tensor>(
            DynSpace::new(
                BoxSpace::new_identical_bounds(shape, -1.0, high)
                    .expect("identical bounds define a valid box space"),
            ),
            workers,
        )
        .expect("the batch wraps a valid member space"),
    )
}

#[test]
fn batch_semantics_compare_domains_and_preserve_external_shape_fallback() {
    let left = batch_member(vec![1], 1.0, 2);
    let right = batch_member(vec![1], 2.0, 2);
    let equal = batch_member(vec![1], 1.0, 2);
    let outside = tensor(&[2, 1], vec![1.5, 0.0]);
    assert!(!left.contains(&outside));
    assert!(right.contains(&outside));
    assert!(left.compatibility(&right).is_incompatible());
    assert!(right.compatibility(&left).is_incompatible());
    assert_ne!(left.semantics(), right.semantics());
    assert!(left.compatibility(&equal).is_compatible());

    let external = ShapeOnlySpace { shape: vec![2, 1] };
    assert!(left.compatibility(&external).is_compatible());
    assert!(external.compatibility(&left).is_compatible());
    let external_child =
        BatchSpace::new::<f32, Tensor>(ShapeOnlySpace { shape: vec![1] }, 2).unwrap();
    assert!(left.compatibility(&external_child).is_compatible());
    assert!(external_child.compatibility(&left).is_compatible());
}

#[test]
fn nested_batches_and_composites_keep_child_domains_and_layouts() {
    for child_shape in [vec![2, 3], vec![0, 3]] {
        let left = batch_member(child_shape.clone(), 1.0, 2);
        let different = batch_member(child_shape, 2.0, 2);
        let left_nested = BatchSpace::new::<f32, Tensor>(left.clone(), 3).unwrap();
        let different_nested = BatchSpace::new::<f32, Tensor>(different.clone(), 3).unwrap();
        assert!(
            left_nested
                .compatibility(&different_nested)
                .is_incompatible()
        );
        assert!(
            different_nested
                .compatibility(&left_nested)
                .is_incompatible()
        );

        let left_tuple = TupleSpace::new(vec![left.clone()]).unwrap();
        let different_tuple = TupleSpace::new(vec![different.clone()]).unwrap();
        assert!(left_tuple.compatibility(&different_tuple).is_incompatible());
        assert!(different_tuple.compatibility(&left_tuple).is_incompatible());

        let left_dict = DictSpace::new(vec![("value".into(), left)]).unwrap();
        let different_dict = DictSpace::new(vec![("value".into(), different)]).unwrap();
        assert!(left_dict.compatibility(&different_dict).is_incompatible());
        assert!(different_dict.compatibility(&left_dict).is_incompatible());
    }

    for (left_shape, right_shape) in [(vec![2, 3], vec![1, 6]), (vec![0, 3], vec![0, 4])] {
        let left = TupleSpace::new(vec![batch_member(left_shape, 1.0, 2)]).unwrap();
        let right = TupleSpace::new(vec![batch_member(right_shape, 1.0, 2)]).unwrap();
        assert_eq!(left.shape(), right.shape());
        assert!(left.compatibility(&right).is_incompatible());
        assert!(right.compatibility(&left).is_incompatible());
    }
}

#[test]
fn batched_discrete_semantics_include_start_and_cardinality() {
    type Integers = Array<usize, IxDyn>;
    let left = BatchSpace::new::<usize, Integers>(DiscreteSpace::new_at(3, 4).unwrap(), 2).unwrap();
    for (n, start) in [(3, 5), (4, 4)] {
        let right = BatchSpace::new::<usize, Integers>(DiscreteSpace::new_at(n, start).unwrap(), 2)
            .unwrap();
        assert!(
            <BatchSpace<_> as Space<usize, Integers>>::compatibility(&left, &right)
                .is_incompatible()
        );
        assert!(
            <BatchSpace<_> as Space<usize, Integers>>::compatibility(&right, &left)
                .is_incompatible()
        );
    }
}

#[test]
fn sync_vector_rejects_different_batched_worker_domains() {
    let result = SyncVectorEnv::from_envs(
        vec![
            MetadataEnv::new_fixture(batch_member(vec![1], 1.0, 2)),
            MetadataEnv::new_fixture(batch_member(vec![1], 2.0, 2)),
        ],
        VectorAutoResetMode::Disabled,
    );
    let error = result
        .err()
        .expect("different child domains must reject construction");
    assert!(
        error
            .to_string()
            .contains("observation space is semantically incompatible")
    );
}

#[test]
fn batch_witness_size_does_not_scale_with_worker_count() {
    let child = BoxSpace::new_identical_bounds(vec![0], -1.0_f32, 1.0).unwrap();
    let child_witness = <BoxSpace<f32> as Space<f32, Tensor>>::semantics(&child);
    let batch = BatchSpace::new::<f32, Tensor>(child, usize::MAX).unwrap();
    assert_eq!(
        <BatchSpace<_> as Space<f32, Tensor>>::semantics(&batch),
        SpaceSemantics::Batch {
            shape: vec![usize::MAX, 0],
            single: Box::new(child_witness)
        }
    );
}

#[derive(Clone)]
struct FixedCapacitySpace {
    capacity: [usize; 1],
}

impl Space<f32, Tensor> for FixedCapacitySpace {
    fn shape(&self) -> &[usize] {
        &self.capacity
    }

    fn contains(&self, value: &Tensor) -> bool {
        value.shape() == [3]
    }

    fn fixed_tensor_shape(&self) -> Result<&[usize], SpaceBatchabilityIssue> {
        Ok(&[3])
    }
}

impl SpaceSampleUniform<f32, Tensor> for FixedCapacitySpace {
    fn sample(&self, _: &mut StdRng) -> GymnasiumResult<Tensor> {
        Ok(tensor(&[3], vec![0.0; 3]))
    }
}

#[test]
fn batch_witness_preserves_realized_layout_and_external_declared_capacity() {
    let batch = BatchSpace::new::<f32, Tensor>(FixedCapacitySpace { capacity: [6] }, 2).unwrap();
    let different =
        BatchSpace::new::<f32, Tensor>(FixedCapacitySpace { capacity: [9] }, 2).unwrap();
    assert_eq!(batch.shape(), &[2, 3]);
    assert_eq!(batch.shape(), different.shape());
    assert_eq!(
        batch.semantics(),
        SpaceSemantics::Batch {
            shape: vec![2, 3],
            single: Box::new(SpaceSemantics::Shape { shape: vec![6] }),
        }
    );
    assert!(batch.compatibility(&batch.clone()).is_compatible());
    assert!(batch.compatibility(&different).is_incompatible());
    assert!(different.compatibility(&batch).is_incompatible());
    let realized = batch.sample_seeded(13).unwrap();
    assert!(
        batch
            .single_space()
            .check_batched_values(&[0.0; 3])
            .is_valid()
    );
    assert!(
        batch
            .single_space()
            .check_batched_values(&[0.0; 2])
            .is_invalid()
    );
    assert!(batch.contains(&realized));

    let nested = TupleSpace::new(vec![DynSpace::new(batch)]).unwrap();
    let external =
        TupleSpace::new(vec![DynSpace::new(ShapeOnlySpace { shape: vec![2, 3] })]).unwrap();
    assert!(nested.compatibility(&external).is_compatible());
    assert!(external.compatibility(&nested).is_compatible());
}

#[test]
fn variable_space_direct_worker_checks_retain_capacity_behavior() {
    type Bytes = Array<u8, IxDyn>;
    let text = TextSpace::<u8>::new(4).unwrap();
    assert!(<TextSpace<u8> as Space<u8, Bytes>>::check_batched_values(&text, b"test").is_valid());
    assert!(<TextSpace<u8> as Space<u8, Bytes>>::check_batched_values(&text, b"bad").is_invalid());
    assert!(BatchSpace::new::<u8, Bytes>(text, 2).is_err());
}

#[test]
fn composite_unbounded_like_recurses_in_order_and_preserves_original_metadata() {
    let tuple = bounded_tuple_space();
    let original_tuple = tuple.semantics();
    let unbounded_tuple = tuple
        .unbounded_like()
        .expect("all tuple members have unbounded counterparts");
    assert_eq!(tuple.shape(), &[2]);
    assert_eq!(unbounded_tuple.shape(), &[2]);
    assert_eq!(unbounded_tuple.semantics(), tuple_unbounded_semantics());
    assert_eq!(tuple.semantics(), original_tuple);
    let outside = tensor(&[2], vec![100.0, -100.0]);
    assert!(!tuple.contains(&outside));
    assert!(unbounded_tuple.contains(&outside));

    let dict = bounded_dict_space();
    let original_dict = dict.semantics();
    let unbounded_dict = dict
        .unbounded_like()
        .expect("all dict members have unbounded counterparts");
    assert_eq!(dict.shape(), &[2]);
    assert_eq!(unbounded_dict.shape(), &[2]);
    assert_eq!(
        unbounded_dict.keys().collect::<Vec<_>>(),
        vec!["z_position", "a_velocity"]
    );
    assert_eq!(unbounded_dict.semantics(), dict_unbounded_semantics());
    assert_eq!(dict.semantics(), original_dict);
    assert!(!dict.contains(&outside));
    assert!(unbounded_dict.contains(&outside));

    let tuple_with_fallback =
        TupleSpace::new(vec![DynSpace::new(bounded_space()), shape_only_dyn_space()])
            .expect("valid tuple fallback space");
    let original_tuple_with_fallback = tuple_with_fallback.semantics();
    assert!(tuple_with_fallback.unbounded_like().is_none());
    assert_eq!(
        tuple_with_fallback.semantics(),
        original_tuple_with_fallback
    );

    let dict_with_fallback = DictSpace::new(vec![
        ("bounded".to_string(), DynSpace::new(bounded_space())),
        ("shape_only".to_string(), shape_only_dyn_space()),
    ])
    .expect("valid dict fallback space");
    let original_dict_with_fallback = dict_with_fallback.semantics();
    assert!(dict_with_fallback.unbounded_like().is_none());
    assert_eq!(dict_with_fallback.semantics(), original_dict_with_fallback);
}

#[test]
fn scalar_wrappers_publish_transformed_spaces_without_mutating_inner_metadata() {
    let env = MetadataEnv::new_fixture(bounded_space());
    let original_observation =
        <BoxSpace<f32> as Space<f32, Tensor>>::semantics(env.observation_space());
    let normalized = WrappedEnv::new(env)
        .with_wrapper(NormalizeObservation::<MetadataEnv<BoxSpace<f32>>>::new());
    assert_eq!(
        <BoxSpace<f32> as Space<f32, Tensor>>::semantics(normalized.inner().observation_space()),
        original_observation
    );
    assert_eq!(
        <BoxSpace<f32> as Space<f32, Tensor>>::semantics(normalized.observation_space()),
        unbounded_semantics()
    );
    assert!(
        normalized
            .observation_space()
            .contains(&tensor(&[1], vec![100.0]))
    );
    assert!(
        !normalized
            .inner()
            .observation_space()
            .contains(&tensor(&[1], vec![100.0]))
    );

    let env = MetadataEnv::new_fixture(bounded_space());
    let original_action = <BoxSpace<f32> as Space<f32, Tensor>>::semantics(env.action_space());
    let clipped = WrappedEnv::new(env).with_wrapper(ActionClipping::new(-0.5_f32, 0.5));
    assert_eq!(
        <BoxSpace<f32> as Space<f32, Tensor>>::semantics(clipped.inner().action_space()),
        original_action
    );
    assert_eq!(
        <BoxSpace<f32> as Space<f32, Tensor>>::semantics(clipped.action_space()),
        unbounded_semantics()
    );
    assert!(clipped.action_space().contains(&tensor(&[1], vec![100.0])));
    assert!(
        !clipped
            .inner()
            .action_space()
            .contains(&tensor(&[1], vec![100.0]))
    );
}

#[test]
fn scalar_normalization_leaves_spaces_without_unbounded_counterparts_unchanged() {
    let shape_only = ShapeOnlySpace { shape: vec![1] };
    let env = MetadataEnv::new_fixture(shape_only.clone());
    let wrapped = WrappedEnv::new(env)
        .with_wrapper(NormalizeObservation::<MetadataEnv<ShapeOnlySpace>>::new());

    assert_eq!(wrapped.observation_space().shape(), &[1]);
    assert_eq!(
        wrapped.observation_space().semantics(),
        <ShapeOnlySpace as Space<f32, Tensor>>::semantics(&shape_only)
    );
}

#[test]
fn scalar_normalization_publishes_recursive_tuple_and_dict_spaces() {
    let tuple = bounded_tuple_space();
    let original_tuple = tuple.semantics();
    let normalized = WrappedEnv::new(MetadataEnv::new_fixture(tuple))
        .with_wrapper(NormalizeObservation::<MetadataEnv<TupleSpace<f32, Tensor>>>::new());
    assert_eq!(
        normalized.inner().observation_space().semantics(),
        original_tuple
    );
    assert_eq!(
        normalized.observation_space().semantics(),
        tuple_unbounded_semantics()
    );
    assert!(
        normalized
            .observation_space()
            .contains(&tensor(&[2], vec![100.0, -100.0]))
    );
    assert!(
        !normalized
            .inner()
            .observation_space()
            .contains(&tensor(&[2], vec![100.0, -100.0]))
    );

    let dict = bounded_dict_space();
    let original_dict = dict.semantics();
    let normalized = WrappedEnv::new(MetadataEnv::new_fixture(dict))
        .with_wrapper(NormalizeObservation::<MetadataEnv<DictSpace<f32, Tensor>>>::new());
    assert_eq!(
        normalized.inner().observation_space().semantics(),
        original_dict
    );
    assert_eq!(
        normalized.observation_space().semantics(),
        dict_unbounded_semantics()
    );
    assert!(
        normalized
            .observation_space()
            .contains(&tensor(&[2], vec![100.0, -100.0]))
    );
    assert!(
        !normalized
            .inner()
            .observation_space()
            .contains(&tensor(&[2], vec![100.0, -100.0]))
    );

    let fallback = TupleSpace::new(vec![DynSpace::new(bounded_space()), shape_only_dyn_space()])
        .expect("valid tuple fallback space");
    let original_fallback = fallback.semantics();
    let normalized = WrappedEnv::new(MetadataEnv::new_fixture(fallback))
        .with_wrapper(NormalizeObservation::<MetadataEnv<TupleSpace<f32, Tensor>>>::new());
    assert_eq!(
        normalized.observation_space().semantics(),
        original_fallback
    );
}

#[test]
fn vector_normalization_publishes_dyn_and_batched_unbounded_spaces() {
    let bounded = bounded_space();
    let bounded_semantics = <BoxSpace<f32> as Space<f32, Tensor>>::semantics(&bounded);
    let worker_space = DynSpace::new(bounded);
    let envs = vec![
        MetadataEnv::new_fixture(worker_space.clone()),
        MetadataEnv::new_fixture(worker_space),
    ];
    let vector =
        SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled).expect("valid vector env");
    let wrapped = WrappedVectorEnv::new(
        vector,
        VectorNormalizeObservation::<SyncVectorEnv<MetadataEnv<DynSpace>>>::new(),
    );

    assert_eq!(
        wrapped.env.observation_space().semantics(),
        bounded_semantics
    );
    assert_eq!(
        wrapped.observation_space().semantics(),
        unbounded_semantics()
    );
    assert_eq!(wrapped.env.batched_observation_space().shape(), &[2, 1]);
    assert_eq!(wrapped.batched_observation_space().shape(), &[2, 1]);
    assert_eq!(
        wrapped
            .batched_observation_space()
            .single_space()
            .semantics(),
        unbounded_semantics()
    );
    assert!(
        wrapped
            .batched_observation_space()
            .contains(&tensor(&[2, 1], vec![100.0, -100.0]))
    );
}

#[test]
fn vector_normalization_publishes_recursive_tuple_and_dict_spaces() {
    let tuple = bounded_tuple_space();
    let original_tuple = tuple.semantics();
    let envs = vec![
        MetadataEnv::new_fixture(tuple.clone()),
        MetadataEnv::new_fixture(tuple),
    ];
    let vector =
        SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled).expect("valid tuple vector");
    let wrapped = WrappedVectorEnv::new(
        vector,
        VectorNormalizeObservation::<SyncVectorEnv<MetadataEnv<TupleSpace<f32, Tensor>>>>::new(),
    );
    assert_eq!(wrapped.env.observation_space().semantics(), original_tuple);
    assert_eq!(
        wrapped.observation_space().semantics(),
        tuple_unbounded_semantics()
    );
    assert_eq!(
        wrapped
            .env
            .batched_observation_space()
            .single_space()
            .semantics(),
        original_tuple
    );
    assert_eq!(
        wrapped
            .batched_observation_space()
            .single_space()
            .semantics(),
        tuple_unbounded_semantics()
    );
    assert!(
        wrapped
            .batched_observation_space()
            .contains(&tensor(&[2, 2], vec![100.0, -100.0, 100.0, -100.0]))
    );

    let dict = bounded_dict_space();
    let original_dict = dict.semantics();
    let envs = vec![
        MetadataEnv::new_fixture(dict.clone()),
        MetadataEnv::new_fixture(dict),
    ];
    let vector =
        SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled).expect("valid dict vector");
    let wrapped = WrappedVectorEnv::new(
        vector,
        VectorNormalizeObservation::<SyncVectorEnv<MetadataEnv<DictSpace<f32, Tensor>>>>::new(),
    );
    assert_eq!(wrapped.env.observation_space().semantics(), original_dict);
    assert_eq!(
        wrapped.observation_space().semantics(),
        dict_unbounded_semantics()
    );
    assert_eq!(
        wrapped
            .batched_observation_space()
            .single_space()
            .semantics(),
        dict_unbounded_semantics()
    );
    assert_eq!(wrapped.batched_observation_space().shape(), &[2, 2]);
    assert!(
        wrapped
            .batched_observation_space()
            .contains(&tensor(&[2, 2], vec![100.0, -100.0, 100.0, -100.0]))
    );

    let fallback = DictSpace::new(vec![
        ("bounded".to_string(), DynSpace::new(bounded_space())),
        ("shape_only".to_string(), shape_only_dyn_space()),
    ])
    .expect("valid dict fallback space");
    let original_fallback = fallback.semantics();
    let envs = vec![
        MetadataEnv::new_fixture(fallback.clone()),
        MetadataEnv::new_fixture(fallback),
    ];
    let vector = SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled)
        .expect("valid fallback vector");
    let wrapped = WrappedVectorEnv::new(
        vector,
        VectorNormalizeObservation::<SyncVectorEnv<MetadataEnv<DictSpace<f32, Tensor>>>>::new(),
    );
    assert_eq!(wrapped.observation_space().semantics(), original_fallback);
    assert_eq!(
        wrapped
            .batched_observation_space()
            .single_space()
            .semantics(),
        original_fallback
    );
}

#[test]
fn cow_hooks_preserve_borrowed_spaces_on_none_fallback() {
    let shape_only = ShapeOnlySpace { shape: vec![1] };
    let env = MetadataEnv::new_fixture(shape_only);
    let normalizer = NormalizeObservation::<MetadataEnv<ShapeOnlySpace>>::new();
    let normalized =
        <NormalizeObservation<MetadataEnv<ShapeOnlySpace>> as Wrapper<
            MetadataEnv<ShapeOnlySpace>,
        >>::observation_space(&normalizer, &env, Cow::Borrowed(env.observation_space()));
    assert!(matches!(normalized, Cow::Borrowed(_)));

    let shape_only = ShapeOnlySpace { shape: vec![1] };
    let env = MetadataEnv::with_spaces(shape_only.clone(), shape_only);
    let clipper = ActionClipping::new(-0.5_f32, 0.5);
    let action = env.action_space();
    let clipped =
        <ActionClipping<f32> as Wrapper<MetadataEnv<ShapeOnlySpace, ShapeOnlySpace>>>::action_space(
            &clipper,
            &env,
            Cow::Borrowed(action),
        );
    assert!(matches!(clipped, Cow::Borrowed(_)));
}

#[test]
fn vector_wrapper_hook_receives_dyn_space_and_rebuilds_the_batched_counterpart() {
    let worker_space = DynSpace::new(bounded_space());
    let envs = vec![
        MetadataEnv::new_fixture(worker_space.clone()),
        MetadataEnv::new_fixture(worker_space),
    ];
    let vector =
        SyncVectorEnv::from_envs(envs, VectorAutoResetMode::Disabled).expect("valid vector env");
    let wrapper = VectorNormalizeObservation::<SyncVectorEnv<MetadataEnv<DynSpace>>>::new();

    let per_worker = wrapper.observation_space(&vector, Cow::Borrowed(vector.observation_space()));
    let batched = wrapper
        .batched_observation_space(&vector, Cow::Borrowed(vector.batched_observation_space()));
    assert_eq!(per_worker.semantics(), unbounded_semantics());
    assert_eq!(batched.shape(), &[2, 1]);
    assert_eq!(batched.single_space().semantics(), unbounded_semantics());
}
