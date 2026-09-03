#![cfg(feature = "ndarray")]

use gymnasium_core::{
    space::{
        BoxSpace, DictSpace, DynSpaceSampleUniform, SpaceSampleUniform, SpaceSemantics, TupleSpace,
    },
    wrappers::{
        clipping::ActionClipping,
        normalize::NormalizeObservation,
        vector::{VectorWrapper, WrappedVectorEnv},
        vector_normalize::VectorNormalizeObservation,
        WrappedEnv, Wrapper,
    },
    BatchSpace, Env, EnvConfig, GymnasiumError, GymnasiumResult, Info, ResetReturn, Space,
    StepReturn, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
};
use ndarray::{Array, IxDyn};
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
    fn sample(&self, _rng: &mut rand::rngs::StdRng) -> GymnasiumResult<Tensor> {
        Tensor::from_shape_vec(IxDyn(&self.shape), vec![0.0; self.shape.iter().product()])
            .map_err(|err| GymnasiumError::SpaceError(err.to_string()))
    }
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
    assert!(normalized
        .observation_space()
        .contains(&tensor(&[1], vec![100.0])));
    assert!(!normalized
        .inner()
        .observation_space()
        .contains(&tensor(&[1], vec![100.0])));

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
    assert!(!clipped
        .inner()
        .action_space()
        .contains(&tensor(&[1], vec![100.0])));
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
    assert!(normalized
        .observation_space()
        .contains(&tensor(&[2], vec![100.0, -100.0])));
    assert!(!normalized
        .inner()
        .observation_space()
        .contains(&tensor(&[2], vec![100.0, -100.0])));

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
    assert!(normalized
        .observation_space()
        .contains(&tensor(&[2], vec![100.0, -100.0])));
    assert!(!normalized
        .inner()
        .observation_space()
        .contains(&tensor(&[2], vec![100.0, -100.0])));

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
    assert!(wrapped
        .batched_observation_space()
        .contains(&tensor(&[2, 1], vec![100.0, -100.0])));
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
    assert!(wrapped
        .batched_observation_space()
        .contains(&tensor(&[2, 2], vec![100.0, -100.0, 100.0, -100.0])));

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
    assert!(wrapped
        .batched_observation_space()
        .contains(&tensor(&[2, 2], vec![100.0, -100.0, 100.0, -100.0])));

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
    let env = MetadataEnv::new_fixture(shape_only.clone());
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
