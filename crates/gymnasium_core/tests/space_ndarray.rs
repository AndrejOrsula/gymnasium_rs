//! Regression tests for space behavior over ndarray tensor values.
#![cfg(feature = "ndarray")]

use gymnasium_core::space::{
    AlphanumericSpace, BoxBounds, BoxSpace, DictSpace, DiscreteSpace, DynSpaceSampleUniform,
    MultiBinarySpace, MultiDiscreteSpace, SpaceBatchabilityIssue, SpaceCheckIssue,
    SpaceCompatibility, SpaceSampleUniform, SpaceSemantics, TextAlphabet, TextSpace, TupleSpace,
};
use gymnasium_core::{DType, GymnasiumError, GymnasiumResult, Space, TensorLike};
use rand::SeedableRng;
use rand::distr::Uniform;
use rand::rngs::StdRng;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
type ArrayChar = ndarray::Array<char, ndarray::IxDyn>;
type ArrayU8 = ndarray::Array<u8, ndarray::IxDyn>;
type ArrayUsize = ndarray::Array<usize, ndarray::IxDyn>;

fn array_f32(shape: &[usize], data: Vec<f32>) -> ArrayF32 {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(shape), data).expect("valid f32 test array")
}

fn array_u8(shape: &[usize], data: Vec<u8>) -> ArrayU8 {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(shape), data).expect("valid u8 test array")
}

fn array_usize(shape: &[usize], data: Vec<usize>) -> ArrayUsize {
    ndarray::Array::from_shape_vec(ndarray::IxDyn(shape), data).expect("valid usize test array")
}

#[derive(Clone)]
struct TrailingTensor<V = f32> {
    shape: Vec<usize>,
    values: Vec<V>,
}

impl<V> TrailingTensor<V> {
    fn new(shape: Vec<usize>, values: Vec<V>) -> Self {
        Self { shape, values }
    }
}

impl<V: DType> TensorLike<V> for TrailingTensor<V> {
    fn shape(&self) -> Cow<'_, [usize]> {
        Cow::Borrowed(&self.shape)
    }

    fn from_shape_vec(shape: &[usize], data: Vec<V>) -> GymnasiumResult<Self> {
        Ok(Self::new(shape.to_vec(), data))
    }

    fn is_contiguous(&self) -> bool {
        true
    }

    fn ensure_contiguous(&mut self) -> GymnasiumResult<()> {
        Ok(())
    }

    fn to_vec(&self) -> GymnasiumResult<Vec<V>> {
        Ok(self.values.clone())
    }
}

#[test]
fn text_space_requires_declared_extent_to_match_exported_characters() {
    let space = TextSpace::<u8>::new(5).expect("the requested text extent is valid");
    for (extent, values) in [
        (0, b"abc".to_vec()),
        (1, b"abc".to_vec()),
        (4, b"abc".to_vec()),
        (3, Vec::new()),
    ] {
        let count = values.len();
        let tensor = TrailingTensor::new(vec![extent], values);
        assert_eq!(
            space.check(&tensor).issue(),
            Some(&SpaceCheckIssue::WrongElementCount {
                expected: extent,
                actual: count
            })
        );
    }
    let valid = TrailingTensor::new(vec![3], b"abc".to_vec());
    assert!(space.check(&valid).is_valid());
    let empty = TrailingTensor::<u8>::new(vec![0], Vec::new());
    assert!(matches!(
        space.check(&empty).issue(),
        Some(SpaceCheckIssue::WrongLength { actual: 0, .. })
    ));
}

#[derive(Clone)]
struct DefaultSpace {
    shape: Vec<usize>,
}

impl Space<f32, ArrayF32> for DefaultSpace {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn contains(&self, value: &ArrayF32) -> bool {
        value.shape() == self.shape.as_slice()
    }
}

#[derive(Clone)]
struct TogglingShapeSpace {
    overflow: Arc<AtomicBool>,
    sample_calls: Arc<AtomicUsize>,
}

impl Space<f32, ArrayF32> for TogglingShapeSpace {
    fn shape(&self) -> &[usize] {
        if self.overflow.load(Ordering::SeqCst) {
            &[usize::MAX, 2]
        } else {
            &[1]
        }
    }

    fn contains(&self, value: &ArrayF32) -> bool {
        value.shape() == self.shape()
    }
}

impl SpaceSampleUniform<f32, ArrayF32> for TogglingShapeSpace {
    fn sample(&self, _rng: &mut StdRng) -> GymnasiumResult<ArrayF32> {
        self.sample_calls.fetch_add(1, Ordering::SeqCst);
        Ok(array_f32(&[1], vec![0.0]))
    }
}

#[derive(Clone)]
struct RepackedShapeSpace {
    repacked: Arc<AtomicBool>,
    sample_calls: Arc<AtomicUsize>,
}

impl Space<f32, ArrayF32> for RepackedShapeSpace {
    fn shape(&self) -> &[usize] {
        if self.repacked.load(Ordering::SeqCst) {
            &[1, 6]
        } else {
            &[2, 3]
        }
    }

    fn contains(&self, value: &ArrayF32) -> bool {
        value.shape() == self.shape()
    }
}

impl SpaceSampleUniform<f32, ArrayF32> for RepackedShapeSpace {
    fn sample(&self, _rng: &mut StdRng) -> GymnasiumResult<ArrayF32> {
        self.sample_calls.fetch_add(1, Ordering::SeqCst);
        Ok(array_f32(&[2, 3], vec![0.0; 6]))
    }
}

fn semantics_of<A, T, S>(space: &S) -> SpaceSemantics<A>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    space.semantics()
}

fn compatibility_of<A, T, S, U>(left: &S, right: &U) -> SpaceCompatibility<A>
where
    A: DType + PartialEq,
    T: TensorLike<A>,
    S: Space<A, T>,
    U: Space<A, T>,
{
    left.compatibility(right)
}

fn fixed_tensor_shape_of<A, T, S>(space: &S) -> Result<&[usize], SpaceBatchabilityIssue>
where
    A: DType,
    T: TensorLike<A>,
    S: Space<A, T>,
{
    space.fixed_tensor_shape()
}

#[test]
fn space_interface_defaults_preserve_external_implementations() {
    let left = DefaultSpace { shape: vec![2, 0] };
    let right = DefaultSpace { shape: vec![2, 0] };

    assert_eq!(
        semantics_of::<f32, ArrayF32, _>(&left),
        SpaceSemantics::Shape { shape: vec![2, 0] }
    );
    assert!(compatibility_of::<f32, ArrayF32, _, _>(&left, &right).is_compatible());
    assert_eq!(
        fixed_tensor_shape_of::<f32, ArrayF32, _>(&left)
            .expect("the test space has a fixed tensor shape"),
        &[2, 0]
    );
}

#[test]
fn space_interface_reports_typed_semantic_mismatches() {
    let box_left = BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0)
        .expect("identical bounds define a valid box space");
    let box_right = BoxSpace::new_identical_bounds(vec![2], -2.0, 1.0)
        .expect("the right-hand box bounds define a valid space");
    assert!(matches!(
        compatibility_of::<f32, ArrayF32, _, _>(&box_left, &box_right),
        SpaceCompatibility::Incompatible { .. }
    ));

    let discrete_left = DiscreteSpace::new_at(3, 4).unwrap();
    let discrete_right = DiscreteSpace::new_at(4, 4).unwrap();
    assert!(
        compatibility_of::<usize, ArrayUsize, _, _>(&discrete_left, &discrete_right)
            .is_incompatible()
    );

    let multi_binary_flat = MultiBinarySpace::flat(4).unwrap();
    let multi_binary_matrix = MultiBinarySpace::new(vec![2, 2]).unwrap();
    assert_eq!(
        semantics_of::<u8, ArrayU8, _>(&multi_binary_flat),
        SpaceSemantics::MultiBinary {
            count: 4,
            shape: vec![4],
        }
    );
    assert!(
        compatibility_of::<u8, ArrayU8, _, _>(&multi_binary_flat, &multi_binary_matrix)
            .is_incompatible()
    );

    let multi_discrete_left =
        MultiDiscreteSpace::new_at_with_shape(vec![2], vec![3_usize, 2], vec![1, 5]).unwrap();
    let multi_discrete_right =
        MultiDiscreteSpace::new_at_with_shape(vec![2], vec![3_usize, 2], vec![1, 6]).unwrap();
    assert!(
        compatibility_of::<usize, ArrayUsize, _, _>(&multi_discrete_left, &multi_discrete_right)
            .is_incompatible()
    );

    let text_left = TextSpace::<u8>::new_at(2, 3).unwrap();
    let text_right = TextSpace::<u8>::new_at(1, 4).unwrap();
    assert_eq!(
        semantics_of::<u8, ArrayU8, _>(&text_left),
        SpaceSemantics::Text {
            min_len: 2,
            max_len: 4,
            alphabet: TextAlphabet::AsciiAlphanumeric,
        }
    );
    assert!(compatibility_of::<u8, ArrayU8, _, _>(&text_left, &text_right).is_incompatible());
}

#[test]
fn borrowed_tuple_space_iteration_matches_iter_order_and_keeps_space_usable() {
    let space = TupleSpace::<usize, ArrayUsize>::new(vec![
        DynSpaceSampleUniform::new(
            DiscreteSpace::new_at(2, 1).expect("the first discrete member is valid"),
        ),
        DynSpaceSampleUniform::new(
            DiscreteSpace::new_at(3, 7).expect("the second discrete member is valid"),
        ),
    ])
    .expect("the tuple members have valid fixed shapes");

    let via_iter = space.iter().collect::<Vec<_>>();
    let via_into_iter = (&space).into_iter().collect::<Vec<_>>();
    assert_eq!(via_into_iter.len(), space.len());
    assert_eq!(via_into_iter.len(), via_iter.len());
    assert_ne!(via_iter[0].semantics(), via_iter[1].semantics());
    assert!(
        via_into_iter
            .iter()
            .zip(&via_iter)
            .all(|(from_into_iter, from_iter)| ptr::eq(*from_into_iter, *from_iter))
    );
    drop(via_into_iter);
    drop(via_iter);

    assert_eq!(space.iter().count(), space.len());
    assert!(space.get(0).is_some());
}

#[test]
fn composite_space_interface_preserves_nested_semantics() {
    let left = TupleSpace::<f32, ArrayF32>::new(vec![DynSpaceSampleUniform::new(
        BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap(),
    )])
    .unwrap();
    let right = TupleSpace::<f32, ArrayF32>::new(vec![DynSpaceSampleUniform::new(
        BoxSpace::new_identical_bounds(vec![1], -2.0, 1.0).unwrap(),
    )])
    .unwrap();

    assert!(compatibility_of::<f32, ArrayF32, _, _>(&left, &right).is_incompatible());

    let left = DictSpace::<f32, ArrayF32>::new(vec![(
        "position".to_string(),
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![1], -1.0, 1.0).unwrap()),
    )])
    .unwrap();
    let right = DictSpace::<f32, ArrayF32>::new(vec![(
        "position".to_string(),
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![1], -2.0, 1.0).unwrap()),
    )])
    .unwrap();
    assert!(compatibility_of::<f32, ArrayF32, _, _>(&left, &right).is_incompatible());
}

#[test]
fn fixed_tensor_batchability_is_explicit_and_preserves_empty_box_shapes() {
    let empty_box = BoxSpace::new_identical_bounds(vec![0, 3], -1.0, 1.0).unwrap();
    assert_eq!(
        fixed_tensor_shape_of::<f32, ArrayF32, _>(&empty_box).unwrap(),
        &[0, 3]
    );

    let text = TextSpace::<u8>::new_at(2, 3).unwrap();
    assert_eq!(
        fixed_tensor_shape_of::<u8, ArrayU8, _>(&text).unwrap_err(),
        SpaceBatchabilityIssue::VariableLengthText {
            min_len: 2,
            max_len: 4,
            alphabet: TextAlphabet::AsciiAlphanumeric,
        }
    );

    let tuple = TupleSpace::<u8, ArrayU8>::new(vec![DynSpaceSampleUniform::new(
        TextSpace::<u8>::new(3).unwrap(),
    )])
    .unwrap();
    assert_eq!(
        fixed_tensor_shape_of::<u8, ArrayU8, _>(&tuple).unwrap_err(),
        SpaceBatchabilityIssue::Nested {
            path: "[0]".to_string(),
            issue: Box::new(SpaceBatchabilityIssue::VariableLengthText {
                min_len: 1,
                max_len: 3,
                alphabet: TextAlphabet::AsciiAlphanumeric,
            }),
        }
    );
}

#[test]
fn composite_spaces_refuse_to_sample_variable_length_members_on_every_draw() {
    let tuple = TupleSpace::<u8, ArrayU8>::new(vec![DynSpaceSampleUniform::new(
        TextSpace::<u8>::new(3).unwrap(),
    )])
    .unwrap();
    let dict = DictSpace::<u8, ArrayU8>::new(vec![(
        "text".to_string(),
        DynSpaceSampleUniform::new(TextSpace::<u8>::new(3).unwrap()),
    )])
    .unwrap();

    // A draw that happens to reach the capacity must not succeed either: the
    // outcome may not depend on the seed.
    for seed in 0..32 {
        let mut rng = StdRng::seed_from_u64(seed);
        let error = SpaceSampleUniform::<u8, ArrayU8>::sample(&tuple, &mut rng).unwrap_err();
        assert!(
            error.to_string().contains("member 0 cannot be sampled"),
            "{error}"
        );
        let error = SpaceSampleUniform::<u8, ArrayU8>::sample(&dict, &mut rng).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("member \"text\" cannot be sampled"),
            "{error}"
        );
    }
}

#[test]
fn box_space_uses_shape_product_for_independent_bounds() {
    let bounds = vec![(0.0, 1.0); 6];
    let space = BoxSpace::new(vec![2, 3], BoxBounds::Independent(bounds)).unwrap();

    assert_eq!(space.shape(), &[2, 3]);
    assert!(space.contains(&array_f32(&[2, 3], vec![0.0, 0.2, 0.4, 0.6, 0.8, 0.99],)));
    assert!(!space.contains(&array_f32(&[2, 3], vec![0.0, 0.2, 0.4, 0.6, 0.8, 1.5],)));
}

#[test]
fn box_space_rejects_independent_bounds_with_wrong_element_count() {
    let err = BoxSpace::new(vec![2, 3], BoxBounds::Independent(vec![(0.0, 1.0); 5]))
        .expect_err("bounds length must match shape product");

    assert!(err.to_string().contains('6'));
}

#[test]
fn box_space_sampling_preserves_multidimensional_shape() {
    let space = BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0)
        .expect("identical bounds define a valid box space");
    let mut rng = StdRng::seed_from_u64(7);
    let sample: ArrayF32 = space
        .sample(&mut rng)
        .expect("the box space can sample within its bounds");

    assert_eq!(sample.shape(), &[2, 3]);
    assert!(space.contains(&sample));
}

#[test]
fn box_space_with_infinite_bounds_checks_but_does_not_sample() {
    let space = BoxSpace::new_identical_bounds(vec![2], f32::NEG_INFINITY, f32::INFINITY).unwrap();

    assert!(space.contains(&array_f32(&[2], vec![-1.0, 1.0])));

    let mut rng = StdRng::seed_from_u64(7);
    let sample = <BoxSpace<f32> as SpaceSampleUniform<f32, ArrayF32>>::sample(&space, &mut rng);

    assert!(
        sample
            .unwrap_err()
            .to_string()
            .contains("cannot be sampled")
    );
}

#[test]
fn box_space_contains_returns_false_for_wrong_shape() {
    let space = BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0).unwrap();

    assert!(!space.contains(&array_f32(&[5], vec![0.0; 5])));
    assert!(!space.contains(&array_f32(&[6], vec![0.0; 6])));
}

#[test]
fn box_space_check_reports_shape_layout_and_bounds() {
    let space = BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0).unwrap();

    assert_eq!(
        space.check(&array_f32(&[6], vec![0.0; 6])).issue(),
        Some(&SpaceCheckIssue::WrongShape {
            expected: vec![2, 3],
            actual: vec![6],
        })
    );

    let non_contiguous = ndarray::Array::from_shape_vec((3, 2), vec![0.0; 6])
        .unwrap()
        .reversed_axes()
        .into_dyn();
    assert_eq!(
        space.check(&non_contiguous).issue(),
        Some(&SpaceCheckIssue::NonContiguous)
    );

    assert_eq!(
        space
            .check(&array_f32(&[2, 3], vec![0.0, 0.0, 0.0, 0.0, 1.25, 0.0]))
            .issue(),
        Some(&SpaceCheckIssue::OutOfBounds { index: 4 })
    );
}

#[test]
fn box_space_contains_rejects_nan_value() {
    let space = BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap();
    assert!(!space.contains(&array_f32(&[2], vec![0.0, f32::NAN])));

    let space = BoxSpace::new(vec![2], BoxBounds::Independent(vec![(-1.0, 1.0); 2])).unwrap();
    assert!(!space.contains(&array_f32(&[2], vec![0.0, f32::NAN])));
}

#[test]
fn box_space_validate_rejects_nan_bounds() {
    assert!(BoxSpace::new_identical_bounds(vec![1], f32::NAN, 1.0).is_err());
    assert!(BoxSpace::new_identical_bounds(vec![1], -1.0, f32::NAN).is_err());
    assert!(BoxSpace::new(vec![1], BoxBounds::Independent(vec![(f32::NAN, 1.0)])).is_err());
}

#[test]
fn box_space_validate_accepts_equal_bounds_but_rejects_low_greater_than_high() {
    let space = BoxSpace::new_identical_bounds(vec![1], 1.0, 1.0).unwrap();
    assert!(space.contains(&array_f32(&[1], vec![1.0])));
    assert!(!space.contains(&array_f32(&[1], vec![1.1])));

    BoxSpace::new(vec![1], BoxBounds::Independent(vec![(2.0, 2.0)])).unwrap();
    assert!(BoxSpace::new_identical_bounds(vec![1], 2.0, 1.0).is_err());
    assert!(BoxSpace::new(vec![1], BoxBounds::Independent(vec![(2.0, 1.0)])).is_err());
}

#[test]
fn box_space_sample_seeded_is_repeatable() {
    let space = BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0).unwrap();
    let first: ArrayF32 = space.sample_seeded(11).unwrap();
    let second: ArrayF32 = space.sample_seeded(11).unwrap();

    assert_eq!(
        first.as_slice_memory_order(),
        second.as_slice_memory_order()
    );
    assert!(space.contains(&first));
}

#[test]
fn discrete_space_contains_requires_single_scalar() {
    let space = DiscreteSpace::new_at(2, 4).unwrap();

    assert!(space.contains(&array_usize(&[1], vec![2])));
    assert!(space.contains(&array_usize(&[1], vec![5])));
    assert!(!space.contains(&array_usize(&[1], vec![1])));
    assert!(!space.contains(&array_usize(&[1], vec![6])));
    assert!(!space.contains(&array_usize(&[2], vec![2, 3])));
    assert!(!space.contains(&array_usize(&[0], vec![])));
}

#[test]
fn discrete_space_check_reports_shape_and_range() {
    let space = DiscreteSpace::new_at(2, 4).unwrap();

    assert_eq!(
        space.check(&array_usize(&[2], vec![2, 3])).issue(),
        Some(&SpaceCheckIssue::WrongShape {
            expected: vec![1],
            actual: vec![2],
        })
    );
    assert_eq!(
        space.check(&array_usize(&[1], vec![6])).issue(),
        Some(&SpaceCheckIssue::OutOfBounds { index: 0 })
    );
}

#[test]
fn multi_binary_space_checks_shape_values_and_sampling() {
    let space = MultiBinarySpace::new(vec![2, 2]).unwrap();

    assert_eq!(space.shape(), &[2, 2]);
    assert!(space.contains(&array_u8(&[2, 2], vec![0, 1, 1, 0])));
    assert!(!space.contains(&array_u8(&[4], vec![0, 1, 1, 0])));
    assert_eq!(
        space.check(&array_u8(&[2, 2], vec![0, 1, 2, 0])).issue(),
        Some(&SpaceCheckIssue::InvalidValue { index: 2 })
    );

    let mut rng = StdRng::seed_from_u64(17);
    let sample: ArrayU8 = space.sample(&mut rng).unwrap();

    assert_eq!(sample.shape(), &[2, 2]);
    assert!(space.contains(&sample));
}

#[test]
fn multi_discrete_space_checks_shape_bounds_and_sampling() {
    let space =
        MultiDiscreteSpace::new_at_with_shape(vec![2], vec![3_usize, 2], vec![1, 5]).unwrap();

    assert_eq!(space.shape(), &[2]);
    assert_eq!(space.nvec(), &[3, 2]);
    assert_eq!(space.start(), &[1, 5]);
    assert_eq!(space.end(), &[4, 7]);
    assert!(space.contains(&array_usize(&[2], vec![1, 5])));
    assert!(space.contains(&array_usize(&[2], vec![3, 6])));
    assert!(!space.contains(&array_usize(&[2], vec![4, 6])));
    assert_eq!(
        space.check(&array_usize(&[2], vec![3, 7])).issue(),
        Some(&SpaceCheckIssue::OutOfBounds { index: 1 })
    );
    assert_eq!(
        space.check(&array_usize(&[1, 2], vec![1, 5])).issue(),
        Some(&SpaceCheckIssue::WrongShape {
            expected: vec![2],
            actual: vec![1, 2],
        })
    );

    let mut rng = StdRng::seed_from_u64(23);
    let sample: ArrayUsize = space.sample(&mut rng).unwrap();

    assert_eq!(sample.shape(), &[2]);
    assert!(space.contains(&sample));
}

#[test]
fn multi_discrete_space_validates_construction() {
    assert!(MultiDiscreteSpace::<usize>::new(vec![]).is_err());
    assert!(MultiDiscreteSpace::new_at(vec![0_usize], vec![0]).is_err());
    assert!(MultiDiscreteSpace::new_at_with_shape(vec![2], vec![2_usize], vec![0]).is_err());
}

#[test]
fn alphanumeric_space_contains_respects_range_and_charset() {
    let space = AlphanumericSpace::<u8>::new_at(2, 3).unwrap();

    assert_eq!(space.shape(), &[4]);
    assert!(space.contains(&array_u8(&[2], b"a1".to_vec())));
    assert!(space.contains(&array_u8(&[4], b"Z9b2".to_vec())));
    assert!(!space.contains(&array_u8(&[1], b"a".to_vec())));
    assert!(!space.contains(&array_u8(&[5], b"abc12".to_vec())));
    assert!(!space.contains(&array_u8(&[3], b"a-1".to_vec())));
}

#[test]
fn alphanumeric_space_check_reports_length_and_invalid_character() {
    let space = AlphanumericSpace::<u8>::new_at(2, 3).unwrap();

    assert_eq!(
        space.check(&array_u8(&[1], b"a".to_vec())).issue(),
        Some(&SpaceCheckIssue::WrongLength {
            min: 2,
            max: 4,
            actual: 1,
        })
    );
    assert_eq!(
        space.check(&array_u8(&[1, 2], b"a1".to_vec())).issue(),
        Some(&SpaceCheckIssue::WrongRank {
            expected: 1,
            actual: 2,
        })
    );
    assert_eq!(
        space.check(&array_u8(&[3], b"a-1".to_vec())).issue(),
        Some(&SpaceCheckIssue::InvalidValue { index: 1 })
    );
}

#[test]
fn text_space_alias_uses_alphanumeric_text_contract() {
    let space = TextSpace::<u8>::new_at(1, 2).unwrap();

    assert_eq!(space.shape(), &[2]);
    assert!(space.contains(&array_u8(&[2], b"a9".to_vec())));
    assert_eq!(
        space.check(&array_u8(&[2], b"a-".to_vec())).issue(),
        Some(&SpaceCheckIssue::InvalidValue { index: 1 })
    );
}

#[test]
fn tuple_space_checks_flattened_members_in_order() {
    let space = TupleSpace::<f32, ArrayF32>::new(vec![
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap()),
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![1], 10.0, 20.0).unwrap()),
    ])
    .unwrap();
    let cloned = space.clone();

    assert_eq!(space.shape(), &[3]);
    assert_eq!(cloned.shape(), space.shape());
    assert_eq!(space.len(), 2);
    assert!(cloned.contains(&array_f32(&[3], vec![0.0, 0.5, 15.0])));
    assert!(space.contains(&array_f32(&[3], vec![0.0, 0.5, 15.0])));
    assert_eq!(
        space.check(&array_f32(&[3], vec![0.0, 0.5, 25.0])).issue(),
        Some(&SpaceCheckIssue::Nested {
            path: "[1]".to_string(),
            issue: Box::new(SpaceCheckIssue::OutOfBounds { index: 0 }),
        })
    );
    assert_eq!(
        space.check(&array_f32(&[2], vec![0.0, 0.5])).issue(),
        Some(&SpaceCheckIssue::WrongShape {
            expected: vec![3],
            actual: vec![2],
        })
    );
}

#[test]
fn dict_space_keeps_insertion_order_for_keys_and_validation() {
    let space = DictSpace::<f32, ArrayF32>::new(vec![
        (
            "velocity".to_string(),
            DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![1], -5.0, 5.0).unwrap()),
        ),
        (
            "position".to_string(),
            DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap()),
        ),
    ])
    .unwrap();
    let cloned = space.clone();

    assert_eq!(space.shape(), &[3]);
    assert_eq!(cloned.shape(), space.shape());
    assert_eq!(
        space.keys().collect::<Vec<_>>(),
        vec!["velocity", "position"]
    );
    assert!(cloned.contains(&array_f32(&[3], vec![2.0, -0.5, 0.5])));
    assert!(space.contains(&array_f32(&[3], vec![2.0, -0.5, 0.5])));
    assert_eq!(
        space.check(&array_f32(&[3], vec![2.0, -0.5, 1.5])).issue(),
        Some(&SpaceCheckIssue::Nested {
            path: "position".to_string(),
            issue: Box::new(SpaceCheckIssue::OutOfBounds { index: 1 }),
        })
    );
}

/// A composite refuses a non-contiguous value before reading it, exactly as its members would on
/// their own, so the same values are never accepted inside a Tuple or Dict and refused alone.
#[test]
fn composite_spaces_refuse_non_contiguous_values_like_their_members() {
    let member = || BoxSpace::new_identical_bounds(vec![3], -1.0, 1.0).unwrap();
    let tuple =
        TupleSpace::<f32, ArrayF32>::new(vec![DynSpaceSampleUniform::new(member())]).unwrap();
    let dict = DictSpace::<f32, ArrayF32>::new(vec![(
        "a".to_string(),
        DynSpaceSampleUniform::new(member()),
    )])
    .unwrap();
    // Every second element of a six-element array: shape [3], in bounds, stride 2.
    let strided_view = array_f32(&[6], vec![0.0, 9.0, 0.5, 9.0, -0.5, 9.0])
        .slice_move(ndarray::s![..;2])
        .into_dyn();
    assert!(!strided_view.is_standard_layout());
    assert_eq!(strided_view.shape(), &[3]);
    let strided = array_f32(&[3], vec![0.0, 0.5, -0.5]);

    for check in [
        member().check(&strided_view),
        tuple.check(&strided_view),
        dict.check(&strided_view),
    ] {
        assert_eq!(check.issue(), Some(&SpaceCheckIssue::NonContiguous));
    }
    assert!(!tuple.contains(&strided_view));
    assert!(!dict.contains(&strided_view));
    // The same values in standard layout are members of all three.
    assert!(member().contains(&strided));
    assert!(tuple.contains(&strided));
    assert!(dict.contains(&strided));
}

/// Terminology test: Tuple/Dict composite spaces are **flattened homogeneous tensor** spaces,
/// exactly as documented. The public value representation is one flat rank-1 tensor of one dtype
/// whose elements are the member tensors concatenated in declared order — heterogeneous member
/// dtypes are unrepresentable by construction (`TupleSpace<A, T>` has a single element type
/// parameter). A structured value that carries the right element count in the wrong (non-flat)
/// shape is rejected with a typed `WrongShape` issue: composite spaces never silently reshape or
/// re-flatten a value on the consumer's behalf.
#[test]
fn composite_spaces_pin_the_flattened_homogeneous_tensor_contract() {
    let tuple = TupleSpace::<f32, ArrayF32>::new(vec![
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap()),
        DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![2], 10.0, 20.0).unwrap()),
    ])
    .unwrap();
    let dict = DictSpace::<f32, ArrayF32>::new(vec![
        (
            "a".to_string(),
            DynSpaceSampleUniform::new(BoxSpace::new_identical_bounds(vec![2], -1.0, 1.0).unwrap()),
        ),
        (
            "b".to_string(),
            DynSpaceSampleUniform::new(
                BoxSpace::new_identical_bounds(vec![2], 10.0, 20.0).unwrap(),
            ),
        ),
    ])
    .unwrap();

    // The public tensor shape is the flat rank-1 concatenation, not a nested/structured shape.
    assert_eq!(tuple.shape(), &[4], "flat element-count shape, rank 1");
    assert_eq!(dict.shape(), &[4], "flat element-count shape, rank 1");
    assert_eq!(
        fixed_tensor_shape_of::<f32, ArrayF32, _>(&tuple).unwrap(),
        &[4],
        "batching consumes the same flat shape"
    );

    // A flat value decomposes per member offset in declared order.
    let flat = array_f32(&[4], vec![0.25, -0.5, 12.0, 19.0]);
    assert!(tuple.contains(&flat));
    assert!(dict.contains(&flat));

    // The same elements in a structured [2, 2] layout are explicitly rejected as WrongShape —
    // no silent flattening of structured values.
    let structured = array_f32(&[2, 2], vec![0.25, -0.5, 12.0, 19.0]);
    for check in [tuple.check(&structured), dict.check(&structured)] {
        assert_eq!(
            check.issue(),
            Some(&SpaceCheckIssue::WrongShape {
                expected: vec![4],
                actual: vec![2, 2],
            }),
            "a structured value with the right element count must be rejected, not reshaped"
        );
    }
}

#[test]
fn composite_spaces_sample_flattened_values() {
    let space = TupleSpace::<usize, ArrayUsize>::new(vec![
        DynSpaceSampleUniform::new(DiscreteSpace::new(3).unwrap()),
        DynSpaceSampleUniform::new(DiscreteSpace::new_at(2, 5).unwrap()),
    ])
    .unwrap();

    let sample: ArrayUsize = space.sample_seeded(29).unwrap();

    assert_eq!(sample.shape(), &[2]);
    assert!(space.contains(&sample));
}

#[test]
fn composite_spaces_reject_live_member_shape_change_before_read_or_sample() {
    let overflow = Arc::new(AtomicBool::new(false));
    let sample_calls = Arc::new(AtomicUsize::new(0));
    let member = DynSpaceSampleUniform::new(TogglingShapeSpace {
        overflow: Arc::clone(&overflow),
        sample_calls: Arc::clone(&sample_calls),
    });
    let tuple = TupleSpace::<f32, ArrayF32>::new(vec![member.clone()]).unwrap();
    let dict = DictSpace::<f32, ArrayF32>::new(vec![("member".to_string(), member)]).unwrap();
    let value = array_f32(&[1], vec![0.0]);

    overflow.store(true, Ordering::SeqCst);

    let tuple_check = tuple.check(&value);
    assert!(
        tuple_check
            .issue()
            .is_some_and(|issue| issue.to_string().contains("shape changed")),
        "unexpected tuple check result: {tuple_check:?}"
    );
    let tuple_error = tuple
        .sample_seeded(0)
        .expect_err("changed-shape tuple must not sample");
    assert!(tuple_error.to_string().contains("shape changed"));

    let dict_check = dict.check(&value);
    assert!(
        dict_check
            .issue()
            .is_some_and(|issue| issue.to_string().contains("shape changed")),
        "unexpected dict check result: {dict_check:?}"
    );
    let dict_error = dict
        .sample_seeded(0)
        .expect_err("changed-shape dict must not sample");
    assert!(dict_error.to_string().contains("shape changed"));
    assert_eq!(
        sample_calls.load(Ordering::SeqCst),
        0,
        "shape preflight must not invoke member sampling"
    );
}

#[test]
fn composite_spaces_reject_repacked_live_member_shape_before_read_or_sample() {
    let repacked = Arc::new(AtomicBool::new(false));
    let sample_calls = Arc::new(AtomicUsize::new(0));
    let member = DynSpaceSampleUniform::new(RepackedShapeSpace {
        repacked: Arc::clone(&repacked),
        sample_calls: Arc::clone(&sample_calls),
    });
    let tuple = TupleSpace::<f32, ArrayF32>::new(vec![member.clone()]).unwrap();
    let dict = DictSpace::<f32, ArrayF32>::new(vec![("member".to_string(), member)]).unwrap();
    let value = array_f32(&[6], vec![0.0; 6]);

    repacked.store(true, Ordering::SeqCst);

    let tuple_check = tuple.check(&value);
    assert!(
        tuple_check
            .issue()
            .is_some_and(|issue| issue.to_string().contains("shape changed")),
        "unexpected tuple check result: {tuple_check:?}"
    );
    let tuple_error = tuple
        .sample_seeded(0)
        .expect_err("repacked tuple must not sample");
    assert!(tuple_error.to_string().contains("shape changed"));

    let dict_check = dict.check(&value);
    assert!(
        dict_check
            .issue()
            .is_some_and(|issue| issue.to_string().contains("shape changed")),
        "unexpected dict check result: {dict_check:?}"
    );
    let dict_error = dict
        .sample_seeded(0)
        .expect_err("repacked dict must not sample");
    assert!(dict_error.to_string().contains("shape changed"));
    assert_eq!(
        sample_calls.load(Ordering::SeqCst),
        0,
        "shape preflight must not invoke member sampling"
    );
}

#[test]
fn composite_spaces_reject_trailing_values_including_empty_composites() {
    let member: DynSpaceSampleUniform<f32, TrailingTensor> = DynSpaceSampleUniform::new(
        BoxSpace::<f32>::new_identical_bounds(vec![1], 0.0, 1.0).unwrap(),
    );
    let tuple = TupleSpace::<f32, TrailingTensor>::new(vec![member.clone()]).unwrap();
    let dict = DictSpace::<f32, TrailingTensor>::new(vec![("member".to_string(), member)]).unwrap();
    let trailing = TrailingTensor::new(vec![1], vec![0.0, 0.0]);

    for check in [tuple.check(&trailing), dict.check(&trailing)] {
        assert_eq!(
            check.issue(),
            Some(&SpaceCheckIssue::WrongElementCount {
                expected: 1,
                actual: 2,
            })
        );
    }

    let empty_tuple = TupleSpace::<f32, TrailingTensor>::new(Vec::new()).unwrap();
    let empty_dict = DictSpace::<f32, TrailingTensor>::new(Vec::new()).unwrap();
    let empty_trailing = TrailingTensor::new(vec![0], vec![0.0]);

    for check in [
        empty_tuple.check(&empty_trailing),
        empty_dict.check(&empty_trailing),
    ] {
        assert_eq!(
            check.issue(),
            Some(&SpaceCheckIssue::WrongElementCount {
                expected: 0,
                actual: 1,
            })
        );
    }
}

#[test]
fn space_sampling_reports_exact_max_capacity_without_panicking() {
    let box_space = BoxSpace::<f32>::new_identical_bounds(vec![usize::MAX], 1.0, 1.0).unwrap();
    let box_result: GymnasiumResult<ArrayF32> = box_space.sample_seeded(0);
    assert!(matches!(&box_result, Err(GymnasiumError::ValueError(_))));
    assert!(
        box_result
            .expect_err("exact-max Box sample must fail before allocation")
            .to_string()
            .contains("Cannot reserve")
    );

    let binary = MultiBinarySpace::new(vec![usize::MAX]).unwrap();
    let binary_result: GymnasiumResult<ArrayU8> = binary.sample_seeded(0);
    assert!(matches!(&binary_result, Err(GymnasiumError::ValueError(_))));
    assert!(
        binary_result
            .expect_err("exact-max MultiBinary sample must fail before allocation")
            .to_string()
            .contains("Cannot reserve")
    );

    let text = TextSpace::<u8>::new_at(usize::MAX, 1).unwrap();
    let text_result: GymnasiumResult<ArrayU8> = text.sample_seeded(0);
    assert!(matches!(&text_result, Err(GymnasiumError::ValueError(_))));
    assert!(
        text_result
            .expect_err("exact-max text sample must fail before allocation")
            .to_string()
            .contains("Cannot reserve")
    );
}

#[test]
fn equal_bound_box_spaces_sample_their_single_member_deterministically() {
    // Identical singleton bounds: every element is the one member value.
    let space = BoxSpace::new_identical_bounds(vec![3], 1.5_f32, 1.5).unwrap();
    let sample: ArrayF32 = space.sample_seeded(0).unwrap();
    assert_eq!(sample.to_vec().unwrap(), vec![1.5, 1.5, 1.5]);
    assert!(space.contains(&sample));

    // Mixed independent bounds: singleton elements are deterministic while ranged
    // elements keep sampling uniformly.
    let space =
        BoxSpace::new_independent_bounds(vec![2], vec![(2.0_f32, 2.0), (-1.0, 1.0)]).unwrap();
    for seed in 0..8 {
        let sample: ArrayF32 = space.sample_seeded(seed).unwrap();
        let values = sample.to_vec().unwrap();
        assert_eq!(values[0], 2.0, "singleton element must be deterministic");
        assert!((-1.0..1.0).contains(&values[1]));
        assert!(space.contains(&sample));
    }

    // Integer singleton bounds sample their single member as well.
    let space = BoxSpace::new_identical_bounds(vec![2], 7_usize, 7).unwrap();
    let sample: ArrayUsize = space.sample_seeded(0).unwrap();
    assert_eq!(sample.to_vec().unwrap(), vec![7, 7]);
    assert!(space.contains(&sample));
}

#[test]
fn integer_box_sampling_reaches_the_inclusive_upper_bound() {
    // Membership is inclusive of the upper bound...
    let space = BoxSpace::new_identical_bounds(vec![1], 0_u8, 1).unwrap();
    assert!(space.contains(&array_u8(&[1], vec![1])));

    // ...so sampling must be able to produce it.
    let mut rng = StdRng::seed_from_u64(0);
    let mut seen = [false; 2];
    for _ in 0..64 {
        let sample: ArrayU8 = space.sample(&mut rng).unwrap();
        let value = sample.to_vec().unwrap()[0];
        assert!(space.contains(&sample));
        seen[usize::from(value)] = true;
    }
    assert!(seen[0], "the lower bound must be sampled");
    assert!(seen[1], "the inclusive integer upper bound must be sampled");
}

#[test]
fn non_integer_box_dtypes_keep_the_legacy_half_open_uniform_stream() {
    use rand::distr::Distribution;

    let space = BoxSpace::new_identical_bounds(vec![1], 'a', 'd').unwrap();
    let expected_distribution = Uniform::new('a', 'd').unwrap();
    let mut actual_rng = StdRng::seed_from_u64(17);
    let mut expected_rng = StdRng::seed_from_u64(17);

    for _ in 0..32 {
        let sample: ArrayChar = space.sample(&mut actual_rng).unwrap();
        assert_eq!(
            sample.to_vec().unwrap(),
            vec![expected_distribution.sample(&mut expected_rng)]
        );
    }
}

#[test]
fn text_space_shape_is_a_capacity_bound_not_a_realized_sample_shape() {
    let space = TextSpace::<u8>::new_at(1, 3).unwrap();

    // The reported shape is the maximum sample capacity `[max_len]`...
    assert_eq!(space.shape(), &[3]);

    // ...while realized samples are rank-1 tensors of variable length within
    // `min_len..=max_len`, so the capacity is not a realized sample shape.
    let mut lengths = BTreeSet::new();
    for seed in 0..16 {
        let sample: ArrayU8 = space.sample_seeded(seed).unwrap();
        let len = sample.to_vec().unwrap().len();
        assert!((1..=3).contains(&len), "length {len} outside 1..=3");
        assert!(space.contains(&sample));
        lengths.insert(len);
    }
    assert!(
        lengths.len() > 1,
        "sample lengths vary, so the capacity shape is not a realized sample shape"
    );

    // Fixed-tensor batching stays owned by the batchability seam and keeps
    // rejecting variable-length text.
    assert!(matches!(
        fixed_tensor_shape_of::<u8, ArrayU8, _>(&space),
        Err(SpaceBatchabilityIssue::VariableLengthText { .. })
    ));
}
