#![cfg(feature = "ndarray")]

use gymnasium_core::{
    space::{
        AlphanumericSpace, BoxBounds, BoxSpace, DictSpace, DiscreteSpace, DynSpaceSampleUniform,
        MultiBinarySpace, MultiDiscreteSpace, SpaceCheckIssue, SpaceSampleUniform, TextSpace,
        TupleSpace,
    },
    Space,
};
use rand::SeedableRng;

type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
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

    assert!(err.to_string().contains("6"));
}

#[test]
fn box_space_sampling_preserves_multidimensional_shape() {
    let space = BoxSpace::new_identical_bounds(vec![2, 3], -1.0, 1.0).unwrap();
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let sample: ArrayF32 = space.sample(&mut rng).unwrap();

    assert_eq!(sample.shape(), &[2, 3]);
    assert!(space.contains(&sample));
}

#[test]
fn box_space_with_infinite_bounds_checks_but_does_not_sample() {
    let space = BoxSpace::new_identical_bounds(vec![2], f32::NEG_INFINITY, f32::INFINITY).unwrap();

    assert!(space.contains(&array_f32(&[2], vec![-1.0, 1.0])));

    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    let sample = <BoxSpace<f32> as SpaceSampleUniform<f32, ArrayF32>>::sample(&space, &mut rng);

    assert!(sample
        .unwrap_err()
        .to_string()
        .contains("cannot be sampled"));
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

    assert!(BoxSpace::new(vec![1], BoxBounds::Independent(vec![(2.0, 2.0)])).is_ok());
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

    let mut rng = rand::rngs::StdRng::seed_from_u64(17);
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

    let mut rng = rand::rngs::StdRng::seed_from_u64(23);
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
