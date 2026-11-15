//! Space traits, validation contracts, sampling, and Gymnasium space implementations.

pub mod composite;
mod contracts;
mod r#dyn;
pub mod flat;
pub mod fundamental;
mod helpers;
mod sampling;
mod validation;

pub use composite::{DictSpace, TupleSpace};
pub(crate) use contracts::checked_element_count;
pub use contracts::{
    Space, SpaceBatchabilityIssue, SpaceCheck, SpaceCheckIssue, SpaceCompatibility,
    SpaceSampleUniform, SpaceSemantics, TextAlphabet,
};
pub use r#dyn::DynSpaceSampleUniform;
pub use flat::{FlatElement, FlatSpace, flatdim, flatten, flatten_space, unflatten};
pub use fundamental::{
    AlphanumericSpace, BoxBounds, BoxSpace, DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace,
    TextSpace,
};
pub(crate) use helpers::try_reserve_space;
pub(crate) use sampling::{
    draw_probability, sample_mask, sample_probability, validate_probability,
};
pub(crate) use validation::{checked_tensor_values, with_checked_tensor_values};

#[cfg(test)]
mod tests {
    use super::{SpaceBatchabilityIssue, TextAlphabet};
    use rand::rngs::StdRng;

    #[test]
    fn nested_batchability_issue_exposes_its_member_issue_as_source() {
        use std::error::Error as _;
        let leaf = SpaceBatchabilityIssue::VariableLengthText {
            min_len: 1,
            max_len: 4,
            alphabet: TextAlphabet::AsciiAlphanumeric,
        };
        assert!(leaf.source().is_none());
        let nested = SpaceBatchabilityIssue::Nested {
            path: "[0]".to_owned(),
            issue: Box::new(leaf.clone()),
        };
        let source = nested.source().expect("nested issue has a source");
        assert_eq!(source.to_string(), leaf.to_string());
    }

    #[test]
    fn sample_mask_draws_only_enabled_entries_uniformly() {
        use rand::SeedableRng;

        let mut rng = StdRng::seed_from_u64(3);
        let mask = [true, false, true, false, true];
        let mut counts = [0usize; 5];
        for _ in 0..3000 {
            counts[super::sampling::sample_mask(&mask, &mut rng)] += 1;
        }
        assert_eq!((counts[1], counts[3]), (0, 0));
        for index in [0, 2, 4] {
            assert!((850..=1150).contains(&counts[index]), "{counts:?}");
        }
        // Zero or one enabled entries consume no randomness.
        let mut fresh = StdRng::seed_from_u64(9);
        let mut used = StdRng::seed_from_u64(9);
        assert_eq!(super::sampling::sample_mask(&[false; 3], &mut used), 0);
        assert_eq!(
            super::sampling::sample_mask(&[false, true, false], &mut used),
            1
        );
        assert_eq!(
            super::sampling::sample_mask(&mask, &mut used),
            super::sampling::sample_mask(&mask, &mut fresh)
        );
    }

    #[test]
    fn sample_probability_follows_weights_and_skips_zero_entries() {
        use rand::SeedableRng;

        let mut rng = StdRng::seed_from_u64(5);
        let probability = [0.2, 0.0, 0.5, 0.3];
        let mut counts = [0usize; 4];
        for _ in 0..10_000 {
            counts
                [super::sampling::sample_probability(&probability, 4, &mut rng).expect("valid")] +=
                1;
        }
        assert_eq!(counts[1], 0);
        for (count, p) in counts.iter().zip(probability) {
            let frequency = *count as f64 / 10_000.0;
            assert!((frequency - p).abs() < 0.03, "{counts:?}");
        }
        assert_eq!(
            super::sampling::sample_probability(&[0.0, 1.0, 0.0], 3, &mut rng).expect("valid"),
            1
        );
    }

    #[test]
    fn probability_validation_matches_numpy_isclose_tolerance() {
        // Ten float32 tenths sum to 1 + 1.49e-8: rejected by a bare 1e-8 tolerance, accepted
        // by Python Gymnasium's `np.isclose(sum, 1)`.
        let tenths = [f64::from(0.1f32); 10];
        assert!(super::sampling::validate_probability(&tenths, 10).is_ok());
        assert!(super::sampling::validate_probability(&[0.5, 0.5 + 9e-6], 2).is_ok());
        for (probability, expected) in [
            (&[0.5, 0.5 + 2e-5][..], 2),
            (&[0.0, 0.0][..], 2),
            (&[f64::NAN, 1.0][..], 2),
            (&[-0.5, 1.5][..], 2),
            (&[1.0, f64::INFINITY][..], 2),
            (&[1.0][..], 2),
        ] {
            assert!(
                super::sampling::validate_probability(probability, expected).is_err(),
                "{probability:?}"
            );
        }
    }

    #[test]
    fn checked_element_count_multiplies_and_refuses_overflow() {
        assert_eq!(super::contracts::checked_element_count(&[]), Some(1));
        assert_eq!(
            super::contracts::checked_element_count(&[2, 3, 4]),
            Some(24)
        );
        assert_eq!(super::contracts::checked_element_count(&[5, 0]), Some(0));
        assert_eq!(
            super::contracts::checked_element_count(&[usize::MAX, 2]),
            None
        );
        // Overflow is final even if a later dimension is zero.
        assert_eq!(
            super::contracts::checked_element_count(&[usize::MAX, 2, 0]),
            None
        );
    }
}
