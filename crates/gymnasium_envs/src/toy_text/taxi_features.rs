//! Versioned Taxi observation-to-tabular-state preprocessing.

use gymnasium_core::{GymnasiumError, GymnasiumResult};

/// Identity of the public Taxi observation-to-state-index contract.
pub const TAXI_STATE_INDEX_V1_ID: &str = "gymnasium.taxi_one_hot_v1";

/// Number of bounded Taxi observation combinations represented by this encoding.
pub const TAXI_STATE_COUNT: usize = 500;

/// Convert Taxi's public `[row, column, passenger, destination]` observation to its tabular index.
///
/// The encoding is `((row * 5 + column) * 5 + passenger) * 4 + destination`. Every
/// in-bounds tuple is represented, including terminal states. Malformed observations return a
/// `ValueError` before any array indexing is performed.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if `observation` does not hold exactly
/// four values, or if any value is not a finite integer in range: `row`,
/// `column` and `passenger` in `0..=4`, `destination` in `0..=3`.
pub fn taxi_state_index(observation: &[f32]) -> GymnasiumResult<usize> {
    if observation.len() != 4 {
        return Err(GymnasiumError::ValueError(format!(
            "Taxi observation must contain 4 values, got {}",
            observation.len()
        )));
    }

    let row = exact_index(observation[0], 4, "row")?;
    let column = exact_index(observation[1], 4, "column")?;
    let passenger = exact_index(observation[2], 4, "passenger")?;
    let destination = exact_index(observation[3], 3, "destination")?;

    Ok(((row * 5 + column) * 5 + passenger) * 4 + destination)
}

fn exact_index(value: f32, maximum: usize, field: &str) -> GymnasiumResult<usize> {
    if !value.is_finite() || value.fract() != 0.0 || value < 0.0 || value > maximum as f32 {
        return Err(GymnasiumError::ValueError(format!(
            "Taxi observation {field} must be an integer in 0..={maximum}"
        )));
    }
    Ok(value as usize)
}

#[cfg(test)]
mod tests {
    use gymnasium_core::GymnasiumError;

    use super::{TAXI_STATE_COUNT, TAXI_STATE_INDEX_V1_ID};

    #[test]
    fn every_bounded_observation_has_one_complete_stable_index() {
        let mut seen = [false; TAXI_STATE_COUNT];
        for row in 0..5 {
            for column in 0..5 {
                for passenger in 0..5 {
                    for destination in 0..4 {
                        let observation = [
                            row as f32,
                            column as f32,
                            passenger as f32,
                            destination as f32,
                        ];
                        let index = super::taxi_state_index(&observation).unwrap();
                        let expected = ((row * 5 + column) * 5 + passenger) * 4 + destination;
                        assert_eq!(index, expected);
                        assert!(index < TAXI_STATE_COUNT);
                        assert!(!seen[index], "duplicate state index {index}");
                        seen[index] = true;
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|present| present));
        assert_eq!(super::taxi_state_index(&[0.0, 0.0, 0.0, 0.0]).unwrap(), 0);
        assert_eq!(super::taxi_state_index(&[4.0, 4.0, 4.0, 3.0]).unwrap(), 499);
        // A delivered passenger can be at the destination; terminal tuples remain encoded.
        assert_eq!(super::taxi_state_index(&[4.0, 3.0, 3.0, 3.0]).unwrap(), 475);
        assert_eq!(TAXI_STATE_INDEX_V1_ID, "gymnasium.taxi_one_hot_v1");
    }

    #[test]
    fn rejects_wrong_lengths_before_reading_fields() {
        for observation in [&[][..], &[0.0][..], &[0.0, 0.0, 0.0][..], &[0.0; 5][..]] {
            assert!(matches!(
                super::taxi_state_index(observation),
                Err(GymnasiumError::ValueError(_))
            ));
        }
    }

    #[test]
    fn rejects_non_finite_fractional_and_out_of_range_fields() {
        for field in 0..4 {
            for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.5] {
                let mut observation = [0.0; 4];
                observation[field] = invalid;
                assert!(matches!(
                    super::taxi_state_index(&observation),
                    Err(GymnasiumError::ValueError(_))
                ));
            }
        }

        for (field, invalid) in [
            (0, -1.0),
            (0, 5.0),
            (1, -1.0),
            (1, 5.0),
            (2, -1.0),
            (2, 5.0),
            (3, -1.0),
            (3, 4.0),
        ] {
            let mut observation = [0.0; 4];
            observation[field] = invalid;
            assert!(matches!(
                super::taxi_state_index(&observation),
                Err(GymnasiumError::ValueError(_))
            ));
        }
    }
}
