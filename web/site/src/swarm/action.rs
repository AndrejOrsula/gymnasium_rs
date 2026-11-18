//! A row's action space: which actions it admits, how policy outputs map into it, and how it is
//! sampled.

use gymnasium::envs::{NativeBoxBounds, NativeSpaceSchema};
use gymnasium::{GymnasiumError, GymnasiumResult};

use crate::legal::LegalActions;
use crate::rng::SplitMix64;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum ActionDomain {
    Discrete { start: usize, n: usize },
    Box { low: Vec<f32>, high: Vec<f32> },
}

impl ActionDomain {
    /// Values in one lane's action: one index for a discrete row, one per box dimension.
    pub(super) fn width(&self) -> usize {
        match self {
            Self::Discrete { .. } => 1,
            Self::Box { low, .. } => low.len(),
        }
    }

    /// Map a pretrained policy's normalized output to the environment's action space.
    pub(super) fn map_pretrained(&self, action: &mut [f32]) -> GymnasiumResult<()> {
        match self {
            Self::Discrete { start, n } => {
                if action.len() != 1
                    || !(action[0].is_finite()
                        && action[0].fract() == 0.0
                        && action[0] >= 0.0
                        && action[0] < *n as f32)
                {
                    return Err(GymnasiumError::ValueError(
                        "RL policy discrete action is outside its action space".to_owned(),
                    ));
                }
                action[0] += *start as f32;
            }
            Self::Box { low, high } => {
                if action.len() != low.len()
                    || low.len() != high.len()
                    || action
                        .iter()
                        .any(|value| !(value.is_finite() && (-1.0..=1.0).contains(value)))
                {
                    return Err(GymnasiumError::ValueError(
                        "RL policy continuous action is outside its action space".to_owned(),
                    ));
                }
                for ((value, low), high) in action.iter_mut().zip(low).zip(high) {
                    *value = *low + f32::midpoint(*value, 1.0) * (*high - *low);
                }
            }
        }
        Ok(())
    }

    /// Refuse a manual action any lane would refuse, before a lane moves: a step that failed
    /// part-way would leave earlier lanes a step ahead and the controllers' memory folded.
    pub(super) fn check_manual(&self, env_id: &str, action: &[f32]) -> GymnasiumResult<()> {
        let refuse = |why: String| Err(GymnasiumError::ValueError(format!("{env_id}: {why}")));
        match self {
            Self::Discrete { start, n } => {
                let [value] = action else {
                    return refuse(format!("expects 1 action value, got {}", action.len()));
                };
                let valid = value.is_finite()
                    && value.fract() == 0.0
                    && *value >= *start as f32
                    && *value < (start + n) as f32;
                if !valid {
                    return refuse(format!(
                        "action must be an integer in {start}..{}, got {value}",
                        start + n
                    ));
                }
            }
            Self::Box { low, high } => {
                if action.len() != low.len() {
                    return refuse(format!(
                        "expects {} action value(s), got {}",
                        low.len(),
                        action.len()
                    ));
                }
                let dimensions = action.iter().zip(low).zip(high);
                for (dim, ((value, low), high)) in dimensions.enumerate() {
                    if !(value.is_finite() && low <= value && value <= high) {
                        return refuse(format!(
                            "action {dim} must lie in [{low}, {high}], got {value}"
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

pub(super) fn action_domain(schema: NativeSpaceSchema) -> GymnasiumResult<ActionDomain> {
    if let Some(domain) = schema.discrete_domain() {
        return Ok(ActionDomain::Discrete {
            start: domain.start(),
            n: domain.n(),
        });
    }
    let len: usize = schema.shape().iter().product();
    let (low, high) = match schema.bounds() {
        Some(NativeBoxBounds::Identical { low, high }) => (vec![low; len], vec![high; len]),
        Some(NativeBoxBounds::Independent { bounds }) => bounds.iter().copied().unzip(),
        _ => {
            return Err(GymnasiumError::ValueError(
                "unsupported action schema".to_owned(),
            ));
        }
    };
    Ok(ActionDomain::Box { low, high })
}

/// Validate and normalize every resident action into a retained buffer before device admission.
#[cfg(any(target_arch = "wasm32", test))]
pub(super) fn fill_resident_actions(
    domain: &ActionDomain,
    actions: &[f32],
    validated: &mut Vec<f32>,
) -> GymnasiumResult<()> {
    validated.clear();
    match domain {
        ActionDomain::Discrete { n, .. } => {
            for &value in actions {
                if value.is_finite() && value >= 0.0 && value.round() < *n as f32 {
                    validated.push(value.round());
                } else {
                    validated.clear();
                    return Err(GymnasiumError::ValueError(format!(
                        "discrete action must be an integer in 0..{n}, got {value}"
                    )));
                }
            }
        }
        ActionDomain::Box { low, high } => {
            let rows = actions.chunks_exact(low.len());
            let values = rows.flat_map(|row| row.iter().zip(low).zip(high));
            for ((value, low), high) in values {
                if value.is_finite() {
                    validated.push(value.clamp(*low, *high));
                } else {
                    validated.clear();
                    return Err(GymnasiumError::ValueError(format!(
                        "box action must be finite, got {value}"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Append a uniform sample from the action space, drawn from the lane's own stream.
pub(super) fn sample_action(
    domain: &ActionDomain,
    legal: LegalActions<'_>,
    rng: &mut SplitMix64,
    out: &mut Vec<f32>,
) {
    match domain {
        ActionDomain::Discrete { start, n } => {
            let count = legal.iter(*n).count();
            let rank = (rng.next() % count as u64) as usize;
            let pick = start + legal.iter(*n).nth(rank).expect("validated nonempty mask");
            out.push(pick as f32);
        }
        ActionDomain::Box { low, high } => {
            for (low, high) in low.iter().zip(high) {
                let unit = rng.unit() as f32;
                out.push(low + (high - low) * unit);
            }
        }
    }
}

/// An admissible action that means nothing in particular: the first index, or zero clipped into
/// the box.
#[cfg(target_arch = "wasm32")]
pub(super) fn neutral_action(domain: &ActionDomain, out: &mut Vec<f32>) {
    match domain {
        ActionDomain::Discrete { start, .. } => out.push(*start as f32),
        ActionDomain::Box { low, high } => out.extend(
            low.iter()
                .zip(high)
                .map(|(low, high)| 0.0_f32.clamp(*low, *high)),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DemoEnvironment, ENVIRONMENTS, Policy, Swarm};

    #[test]
    fn pretrained_actions_map_discrete_offsets_and_box_bounds() {
        let mut discrete = [1.0];
        ActionDomain::Discrete { start: 4, n: 2 }
            .map_pretrained(&mut discrete)
            .unwrap();
        assert_eq!(
            discrete.map(f32::to_bits),
            [5.0_f32.to_bits()],
            "{discrete:?}"
        );

        let mut continuous = [-1.0, 0.0, 1.0];
        ActionDomain::Box {
            low: vec![-2.0, 1.0, 5.0],
            high: vec![2.0, 3.0, 9.0],
        }
        .map_pretrained(&mut continuous)
        .unwrap();
        assert_eq!(
            continuous.map(f32::to_bits),
            [-2.0_f32, 2.0, 9.0].map(f32::to_bits),
            "{continuous:?}"
        );
    }

    #[test]
    fn resident_action_validation_reuses_its_output_buffer() {
        let discrete = ActionDomain::Discrete { start: 0, n: 2 };
        let mut validated = Vec::with_capacity(4);
        let allocation = validated.as_ptr();
        fill_resident_actions(&discrete, &[0.0, 0.5, 1.0, 0.25], &mut validated).unwrap();
        assert_eq!(validated, [0.0, 1.0, 1.0, 0.0]);
        assert_eq!(validated.as_ptr(), allocation);
        assert_eq!(validated.capacity(), 4);

        let error = fill_resident_actions(&discrete, &[0.0, 2.0], &mut validated).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Value error: discrete action must be an integer in 0..2, got 2"
        );
        assert_eq!(validated, [] as [f32; 0]);
        assert_eq!(validated.as_ptr(), allocation);
        fill_resident_actions(&discrete, &[1.0], &mut validated).unwrap();
        assert_eq!(validated, [1.0]);
        assert_eq!(validated.as_ptr(), allocation);

        let continuous = ActionDomain::Box {
            low: vec![-1.0, 2.0],
            high: vec![1.0, 4.0],
        };
        fill_resident_actions(&continuous, &[-2.0, 3.0, 0.5, 5.0], &mut validated).unwrap();
        assert_eq!(validated, [-1.0, 3.0, 0.5, 4.0]);
        assert_eq!(validated.as_ptr(), allocation);
        let error =
            fill_resident_actions(&continuous, &[f32::NAN, 3.0], &mut validated).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Value error: box action must be finite, got NaN"
        );
        assert_eq!(validated, [] as [f32; 0]);
        assert_eq!(validated.as_ptr(), allocation);
    }

    #[test]
    fn manual_actions_are_checked_before_any_lane_moves() {
        let mut swarm = Swarm::try_new("pointmass", 2, 1).unwrap();
        let before = swarm.observation(0).unwrap().to_vec();
        assert!(swarm.step(&Policy::Manual(vec![0.5])).is_err());
        assert_eq!(swarm.observation(0).unwrap(), before.as_slice());
        assert_eq!(swarm.total_steps(), 0);
        swarm.step(&Policy::Manual(vec![0.5, -0.5])).unwrap();
        assert_eq!(swarm.total_steps(), 2);
    }

    #[test]
    fn all_rows_accept_valid_manual_steps_and_refuse_invalid_actions_atomically() {
        for &DemoEnvironment { short, .. } in ENVIRONMENTS {
            let mut swarm = Swarm::try_new(short, 2, 31).unwrap();
            let action = if swarm.discrete_actions() > 0 {
                vec![0.0]
            } else {
                swarm
                    .action_bounds()
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|bounds| f32::midpoint(bounds[0], bounds[1]))
                    .collect()
            };
            let before = (0..2)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect::<Vec<_>>();
            let invalid = if swarm.discrete_actions() > 0 {
                vec![f32::NAN]
            } else {
                let mut invalid = action.clone();
                invalid[0] = swarm.action_bounds()[1] + 1.0;
                invalid
            };
            assert!(swarm.step(&Policy::Manual(invalid)).is_err(), "{short}");
            assert_eq!(swarm.total_steps(), 0, "{short}");
            for (lane, before) in before.iter().enumerate() {
                assert_eq!(swarm.observation(lane).unwrap(), before, "{short}");
            }
            swarm
                .step(&Policy::Manual(action))
                .unwrap_or_else(|error| panic!("{short} rejected a valid manual action: {error}"));
            assert_eq!(swarm.total_steps(), 2, "{short}");
            assert!(swarm.last_transition(0).is_some(), "{short}");
            assert!(swarm.last_transition(1).is_some(), "{short}");
            assert!(swarm.scene(0).is_ok(), "{short}");
            swarm.reset().unwrap();
            assert_eq!(swarm.total_steps(), 0, "{short}");
            assert!(swarm.last_transition(0).is_none(), "{short}");
        }
    }

    #[test]
    fn a_refused_manual_action_moves_no_lane() {
        for (short, bad) in [
            ("flappy", vec![2.0]),
            ("flappy", vec![f32::NAN]),
            ("flappy", vec![0.5]),
            ("cartpole", vec![2.0]),
            ("pendulum", vec![5.0]),
            ("pendulum", vec![f32::INFINITY]),
            ("pointmass", vec![0.0]),
        ] {
            let mut swarm = Swarm::try_new(short, 3, 4).unwrap();
            let before: Vec<Vec<f32>> = (0..3)
                .map(|lane| swarm.observation(lane).unwrap().to_vec())
                .collect();
            assert!(
                swarm.step(&Policy::Manual(bad.clone())).is_err(),
                "{short} {bad:?}"
            );
            assert_eq!(swarm.total_steps(), 0, "{short} {bad:?}");
            for (lane, before) in before.iter().enumerate() {
                assert_eq!(
                    swarm.observation(lane).unwrap(),
                    before.as_slice(),
                    "{short} {bad:?}"
                );
            }
        }
    }
}
