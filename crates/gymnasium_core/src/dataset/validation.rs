//! Structural checks for dataset tensor counts, terminal observations, and episode continuity.

use super::{Episode, TensorRecord, Transition};
use crate::{GymnasiumError, GymnasiumResult, space};

/// Rejects tensor payloads whose declared shape and stored value count disagree.
///
pub(crate) fn validate_tensor_element_count(
    shape: &[usize],
    value_count: usize,
) -> GymnasiumResult<()> {
    let expected = space::checked_element_count(shape).ok_or_else(|| {
        GymnasiumError::ValueError(format!(
            "Tensor record shape {shape:?} overflows the addressable element count"
        ))
    })?;
    if expected != value_count {
        return Err(GymnasiumError::ValueError(format!(
            "Tensor record shape {shape:?} declares {expected} element(s) but {value_count} value(s) were provided"
        )));
    }
    Ok(())
}

/// Rejects transition payloads that pair terminal data with non-terminal flags.
///
pub(crate) fn validate_final_observation_rule(
    terminated: bool,
    truncated: bool,
    observation_shape: &[usize],
    final_observation_shape: Option<&[usize]>,
) -> GymnasiumResult<()> {
    let Some(final_observation_shape) = final_observation_shape else {
        return Ok(());
    };
    if !(terminated || truncated) {
        return Err(GymnasiumError::ValueError(
            "Transition stores a final observation but is neither terminated nor truncated"
                .to_string(),
        ));
    }
    if final_observation_shape != observation_shape {
        return Err(GymnasiumError::ValueError(format!(
            "Transition final observation shape {final_observation_shape:?} does not match the step observation shape {observation_shape:?}"
        )));
    }
    Ok(())
}

/// Tracks episode continuity: transitions share the reset observation shape and one action shape,
/// and none may follow a transition that ended the episode.
pub(crate) struct EpisodeContinuity {
    observation_shape: Vec<usize>,
    action_shape: Option<Vec<usize>>,
    ended: bool,
}

impl EpisodeContinuity {
    pub(crate) fn new(reset_observation_shape: &[usize]) -> Self {
        Self {
            observation_shape: reset_observation_shape.to_vec(),
            action_shape: None,
            ended: false,
        }
    }

    /// Resumes the rule set of a recorder's active (never-ended) episode.
    pub(super) fn resume<O, A, R>(episode: &Episode<O, A, R>) -> Self {
        Self {
            observation_shape: episode.reset.observation.shape().to_vec(),
            action_shape: episode
                .transitions
                .first()
                .map(|transition| transition.action.shape().to_vec()),
            ended: false,
        }
    }

    pub(crate) fn admit_transition(
        &mut self,
        transition_index: usize,
        observation_shape: &[usize],
        action_shape: &[usize],
        terminated: bool,
        truncated: bool,
    ) -> GymnasiumResult<()> {
        if self.ended {
            return Err(GymnasiumError::ValueError(format!(
                "Transition {transition_index} follows a transition that already ended the episode"
            )));
        }
        if observation_shape != self.observation_shape.as_slice() {
            return Err(GymnasiumError::ValueError(format!(
                "Transition {transition_index} observation shape {observation_shape:?} does not match the episode observation shape {:?}",
                self.observation_shape
            )));
        }
        match &self.action_shape {
            None => self.action_shape = Some(action_shape.to_vec()),
            Some(expected) if expected.as_slice() != action_shape => {
                return Err(GymnasiumError::ValueError(format!(
                    "Transition {transition_index} action shape {action_shape:?} does not match the episode action shape {expected:?}"
                )));
            }
            Some(_) => {}
        }
        if terminated || truncated {
            self.ended = true;
        }
        Ok(())
    }
}

impl<O, A, R> Transition<O, A, R> {
    /// Validates per-transition structural rules owned by the dataset domain.
    pub(super) fn validate_structure(&self) -> GymnasiumResult<()> {
        validate_final_observation_rule(
            self.terminated,
            self.truncated,
            self.observation.shape(),
            self.final_observation.as_ref().map(TensorRecord::shape),
        )
    }
}

impl<O, A, R> Episode<O, A, R> {
    /// Validates episode lifecycle and continuity rules owned by the dataset domain.
    pub(super) fn validate_structure(&self) -> GymnasiumResult<()> {
        let mut continuity = EpisodeContinuity::new(self.reset.observation.shape());
        for (transition_index, transition) in self.transitions.iter().enumerate() {
            transition.validate_structure().map_err(|error| {
                GymnasiumError::ValueError(format!("Transition {transition_index}: {error}"))
            })?;
            continuity.admit_transition(
                transition_index,
                transition.observation.shape(),
                transition.action.shape(),
                transition.terminated,
                transition.truncated,
            )?;
        }
        Ok(())
    }
}
