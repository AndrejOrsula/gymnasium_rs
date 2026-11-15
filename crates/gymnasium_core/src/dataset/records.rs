use super::{
    AutoResetMode, DatasetMetadata, validate_dataset_metadata_version,
    validate_tensor_element_count,
};
use crate::backend::{DType, TensorLike};
use crate::{GymnasiumError, GymnasiumResult, Info};
use std::iter;
use std::slice;

/// A tensor's shape and contiguous values stored in a trajectory dataset.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(try_from = "TensorRecordWire<T>")]
pub struct TensorRecord<T> {
    pub(super) shape: Vec<usize>,
    pub(super) values: Vec<T>,
}

#[derive(serde::Deserialize)]
struct TensorRecordWire<T> {
    shape: Vec<usize>,
    values: Vec<T>,
}

impl<T> TryFrom<TensorRecordWire<T>> for TensorRecord<T> {
    type Error = GymnasiumError;

    fn try_from(wire: TensorRecordWire<T>) -> GymnasiumResult<Self> {
        Self::new(wire.shape, wire.values)
    }
}

impl<T> TensorRecord<T> {
    /// Validated constructor: the shape's element product must equal `values.len()`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if the shape's element count
    /// overflows `usize` or differs from `values.len()`.
    pub fn new(shape: Vec<usize>, values: Vec<T>) -> GymnasiumResult<Self> {
        validate_tensor_element_count(&shape, values.len())?;
        Ok(Self { shape, values })
    }

    /// Returns the tensor dimensions in axis order.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// Returns the tensor values in contiguous storage order.
    #[must_use]
    pub fn values(&self) -> &[T] {
        &self.values
    }
}

impl<T> TensorRecord<T>
where
    T: DType,
{
    /// Copies a contiguous tensor's shape and values into a record.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `tensor` is not contiguous, its
    /// values cannot be read, or its shape does not match its value count.
    pub fn from_tensor<A>(tensor: &A) -> GymnasiumResult<Self>
    where
        A: TensorLike<T>,
    {
        if !tensor.is_contiguous() {
            return Err(GymnasiumError::ValueError(
                "Cannot record non-contiguous tensor; call ensure_contiguous first".to_string(),
            ));
        }
        Self::new(
            tensor.shape().into_owned(),
            tensor.to_vec().map_err(|err| {
                GymnasiumError::ValueError(format!("Cannot record tensor values: {err}"))
            })?,
        )
    }

    /// Rebuilds a tensor from this record's shape and values.
    ///
    /// # Errors
    ///
    /// Propagates errors from [`TensorLike::from_shape_vec`] when the backend
    /// rejects the shape or values.
    pub fn into_tensor<A>(self) -> GymnasiumResult<A>
    where
        A: TensorLike<T>,
    {
        A::from_shape_vec(self.shape.as_slice(), self.values)
    }
}

/// Observation and auxiliary information produced by an environment reset.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct ResetRecord<O> {
    pub(super) observation: TensorRecord<O>,
    pub(super) info: Info,
}

impl<O> ResetRecord<O> {
    /// Returns the observation produced by reset.
    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    /// Returns auxiliary information produced by reset.
    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }
}

/// One recorded action, resulting observation, reward, and episode-end flags.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(try_from = "TransitionWire<O, A, R>")]
pub struct Transition<O, A, R> {
    pub(super) action: TensorRecord<A>,
    pub(super) observation: TensorRecord<O>,
    pub(super) reward: R,
    pub(super) terminated: bool,
    pub(super) truncated: bool,
    pub(super) final_observation: Option<TensorRecord<O>>,
    pub(super) info: Info,
}

#[derive(serde::Deserialize)]
struct TransitionWire<O, A, R> {
    action: TensorRecord<A>,
    observation: TensorRecord<O>,
    reward: R,
    terminated: bool,
    truncated: bool,
    final_observation: Option<TensorRecord<O>>,
    info: Info,
}

impl<O, A, R> TryFrom<TransitionWire<O, A, R>> for Transition<O, A, R> {
    type Error = GymnasiumError;

    fn try_from(wire: TransitionWire<O, A, R>) -> GymnasiumResult<Self> {
        let transition = Self {
            action: wire.action,
            observation: wire.observation,
            reward: wire.reward,
            terminated: wire.terminated,
            truncated: wire.truncated,
            final_observation: wire.final_observation,
            info: wire.info,
        };
        transition.validate_structure()?;
        Ok(transition)
    }
}

/// Borrowed environment step data used to record a transition without cloning.
#[derive(Clone, Copy, Debug)]
pub struct StepRecordRef<'record, OT, AT, R> {
    /// Action applied to the environment.
    pub action: &'record AT,
    /// Observation produced by the step.
    pub observation: &'record OT,
    /// Reward returned by the step.
    pub reward: R,
    /// Whether the step ended the task-defined episode.
    pub terminated: bool,
    /// Whether the step ended due to a time limit or other truncation.
    pub truncated: bool,
    /// Auxiliary information returned by the step.
    pub info: &'record Info,
}

impl<'record, OT, AT, R> StepRecordRef<'record, OT, AT, R> {
    /// Borrows a step's data for recording.
    #[must_use]
    pub const fn new(
        action: &'record AT,
        observation: &'record OT,
        reward: R,
        terminated: bool,
        truncated: bool,
        info: &'record Info,
    ) -> Self {
        Self {
            action,
            observation,
            reward,
            terminated,
            truncated,
            info,
        }
    }
}

impl<O, A, R> Transition<O, A, R> {
    /// Returns the action stored in this transition.
    #[must_use]
    pub const fn action(&self) -> &TensorRecord<A> {
        &self.action
    }

    /// Returns the observation stored after the action.
    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    /// Returns the transition reward.
    #[must_use]
    pub const fn reward(&self) -> &R {
        &self.reward
    }

    /// Reports whether the task-defined episode ended on this transition.
    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    /// Reports whether this transition ended because of truncation.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    /// Returns the final observation when one was recorded for autoreset.
    #[must_use]
    pub const fn final_observation(&self) -> Option<&TensorRecord<O>> {
        self.final_observation.as_ref()
    }

    /// Returns auxiliary information stored with this transition.
    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }
}

/// Borrowed, algorithm-facing view of one recorded transition.
///
/// Unlike [`Transition`], this view exposes both the observation before the
/// action and the resulting observation. Both are borrowed from the episode;
/// constructing a view does not clone tensor storage.
#[derive(Clone, Copy, Debug)]
pub struct TransitionView<'episode, O, A, R> {
    step_index: usize,
    observation: &'episode TensorRecord<O>,
    action: &'episode TensorRecord<A>,
    next_observation: &'episode TensorRecord<O>,
    reward: &'episode R,
    terminated: bool,
    truncated: bool,
    info: &'episode Info,
}

impl<'episode, O, A, R> TransitionView<'episode, O, A, R> {
    /// Zero-based transition index within the episode.
    /// Action applied for this transition.
    #[must_use]
    pub const fn step_index(&self) -> usize {
        self.step_index
    }

    /// Observation before the action was applied.
    /// Reward returned for this transition.
    #[must_use]
    pub const fn observation(&self) -> &'episode TensorRecord<O> {
        self.observation
    }

    /// Whether this transition ended the task-defined episode.
    #[must_use]
    pub const fn action(&self) -> &'episode TensorRecord<A> {
        self.action
    }

    /// Observation produced by the transition.
    ///
    /// For an autoreset transition this selects `final_observation`, when
    /// recorded, rather than a following episode's reset observation.
    /// Whether this transition ended due to truncation.
    #[must_use]
    pub const fn next_observation(&self) -> &'episode TensorRecord<O> {
        self.next_observation
    }

    /// Auxiliary information returned for this transition.
    #[must_use]
    pub const fn reward(&self) -> &'episode R {
        self.reward
    }

    /// Whether the episode reached a terminal state at this transition.
    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    /// Whether the episode was cut off at this transition without reaching a terminal state.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    /// Info map the environment returned with this step.
    #[must_use]
    pub const fn info(&self) -> &'episode Info {
        self.info
    }
}

/// Reset data and ordered transitions recorded for one episode.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(try_from = "EpisodeWire<O, A, R>")]
pub struct Episode<O, A, R> {
    pub(super) worker_index: Option<usize>,
    pub(super) auto_reset_mode: AutoResetMode,
    pub(super) reset: ResetRecord<O>,
    pub(super) transitions: Vec<Transition<O, A, R>>,
}

#[derive(serde::Deserialize)]
struct EpisodeWire<O, A, R> {
    worker_index: Option<usize>,
    auto_reset_mode: AutoResetMode,
    reset: ResetRecord<O>,
    transitions: Vec<Transition<O, A, R>>,
}

impl<O, A, R> TryFrom<EpisodeWire<O, A, R>> for Episode<O, A, R> {
    type Error = GymnasiumError;

    fn try_from(wire: EpisodeWire<O, A, R>) -> GymnasiumResult<Self> {
        let episode = Self {
            worker_index: wire.worker_index,
            auto_reset_mode: wire.auto_reset_mode,
            reset: wire.reset,
            transitions: wire.transitions,
        };
        episode.validate_structure()?;
        Ok(episode)
    }
}

impl<O, A, R> Episode<O, A, R> {
    /// Returns the vector worker that recorded this episode, when available.
    #[must_use]
    pub const fn worker_index(&self) -> Option<usize> {
        self.worker_index
    }

    /// Returns the vector environment's autoreset mode for this episode.
    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    /// Returns the episode's initial reset record.
    #[must_use]
    pub const fn reset(&self) -> &ResetRecord<O> {
        &self.reset
    }

    /// Returns transitions in their recorded order.
    #[must_use]
    pub fn transitions(&self) -> &[Transition<O, A, R>] {
        &self.transitions
    }

    /// Returns the number of recorded transitions.
    #[must_use]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

    /// Reports whether the episode contains no transitions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.transitions.is_empty()
    }

    /// Borrow this episode in state/action/next-state form.
    #[must_use]
    pub const fn view(&self) -> EpisodeView<'_, O, A, R> {
        EpisodeView { episode: self }
    }

    /// Iterate over this episode's state/action/next-state transitions.
    #[must_use]
    pub fn iter(&self) -> TransitionViewIter<'_, O, A, R> {
        self.view().transitions()
    }
}

/// Borrowed view of a recorded episode.
#[derive(Clone, Copy, Debug)]
pub struct EpisodeView<'episode, O, A, R> {
    episode: &'episode Episode<O, A, R>,
}

impl<'episode, O, A, R> EpisodeView<'episode, O, A, R> {
    /// Returns the vector worker that recorded this episode, when available.
    #[must_use]
    pub const fn worker_index(self) -> Option<usize> {
        self.episode.worker_index()
    }

    /// Returns the vector environment's autoreset mode for this episode.
    #[must_use]
    pub const fn auto_reset_mode(self) -> AutoResetMode {
        self.episode.auto_reset_mode()
    }

    /// Returns the episode's initial reset record.
    #[must_use]
    pub const fn reset(self) -> &'episode ResetRecord<O> {
        self.episode.reset()
    }

    /// Iterate over zero-copy state/action/next-state transition views.
    /// Returns the number of recorded transitions.
    #[must_use]
    pub const fn transitions(self) -> TransitionViewIter<'episode, O, A, R> {
        TransitionViewIter {
            episode: self.episode,
            next_index: 0,
        }
    }

    /// Reports whether the episode contains no transitions.
    #[must_use]
    pub fn len(self) -> usize {
        self.episode.len()
    }

    /// Whether the episode has no recorded steps.
    #[must_use]
    pub fn is_empty(self) -> bool {
        self.episode.is_empty()
    }
}

impl<'episode, O, A, R> IntoIterator for EpisodeView<'episode, O, A, R> {
    type IntoIter = TransitionViewIter<'episode, O, A, R>;
    type Item = TransitionView<'episode, O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.transitions()
    }
}

/// Iterator returned by [`EpisodeView::transitions`].
#[derive(Clone, Debug)]
pub struct TransitionViewIter<'episode, O, A, R> {
    episode: &'episode Episode<O, A, R>,
    next_index: usize,
}

impl<'episode, O, A, R> Iterator for TransitionViewIter<'episode, O, A, R> {
    type Item = TransitionView<'episode, O, A, R>;

    fn next(&mut self) -> Option<Self::Item> {
        let step_index = self.next_index;
        let transition = self.episode.transitions.get(step_index)?;
        let observation = if step_index == 0 {
            self.episode.reset.observation()
        } else {
            self.episode.transitions[step_index - 1].observation()
        };
        let next_observation = transition
            .final_observation()
            .unwrap_or_else(|| transition.observation());
        self.next_index += 1;

        Some(TransitionView {
            step_index,
            observation,
            action: transition.action(),
            next_observation,
            reward: transition.reward(),
            terminated: transition.terminated(),
            truncated: transition.truncated(),
            info: transition.info(),
        })
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.episode.len().saturating_sub(self.next_index);
        (remaining, Some(remaining))
    }
}

impl<O, A, R> ExactSizeIterator for TransitionViewIter<'_, O, A, R> {}
impl<O, A, R> iter::FusedIterator for TransitionViewIter<'_, O, A, R> {}

impl<'episode, O, A, R> IntoIterator for &'episode Episode<O, A, R> {
    type IntoIter = TransitionViewIter<'episode, O, A, R>;
    type Item = TransitionView<'episode, O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// A dataset batch: its metadata and the episodes it carries.
///
/// Deserializing a batch checks its schema version, as the dataset readers
/// do, so a batch loaded through plain `serde` cannot carry a version this
/// crate does not understand.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(try_from = "TrajectoryBatchWire<O, A, R>")]
pub struct TrajectoryBatch<O, A, R> {
    pub(super) metadata: DatasetMetadata,
    pub(super) episodes: Vec<Episode<O, A, R>>,
}

#[derive(serde::Deserialize)]
struct TrajectoryBatchWire<O, A, R> {
    metadata: DatasetMetadata,
    episodes: Vec<Episode<O, A, R>>,
}

impl<O, A, R> TryFrom<TrajectoryBatchWire<O, A, R>> for TrajectoryBatch<O, A, R> {
    type Error = GymnasiumError;

    fn try_from(wire: TrajectoryBatchWire<O, A, R>) -> GymnasiumResult<Self> {
        validate_dataset_metadata_version(&wire.metadata, None)?;
        Ok(Self::new(wire.metadata, wire.episodes))
    }
}

impl<O, A, R> TrajectoryBatch<O, A, R> {
    /// Creates a batch from dataset metadata and its recorded episodes.
    #[must_use]
    pub const fn new(metadata: DatasetMetadata, episodes: Vec<Episode<O, A, R>>) -> Self {
        Self { metadata, episodes }
    }

    /// Returns metadata describing the dataset that produced this batch.
    #[must_use]
    pub const fn metadata(&self) -> &DatasetMetadata {
        &self.metadata
    }

    /// Returns episodes in their recorded order.
    #[must_use]
    pub fn episodes(&self) -> &[Episode<O, A, R>] {
        &self.episodes
    }

    /// Iterates over episodes in their recorded order.
    pub fn iter(&self) -> slice::Iter<'_, Episode<O, A, R>> {
        self.episodes.iter()
    }

    /// Returns the number of episodes in the batch.
    #[must_use]
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    /// Reports whether the batch contains no episodes.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }
}

impl<'episode, O, A, R> IntoIterator for &'episode TrajectoryBatch<O, A, R> {
    type IntoIter = slice::Iter<'episode, Episode<O, A, R>>;
    type Item = &'episode Episode<O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.episodes.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::AutoResetMode;

    #[test]
    fn auto_reset_mode_wire_names_are_the_serde_names() {
        for mode in [
            AutoResetMode::None,
            AutoResetMode::NextStep,
            AutoResetMode::SameStep,
        ] {
            assert_eq!(
                serde_json::to_value(mode).unwrap(),
                serde_json::Value::String(mode.wire_name().to_string())
            );
            assert_eq!(AutoResetMode::from_wire_name(mode.wire_name()), Some(mode));
        }
        assert_eq!(AutoResetMode::from_wire_name("NextStep"), None);
        assert_eq!(AutoResetMode::from_wire_name(""), None);
    }
}
