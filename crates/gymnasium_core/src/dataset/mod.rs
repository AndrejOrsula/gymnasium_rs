//! Experimental trajectory recording and interchange utilities.
//!
//! This module is intentionally a data boundary, not a replay buffer or trainer. It records
//! reset observations and transitions into owned episode batches so downstream crates can decide
//! how to sample, prioritize, shard, or train on them.
//!
//! # Private seam map
//!
//! The dataset domain's cross-cutting concerns each have ONE private owner:
//!
//! - `validation` — the single structural-ingress rule set (tensor element
//!   counts, the final-observation pairing rule, cross-transition
//!   `validation::EpisodeContinuity`) consumed by serde deserialization via
//!   the wire-type `TryFrom` conversions here, the JSONL reader, the Arrow row
//!   scan, and recorder staging.
//! - `recorder` — the scalar/vector recorder facades and the per-worker
//!   stage-then-commit episode state machine; staging funds every check
//!   through `validation` before episode state mutates.
//! - `writer` — atomic file publication shared by the JSONL and Arrow writers.
//! - `threaded` — the opt-in writer adapter that moves another writer's
//!   serialization onto a worker thread behind a byte-budgeted queue.
//! - `finite_json` — single-pass admission of finite floats for both formats' JSON payloads.
//! - `jsonl`/`arrow` — the two interchange formats over the same validated
//!   domain records.
//!
//! This module keeps the public domain records (metadata, tensors, episodes,
//! batches, views) and their serde wire types.
//!
//! JSONL and Arrow JSON payloads reject non-finite floating-point values during serialization
//! instead of silently writing null. Arrow's native reward column preserves IEEE values.
//! Recorders retain the environment's original values; format admission belongs to writers.

use crate::{
    GymnasiumError, GymnasiumResult, Info, InfoValue,
    backend::{DType, TensorLike},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

#[cfg(feature = "arrow")]
mod arrow;
mod finite_json;
mod jsonl;
mod limits;
#[cfg(feature = "arrow")]
mod publish;
mod recorder;
mod threaded;
mod validation;
mod writer;

pub use crate::utils::error::{ActiveEpisodeLimit, DatasetLimit, DatasetLimitLocation};
#[cfg(feature = "arrow")]
pub use arrow::{
    ArrowColumnSummary, ArrowIpcSummary, ArrowIpcTrajectoryWriter, summarize_arrow_ipc,
    summarize_arrow_ipc_with_limits,
};
pub use jsonl::{
    JsonlRecordLocation, JsonlTrajectoryReader, JsonlTrajectoryRecord, JsonlTrajectoryWriter,
};
pub use limits::DatasetLimits;
pub use recorder::{ScalarTrajectoryRecorder, VectorTrajectoryRecorder};
pub use threaded::ThreadedTrajectoryWriter;
pub(crate) use validation::validate_tensor_element_count;
#[cfg(feature = "arrow")]
pub(crate) use validation::{EpisodeContinuity, validate_final_observation_rule};
pub use writer::TrajectoryWriter;

/// Validates a set of dataset output paths before any writer opens them.
///
/// Every destination parent must already be a trusted, stable, real directory;
/// missing parents, symlink/reparse ancestors, and ambiguous path aliases are
/// rejected. Existing targets are compared by filesystem identity (including
/// Windows short-name aliases), while
/// missing targets are compared by physical parent identity and a
/// platform-specific final-name policy. Unix accepts only ASCII missing names
/// and compares them case-insensitively; Windows rejects unresolved non-ASCII
/// names and known namespace/device/stream/short-name aliases. Windows
/// conservatively rejects every literal `~` path component. Filesystems with aliases
/// beyond these policies, such as some network mounts, are outside this
/// contract. Relative paths are resolved together from one current-directory
/// snapshot. Callers must keep validated parents stable until all outputs finish;
/// concurrent hostile directory changes remain outside this contract.
///
/// # Errors
///
/// Returns [`GymnasiumError::ValueError`] if a path contains `..`, a symlink or
/// reparse-point ancestor or final target, a parent that is missing or not a
/// directory, a missing final name the platform policy cannot compare, a
/// Windows alias form, an identity that cannot be inspected, or if two paths
/// resolve to the same target. Returns [`GymnasiumError::IoError`] if a
/// relative path is given and the current directory cannot be read.
pub fn preflight_output_paths(paths: &[&Path]) -> GymnasiumResult<()> {
    writer::preflight_output_paths(paths)
}

/// Pins output paths against one current-working-directory snapshot.
///
/// Relative paths are returned as absolute paths in the same order. This is
/// useful for operations that validate or open multiple outputs across later
/// stages: call [`preflight_output_paths`] with the returned paths before
/// opening any writer. No filesystem identity checks are performed here.
///
/// # Errors
///
/// Returns [`GymnasiumError::IoError`] if any path is relative and the current
/// directory cannot be read. On Windows, also returns
/// [`GymnasiumError::ValueError`] for a path using a namespace, device, stream,
/// short-name, or `~` alias form.
pub fn pin_output_paths(paths: &[&Path]) -> GymnasiumResult<Vec<PathBuf>> {
    writer::pin_output_paths(paths)
}

pub const DATASET_SCHEMA_VERSION: u32 = 1;

pub(crate) fn validate_dataset_metadata_version(
    metadata: &DatasetMetadata,
    line_number: Option<usize>,
) -> GymnasiumResult<()> {
    if metadata.schema_version() != DATASET_SCHEMA_VERSION {
        let location = line_number.map_or_else(String::new, |line| format!(" at line {line}"));
        return Err(GymnasiumError::ValueError(format!(
            "Unsupported dataset schema version {}{location}; expected {}",
            metadata.schema_version(),
            DATASET_SCHEMA_VERSION
        )));
    }
    Ok(())
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct DatasetMetadata {
    name: String,
    env_id: String,
    gymnasium_rs_version: String,
    package_version: Option<String>,
    created_unix_seconds: u64,
    schema_version: u32,
    tags: BTreeMap<String, String>,
}

impl DatasetMetadata {
    #[must_use]
    pub fn new(name: impl Into<String>, env_id: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            env_id: env_id.into(),
            gymnasium_rs_version: env!("CARGO_PKG_VERSION").to_string(),
            package_version: None,
            created_unix_seconds: current_unix_seconds(),
            schema_version: DATASET_SCHEMA_VERSION,
            tags: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn with_package_version(mut self, version: impl Into<String>) -> Self {
        self.package_version = Some(version.into());
        self
    }

    #[must_use]
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.insert(key.into(), value.into());
        self
    }

    #[must_use]
    pub fn with_tags<I, K, V>(mut self, tags: I) -> Self
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<String>,
    {
        self.tags.extend(
            tags.into_iter()
                .map(|(key, value)| (key.into(), value.into())),
        );
        self
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub fn gymnasium_rs_version(&self) -> &str {
        &self.gymnasium_rs_version
    }

    #[must_use]
    pub fn package_version(&self) -> Option<&str> {
        self.package_version.as_deref()
    }

    #[must_use]
    pub const fn created_unix_seconds(&self) -> u64 {
        self.created_unix_seconds
    }

    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    #[must_use]
    pub fn tags(&self) -> &BTreeMap<String, String> {
        &self.tags
    }
}

fn current_unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

#[derive(Clone, Copy, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AutoResetMode {
    #[default]
    None,
    NextStep,
    SameStep,
}

#[cfg(any(feature = "arrow", test))]
impl AutoResetMode {
    /// The serde `snake_case` name, for formats that store the mode as text
    /// outside serde (the Arrow `auto_reset_mode` column).
    pub(crate) const fn wire_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::NextStep => "next_step",
            Self::SameStep => "same_step",
        }
    }

    /// Inverse of [`Self::wire_name`]; `None` for any other text.
    pub(crate) fn from_wire_name(name: &str) -> Option<Self> {
        match name {
            "none" => Some(Self::None),
            "next_step" => Some(Self::NextStep),
            "same_step" => Some(Self::SameStep),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct RecorderOptions {
    info_filter: InfoFilter,
    auto_reset_mode: AutoResetMode,
    store_final_observation: bool,
    /// Maximum number of transitions retained in one active episode.
    max_active_episode_transitions: usize,
    /// Maximum deterministic logical bytes retained by one active episode.
    max_active_episode_bytes: usize,
}

impl Default for RecorderOptions {
    fn default() -> Self {
        Self {
            info_filter: InfoFilter::none(),
            auto_reset_mode: AutoResetMode::None,
            store_final_observation: true,
            max_active_episode_transitions: Self::DEFAULT_MAX_ACTIVE_EPISODE_TRANSITIONS,
            max_active_episode_bytes: Self::DEFAULT_MAX_ACTIVE_EPISODE_BYTES,
        }
    }
}

impl RecorderOptions {
    /// Safe finite default for one active episode's transition count.
    pub const DEFAULT_MAX_ACTIVE_EPISODE_TRANSITIONS: usize = 4_096;
    /// Safe finite default for one active episode's logical retained bytes.
    pub const DEFAULT_MAX_ACTIVE_EPISODE_BYTES: usize = 64 * 1024 * 1024;

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_info_filter(mut self, filter: InfoFilter) -> Self {
        self.info_filter = filter;
        self
    }

    #[must_use]
    pub const fn with_auto_reset_mode(mut self, mode: AutoResetMode) -> Self {
        self.auto_reset_mode = mode;
        self
    }

    #[must_use]
    pub const fn with_store_final_observation(mut self, enabled: bool) -> Self {
        self.store_final_observation = enabled;
        self
    }

    /// Bounds the number of transitions retained by an active episode.
    ///
    /// A zero value is accepted by this builder and rejects the first
    /// transition when recording, allowing callers to construct policy values
    /// without an infallible constructor. Use a positive value for recording.
    #[must_use]
    pub const fn with_max_active_episode_transitions(mut self, limit: usize) -> Self {
        self.max_active_episode_transitions = limit;
        self
    }

    /// Alias matching dataset reader terminology.
    #[must_use]
    pub const fn with_max_transitions_per_episode(self, limit: usize) -> Self {
        self.with_max_active_episode_transitions(limit)
    }

    /// Bounds the deterministic logical bytes retained by an active episode.
    ///
    /// The accounting includes tensor shape/value elements, retained info
    /// payloads, and transition/reset containers. It excludes allocator
    /// capacity and temporary staging allocations; a zero value rejects a
    /// reset before it can replace an existing active episode.
    #[must_use]
    pub const fn with_max_active_episode_bytes(mut self, limit: usize) -> Self {
        self.max_active_episode_bytes = limit;
        self
    }

    /// Alias using the shorter episode-byte terminology.
    #[must_use]
    pub const fn with_max_bytes_per_episode(self, limit: usize) -> Self {
        self.with_max_active_episode_bytes(limit)
    }

    #[must_use]
    pub const fn info_filter(&self) -> &InfoFilter {
        &self.info_filter
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn store_final_observation(&self) -> bool {
        self.store_final_observation
    }

    #[must_use]
    pub const fn max_active_episode_transitions(&self) -> usize {
        self.max_active_episode_transitions
    }

    #[must_use]
    pub const fn max_transitions_per_episode(&self) -> usize {
        self.max_active_episode_transitions()
    }

    #[must_use]
    pub const fn max_active_episode_bytes(&self) -> usize {
        self.max_active_episode_bytes
    }

    #[must_use]
    pub const fn max_bytes_per_episode(&self) -> usize {
        self.max_active_episode_bytes()
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct InfoFilter {
    key_paths: Option<BTreeSet<String>>,
    value_kinds: Option<BTreeSet<InfoValueKind>>,
}

impl InfoFilter {
    #[must_use]
    pub const fn all() -> Self {
        Self {
            key_paths: None,
            value_kinds: None,
        }
    }

    #[must_use]
    pub const fn none() -> Self {
        Self {
            key_paths: Some(BTreeSet::new()),
            value_kinds: Some(BTreeSet::new()),
        }
    }

    #[must_use]
    pub fn key_paths<I, S>(paths: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            key_paths: Some(paths.into_iter().map(Into::into).collect()),
            value_kinds: None,
        }
    }

    #[must_use]
    pub fn with_value_kinds<I>(mut self, kinds: I) -> Self
    where
        I: IntoIterator<Item = InfoValueKind>,
    {
        self.value_kinds = Some(kinds.into_iter().collect());
        self
    }

    #[must_use]
    pub fn filter(&self, info: &Info) -> Info {
        if self.keeps_everything() {
            return info.clone();
        }
        info.iter()
            .filter_map(|(key, value)| {
                let path = key.as_str();
                self.filter_value(path, value)
                    .map(|value| (key.clone(), value))
            })
            .collect()
    }

    /// [`Self::filter`] for an info the caller owns: a filter that keeps everything returns it
    /// unchanged instead of copying it.
    pub(crate) fn filter_owned(&self, info: Info) -> Info {
        if self.keeps_everything() {
            info
        } else {
            self.filter(&info)
        }
    }

    /// Whether no selector is set. Every path and kind is then allowed and every map is kept,
    /// empty or not, so filtering is the identity.
    fn keeps_everything(&self) -> bool {
        self.key_paths.is_none() && self.value_kinds.is_none()
    }

    fn filter_value(&self, path: &str, value: &InfoValue) -> Option<InfoValue> {
        if !self.path_allowed(path) {
            return None;
        }

        match value {
            InfoValue::Map(values) => {
                let filtered = values
                    .iter()
                    .filter_map(|(key, value)| {
                        // Only a key selector reads paths, so skip building them without one.
                        let child_path = if self.key_paths.is_some() {
                            format!("{path}.{key}")
                        } else {
                            String::new()
                        };
                        self.filter_value(&child_path, value)
                            .map(|value| (key.clone(), value))
                    })
                    .collect::<BTreeMap<_, _>>();

                // Path selection names leaves, so a map with no selected leaf beneath it carries
                // nothing, even when its own path is listed; only a map that is itself empty can
                // be a selected leaf.
                let keep_empty = self.kind_allowed(InfoValueKind::Map)
                    && (self.key_paths.is_none()
                        || (values.is_empty() && self.leaf_selected(path)));
                if filtered.is_empty() && !keep_empty {
                    None
                } else {
                    Some(InfoValue::Map(filtered))
                }
            }
            // Path selection names leaves: an ancestor of a selected path is traversed, never
            // kept whole.
            _ if !self.leaf_selected(path) => None,
            InfoValue::List(values) => {
                if !self.kind_allowed(InfoValueKind::List) {
                    return None;
                }
                Some(InfoValue::List(values.clone()))
            }
            _ if self.kind_allowed(InfoValueKind::from(value)) => Some(value.clone()),
            _ => None,
        }
    }

    /// Whether `path` itself is selected, rather than only lying above a selected path.
    fn leaf_selected(&self, path: &str) -> bool {
        self.key_paths
            .as_ref()
            .is_none_or(|paths| paths.contains(path))
    }

    fn path_allowed(&self, path: &str) -> bool {
        self.key_paths.as_ref().is_none_or(|paths| {
            paths.contains(path)
                || paths.iter().any(|allowed| {
                    allowed
                        .strip_prefix(path)
                        .is_some_and(|rest| rest.starts_with('.'))
                })
        })
    }

    fn kind_allowed(&self, kind: InfoValueKind) -> bool {
        self.value_kinds
            .as_ref()
            .is_none_or(|kinds| kinds.contains(&kind))
    }
}

#[derive(
    Clone, Copy, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq, PartialOrd, Ord,
)]
pub enum InfoValueKind {
    Null,
    Bool,
    I64,
    U64,
    F64,
    String,
    List,
    Map,
}

impl From<&InfoValue> for InfoValueKind {
    fn from(value: &InfoValue) -> Self {
        match value {
            InfoValue::Null => Self::Null,
            InfoValue::Bool(_) => Self::Bool,
            InfoValue::I64(_) => Self::I64,
            InfoValue::U64(_) => Self::U64,
            InfoValue::F64(_) => Self::F64,
            InfoValue::String(_) => Self::String,
            InfoValue::List(_) => Self::List,
            InfoValue::Map(_) => Self::Map,
        }
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(try_from = "TensorRecordWire<T>")]
pub struct TensorRecord<T> {
    shape: Vec<usize>,
    values: Vec<T>,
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

    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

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

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
pub struct ResetRecord<O> {
    observation: TensorRecord<O>,
    info: Info,
}

impl<O> ResetRecord<O> {
    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    #[must_use]
    pub const fn info(&self) -> &Info {
        &self.info
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(try_from = "TransitionWire<O, A, R>")]
pub struct Transition<O, A, R> {
    action: TensorRecord<A>,
    observation: TensorRecord<O>,
    reward: R,
    terminated: bool,
    truncated: bool,
    final_observation: Option<TensorRecord<O>>,
    info: Info,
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

#[derive(Clone, Copy, Debug)]
pub struct StepRecordRef<'a, OT, AT, R> {
    pub action: &'a AT,
    pub observation: &'a OT,
    pub reward: R,
    pub terminated: bool,
    pub truncated: bool,
    pub info: &'a Info,
}

impl<'a, OT, AT, R> StepRecordRef<'a, OT, AT, R> {
    #[must_use]
    pub const fn new(
        action: &'a AT,
        observation: &'a OT,
        reward: R,
        terminated: bool,
        truncated: bool,
        info: &'a Info,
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
    #[must_use]
    pub const fn action(&self) -> &TensorRecord<A> {
        &self.action
    }

    #[must_use]
    pub const fn observation(&self) -> &TensorRecord<O> {
        &self.observation
    }

    #[must_use]
    pub const fn reward(&self) -> &R {
        &self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    #[must_use]
    pub const fn final_observation(&self) -> Option<&TensorRecord<O>> {
        self.final_observation.as_ref()
    }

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
pub struct TransitionView<'a, O, A, R> {
    step_index: usize,
    observation: &'a TensorRecord<O>,
    action: &'a TensorRecord<A>,
    next_observation: &'a TensorRecord<O>,
    reward: &'a R,
    terminated: bool,
    truncated: bool,
    info: &'a Info,
}

impl<'a, O, A, R> TransitionView<'a, O, A, R> {
    /// Zero-based transition index within the episode.
    #[must_use]
    pub const fn step_index(&self) -> usize {
        self.step_index
    }

    /// Observation before the action was applied.
    #[must_use]
    pub const fn observation(&self) -> &'a TensorRecord<O> {
        self.observation
    }

    #[must_use]
    pub const fn action(&self) -> &'a TensorRecord<A> {
        self.action
    }

    /// Observation produced by the transition.
    ///
    /// For an autoreset transition this selects `final_observation`, when
    /// recorded, rather than a following episode's reset observation.
    #[must_use]
    pub const fn next_observation(&self) -> &'a TensorRecord<O> {
        self.next_observation
    }

    #[must_use]
    pub const fn reward(&self) -> &'a R {
        self.reward
    }

    #[must_use]
    pub const fn terminated(&self) -> bool {
        self.terminated
    }

    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }

    #[must_use]
    pub const fn info(&self) -> &'a Info {
        self.info
    }
}

#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq)]
#[serde(try_from = "EpisodeWire<O, A, R>")]
pub struct Episode<O, A, R> {
    worker_index: Option<usize>,
    auto_reset_mode: AutoResetMode,
    reset: ResetRecord<O>,
    transitions: Vec<Transition<O, A, R>>,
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
    #[must_use]
    pub const fn worker_index(&self) -> Option<usize> {
        self.worker_index
    }

    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    #[must_use]
    pub const fn reset(&self) -> &ResetRecord<O> {
        &self.reset
    }

    #[must_use]
    pub fn transitions(&self) -> &[Transition<O, A, R>] {
        &self.transitions
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.transitions.len()
    }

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
    pub fn iter(&self) -> TransitionViewIter<'_, O, A, R> {
        self.view().transitions()
    }
}

/// Borrowed view of a recorded episode.
#[derive(Clone, Copy, Debug)]
pub struct EpisodeView<'a, O, A, R> {
    episode: &'a Episode<O, A, R>,
}

impl<'a, O, A, R> EpisodeView<'a, O, A, R> {
    #[must_use]
    pub const fn worker_index(self) -> Option<usize> {
        self.episode.worker_index()
    }

    #[must_use]
    pub const fn auto_reset_mode(self) -> AutoResetMode {
        self.episode.auto_reset_mode()
    }

    #[must_use]
    pub const fn reset(self) -> &'a ResetRecord<O> {
        self.episode.reset()
    }

    /// Iterate over zero-copy state/action/next-state transition views.
    #[must_use]
    pub const fn transitions(self) -> TransitionViewIter<'a, O, A, R> {
        TransitionViewIter {
            episode: self.episode,
            next_index: 0,
        }
    }

    #[must_use]
    pub fn len(self) -> usize {
        self.episode.len()
    }

    #[must_use]
    pub fn is_empty(self) -> bool {
        self.episode.is_empty()
    }
}

impl<'a, O, A, R> IntoIterator for EpisodeView<'a, O, A, R> {
    type IntoIter = TransitionViewIter<'a, O, A, R>;
    type Item = TransitionView<'a, O, A, R>;

    fn into_iter(self) -> Self::IntoIter {
        self.transitions()
    }
}

/// Iterator returned by [`EpisodeView::transitions`].
#[derive(Clone, Debug)]
pub struct TransitionViewIter<'a, O, A, R> {
    episode: &'a Episode<O, A, R>,
    next_index: usize,
}

impl<'a, O, A, R> Iterator for TransitionViewIter<'a, O, A, R> {
    type Item = TransitionView<'a, O, A, R>;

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
impl<O, A, R> std::iter::FusedIterator for TransitionViewIter<'_, O, A, R> {}

impl<'a, O, A, R> IntoIterator for &'a Episode<O, A, R> {
    type IntoIter = TransitionViewIter<'a, O, A, R>;
    type Item = TransitionView<'a, O, A, R>;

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
    metadata: DatasetMetadata,
    episodes: Vec<Episode<O, A, R>>,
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
    #[must_use]
    pub const fn new(metadata: DatasetMetadata, episodes: Vec<Episode<O, A, R>>) -> Self {
        Self { metadata, episodes }
    }

    #[must_use]
    pub const fn metadata(&self) -> &DatasetMetadata {
        &self.metadata
    }

    #[must_use]
    pub fn episodes(&self) -> &[Episode<O, A, R>] {
        &self.episodes
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Episode<O, A, R>> {
        self.episodes.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }
}

impl<'a, O, A, R> IntoIterator for &'a TrajectoryBatch<O, A, R> {
    type IntoIter = std::slice::Iter<'a, Episode<O, A, R>>;
    type Item = &'a Episode<O, A, R>;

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
