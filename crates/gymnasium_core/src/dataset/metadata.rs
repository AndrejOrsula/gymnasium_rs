use crate::{GymnasiumError, GymnasiumResult, Info, InfoValue};
use std::collections::{BTreeMap, BTreeSet};
use std::time::{SystemTime, UNIX_EPOCH};

/// Current version of the serialized dataset metadata schema.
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

/// Identifies a dataset and records its schema, producer versions, creation time, and tags.
///
/// Deserialization ignores unknown keys, so files from a newer writer stay readable; a
/// misspelled key is therefore dropped, not rejected.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct DatasetMetadata {
    name: String,
    #[serde(flatten)]
    identity: crate::EnvIdentity,
    gymnasium_rs_version: String,
    package_version: Option<String>,
    created_unix_seconds: u64,
    pub(super) schema_version: u32,
    tags: BTreeMap<String, String>,
}

impl DatasetMetadata {
    /// Creates metadata with the current crate and schema versions, current Unix time, and no tags.
    ///
    /// `package_version` starts unset; use [`Self::with_package_version`] when recording a
    /// producer package version.
    #[must_use]
    pub fn new(name: impl Into<String>, env_id: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            identity: crate::EnvIdentity::new(env_id, BTreeMap::new()),
            gymnasium_rs_version: env!("CARGO_PKG_VERSION").to_string(),
            package_version: None,
            created_unix_seconds: current_unix_seconds(),
            schema_version: DATASET_SCHEMA_VERSION,
            tags: BTreeMap::new(),
        }
    }

    /// Records the version of the package that produced the dataset.
    #[must_use]
    pub fn with_package_version(mut self, version: impl Into<String>) -> Self {
        self.package_version = Some(version.into());
        self
    }

    /// Adds or replaces one metadata tag by key.
    #[must_use]
    pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.tags.insert(key.into(), value.into());
        self
    }

    /// Adds or replaces metadata tags by key.
    ///
    /// If an input key already exists, the supplied value replaces its previous value.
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

    /// Returns the dataset name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Returns the registered environment identifier.
    #[must_use]
    pub fn env_id(&self) -> &str {
        self.identity.id()
    }

    /// Records a public environment identity, including resolved options.
    /// The catalog supplies the validated combination and fills its defaults.
    #[must_use]
    pub fn with_identity(mut self, identity: crate::EnvIdentity) -> Self {
        self.identity = identity;
        self
    }

    /// Returns the resolved environment identity, including its options.
    #[must_use]
    pub const fn identity(&self) -> &crate::EnvIdentity {
        &self.identity
    }

    /// Returns the resolved environment options recorded in the identity.
    #[must_use]
    pub const fn options(&self) -> &BTreeMap<String, String> {
        self.identity.options()
    }

    /// Returns the gymnasium-rs version that wrote the dataset.
    #[must_use]
    pub fn gymnasium_rs_version(&self) -> &str {
        &self.gymnasium_rs_version
    }

    /// Returns the producer package version, if one was recorded.
    #[must_use]
    pub fn package_version(&self) -> Option<&str> {
        self.package_version.as_deref()
    }

    /// Returns the creation time as seconds since the Unix epoch.
    #[must_use]
    pub const fn created_unix_seconds(&self) -> u64 {
        self.created_unix_seconds
    }

    /// Returns the serialized dataset schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Returns the dataset's tags in key order.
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

/// Describes the environment auto-reset behavior recorded for an episode.
#[derive(Clone, Copy, Debug, Default, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum AutoResetMode {
    /// Episodes are recorded without automatic environment resets.
    #[default]
    None,
    /// The environment resets on the step after a terminal transition.
    NextStep,
    /// The environment resets on the same step as a terminal transition.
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

/// Controls info retention, reset metadata, final observations, and active-episode limits.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(default)]
pub struct RecorderOptions {
    pub(super) info_filter: InfoFilter,
    pub(super) auto_reset_mode: AutoResetMode,
    pub(super) store_final_observation: bool,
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

    /// Returns the default recorder policy: no info values, no auto-reset, and final observations
    /// retained, with finite transition and byte limits for each active episode.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the info values retained when recording reset and transition metadata.
    #[must_use]
    pub fn with_info_filter(mut self, filter: InfoFilter) -> Self {
        self.info_filter = filter;
        self
    }

    /// Sets the auto-reset behavior recorded for each episode; defaults to [`AutoResetMode::None`].
    #[must_use]
    pub const fn with_auto_reset_mode(mut self, mode: AutoResetMode) -> Self {
        self.auto_reset_mode = mode;
        self
    }

    /// Sets whether a transition stores its final observation; enabled by default.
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

    /// Returns the info filter applied to reset and transition metadata.
    #[must_use]
    pub const fn info_filter(&self) -> &InfoFilter {
        &self.info_filter
    }

    /// Returns the auto-reset behavior stored in each episode.
    #[must_use]
    pub const fn auto_reset_mode(&self) -> AutoResetMode {
        self.auto_reset_mode
    }

    /// Returns whether terminal transitions retain their final observation.
    #[must_use]
    pub const fn store_final_observation(&self) -> bool {
        self.store_final_observation
    }

    /// Returns the transition limit for one active episode.
    #[must_use]
    pub const fn max_active_episode_transitions(&self) -> usize {
        self.max_active_episode_transitions
    }

    /// Returns the transition limit using dataset reader terminology.
    #[must_use]
    pub const fn max_transitions_per_episode(&self) -> usize {
        self.max_active_episode_transitions()
    }

    /// Returns the logical byte limit for one active episode.
    #[must_use]
    pub const fn max_active_episode_bytes(&self) -> usize {
        self.max_active_episode_bytes
    }

    /// Returns the episode byte limit using the shorter terminology.
    #[must_use]
    pub const fn max_bytes_per_episode(&self) -> usize {
        self.max_active_episode_bytes()
    }
}

/// Selects retained info values by dotted key path and value kind.
#[derive(Clone, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq)]
pub struct InfoFilter {
    key_paths: Option<BTreeSet<String>>,
    value_kinds: Option<BTreeSet<InfoValueKind>>,
}

impl InfoFilter {
    /// Keeps every info key and value kind.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            key_paths: None,
            value_kinds: None,
        }
    }

    /// Drops every info key and value.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            key_paths: Some(BTreeSet::new()),
            value_kinds: Some(BTreeSet::new()),
        }
    }

    /// Keeps leaves at the selected dotted key paths and their ancestor maps.
    ///
    /// A path such as `episode.stats.score` selects that leaf. Ancestor maps are traversed to
    /// reach it, but are not retained as whole values. An empty path list keeps no values.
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

    /// Restricts retained leaves to the selected value kinds.
    ///
    /// When combined with [`Self::key_paths`], a leaf must satisfy both selectors. Map values are
    /// traversed to reach matching descendants.
    #[must_use]
    pub fn with_value_kinds<I>(mut self, kinds: I) -> Self
    where
        I: IntoIterator<Item = InfoValueKind>,
    {
        self.value_kinds = Some(kinds.into_iter().collect());
        self
    }

    /// Returns a recursively filtered copy of `info`.
    ///
    /// A value is retained only when its dotted path and value kind are selected. Ancestor maps
    /// are kept only when they contain a retained descendant; empty maps can be selected as leaves.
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
            InfoValue::Null
            | InfoValue::Bool(_)
            | InfoValue::I64(_)
            | InfoValue::U64(_)
            | InfoValue::F64(_)
            | InfoValue::String(_)
            | InfoValue::List(_)
                if !self.leaf_selected(path) =>
            {
                None
            }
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

/// Categories of [`InfoValue`] values that an [`InfoFilter`] can retain.
#[derive(
    Clone, Copy, Debug, serde::Deserialize, serde::Serialize, PartialEq, Eq, PartialOrd, Ord,
)]
pub enum InfoValueKind {
    /// Null value.
    Null,
    /// Boolean value.
    Bool,
    /// Signed 64-bit integer value.
    I64,
    /// Unsigned 64-bit integer value.
    U64,
    /// 64-bit floating-point value.
    F64,
    /// String value.
    String,
    /// List value.
    List,
    /// Map value.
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
