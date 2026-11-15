//! The scalar and vector rollout configs.

use std::collections::BTreeMap;

use gymnasium_core::{DatasetMetadata, EnvSpec, InfoValue, RenderMode, VectorAutoResetMode};

use super::metadata::{self, NativeRolloutMetadata};

/// Construction config for a recorded scalar rollout over a Rust-native environment.
#[derive(Clone, Debug)]
pub struct NativeRolloutConfig {
    env_id: String,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
}

impl NativeRolloutConfig {
    /// Create a rollout config for `env_id` with the requested step limit.
    #[must_use]
    pub fn new(env_id: impl Into<String>, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            steps,
            seed: 0,
            render_mode: RenderMode::None,
            metadata_name: "gymnasium_native_rollout".to_string(),
            tags: vec![
                ("schema".to_string(), "experimental".to_string()),
                ("env_source".to_string(), "rust".to_string()),
            ],
            params: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied before the environment exists.
    ///
    /// The recorder writes nonempty overrides to the `env_params` metadata tag using canonical
    /// field names and schema order. Explicit defaults are included; aliases use the schema's
    /// map assignment order. A caller-supplied final `env_params` tag must match that summary,
    /// or recording fails before constructing the environment or invoking observers/writers.
    /// This replaces the previous map, including when `params` is empty.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Dataset metadata for a rollout of the constructed instance `spec`.
    pub(super) fn metadata(&self, spec: &EnvSpec, params_tag: &str) -> DatasetMetadata {
        metadata::metadata_from_spec(self, spec, params_tag)
    }
}

/// Construction config for a recorded vector rollout over Rust-native environments.
#[derive(Clone, Debug)]
pub struct NativeVectorRolloutConfig {
    env_id: String,
    num_envs: usize,
    steps: u64,
    seed: u64,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    metadata_name: String,
    tags: Vec<(String, String)>,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
}

impl NativeVectorRolloutConfig {
    /// Create a vector rollout config for `env_id`, lane count, and step limit.
    #[must_use]
    pub fn new(env_id: impl Into<String>, num_envs: usize, steps: u64) -> Self {
        Self {
            env_id: env_id.into(),
            num_envs,
            steps,
            seed: 0,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
            metadata_name: "gymnasium_native_vector_rollout".to_string(),
            tags: vec![
                ("schema".to_string(), "experimental".to_string()),
                ("env_source".to_string(), "rust".to_string()),
                ("rollout_kind".to_string(), "vector".to_string()),
            ],
            params: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied to every lane before it exists.
    ///
    /// The recorder writes nonempty overrides to the `env_params` metadata tag using canonical
    /// field names and schema order. Explicit defaults are included; aliases use the schema's
    /// map assignment order. A caller-supplied final `env_params` tag must match that summary,
    /// or recording fails before constructing any lane or invoking observers/writers.
    /// This replaces the previous map, including when `params` is empty.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Select how completed vector lanes are reset during recording.
    #[must_use]
    pub const fn with_auto_reset_mode(mut self, auto_reset_mode: VectorAutoResetMode) -> Self {
        self.auto_reset_mode = auto_reset_mode;
        self
    }

    /// Return the number of vector environment lanes.
    #[must_use]
    pub const fn num_envs(&self) -> usize {
        self.num_envs
    }

    /// Return the configured lane auto-reset policy.
    #[must_use]
    pub const fn auto_reset_mode(&self) -> VectorAutoResetMode {
        self.auto_reset_mode
    }

    /// Dataset metadata for a rollout of the constructed instance `spec`, tagged with the lane
    /// count and auto-reset mode.
    pub(super) fn metadata(&self, spec: &EnvSpec, params_tag: &str) -> DatasetMetadata {
        metadata::metadata_from_spec(self, spec, params_tag)
            .with_tag("num_envs", self.num_envs().to_string())
            .with_tag("auto_reset_mode", self.auto_reset_mode().as_str())
    }
}

/// The builders, getters, and metadata view both rollout configs share, written once. Each
/// config keeps its own fields (same names) so its `Debug` output and layout stay its own.
macro_rules! rollout_config_common {
    ($($config:ty),+ $(,)?) => {
        $(
            impl $config {
                /// Construction-time parameter overrides carried by this config.
                #[must_use]
                pub const fn params(&self) -> &BTreeMap<String, InfoValue> {
                    &self.params
                }

                crate::catalog::options::row_option_builders!();

                /// Set the seed used for environment construction and action sampling.
                #[must_use]
                pub const fn with_seed(mut self, seed: u64) -> Self {
                    self.seed = seed;
                    self
                }

                /// Select the environment render mode used during the rollout.
                #[must_use]
                pub fn with_render_mode(mut self, render_mode: RenderMode) -> Self {
                    self.render_mode = render_mode;
                    self
                }

                /// Set the dataset metadata name recorded with the rollout.
                #[must_use]
                pub fn with_metadata_name(mut self, metadata_name: impl Into<String>) -> Self {
                    self.metadata_name = metadata_name.into();
                    self
                }

                /// Append one key-value pair to the dataset metadata tags.
                #[must_use]
                pub fn with_tag(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
                    self.tags.push((key.into(), value.into()));
                    self
                }

                /// Append key-value pairs to the dataset metadata tags.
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

                /// Return the selected environment ID or alias.
                #[must_use]
                pub fn env_id(&self) -> &str {
                    &self.env_id
                }

                /// Return the maximum number of rollout steps.
                #[must_use]
                pub const fn steps(&self) -> u64 {
                    self.steps
                }

                /// Return the seed used for action sampling.
                #[must_use]
                pub const fn seed(&self) -> u64 {
                    self.seed
                }

                /// Return the configured environment render mode.
                #[must_use]
                pub const fn render_mode(&self) -> &RenderMode {
                    &self.render_mode
                }

                /// Return the dataset metadata name.
                #[must_use]
                pub fn metadata_name(&self) -> &str {
                    &self.metadata_name
                }

                /// Return the dataset metadata tags in insertion order.
                #[must_use]
                pub fn tags(&self) -> &[(String, String)] {
                    &self.tags
                }
            }

            impl NativeRolloutMetadata for $config {
                fn metadata_name(&self) -> &str {
                    self.metadata_name()
                }

                fn tags(&self) -> &[(String, String)] {
                    self.tags()
                }

                fn params(&self) -> &BTreeMap<String, InfoValue> {
                    self.params()
                }
            }
        )+
    };
}

rollout_config_common!(NativeRolloutConfig, NativeVectorRolloutConfig);
