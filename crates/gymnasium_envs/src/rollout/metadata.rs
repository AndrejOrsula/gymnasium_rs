//! Dataset provenance: the recorded parameter tag, dataset metadata, and recorder policy shared
//! by every rollout door.

use gymnasium_core::{
    AutoResetMode, DatasetMetadata, EnvSpec, GymnasiumError, GymnasiumResult, InfoValue,
    ParamSchema, VectorAutoResetMode,
};
use std::collections::BTreeMap;

/// The metadata-bearing part both rollout configs share.
pub(super) trait NativeRolloutMetadata {
    fn metadata_name(&self) -> &str;
    fn tags(&self) -> &[(String, String)];
    fn params(&self) -> &BTreeMap<String, InfoValue>;
}

/// Admit provenance before constructing an environment or emitting any observations/chunks.
pub(super) fn recorded_params_tag<C: NativeRolloutMetadata>(
    cfg: &C,
    schema: &ParamSchema,
) -> GymnasiumResult<String> {
    use gymnasium_core::ParamWritePolicy;

    use std::fmt::Write as _;

    let mut values = schema.default_values();
    schema.apply_map(&mut values, cfg.params(), ParamWritePolicy::AllowStatic)?;
    let mut summary = String::new();
    let mut has_entry = false;
    for (field, value) in schema.fields().iter().zip(values) {
        if cfg.params().keys().any(|name| field.matches(name)) {
            if has_entry {
                summary.push(',');
            }
            write!(summary, "{}={}", field.name, field.format(value))
                .expect("writing to a String cannot fail");
            has_entry = true;
        }
    }
    // DatasetMetadata gives duplicate tags their final value; preserve that behavior.
    if let Some((_, supplied)) = cfg.tags().iter().rev().find(|(key, _)| key == "env_params")
        && supplied != &summary
    {
        return Err(GymnasiumError::InvalidConfigError(
            "Recorded env_params tag must match the canonical construction parameter overrides"
                .to_string(),
        ));
    }
    Ok(summary)
}

/// Starting capacity for a rollout's step buffer.
///
/// The requested step count is caller-supplied and unbounded, and an episode can
/// end early, so this is a bounded starting hint rather than an exact size. It
/// avoids the first handful of reallocations without letting a large request
/// reserve a large buffer up front.
#[must_use]
pub(super) fn step_capacity_hint(steps: u64) -> usize {
    const MAX_HINT: u64 = 1024;
    usize::try_from(steps.min(MAX_HINT)).unwrap_or(0)
}

#[must_use]
pub(super) fn metadata_from_spec<C>(cfg: &C, spec: &EnvSpec, params_tag: &str) -> DatasetMetadata
where
    C: NativeRolloutMetadata,
{
    let mut metadata = DatasetMetadata::new(cfg.metadata_name(), spec.id())
        .with_identity(spec.identity().clone())
        .with_tags(cfg.tags().to_vec());
    if !params_tag.is_empty() {
        metadata = metadata.with_tag("env_params", params_tag);
    }
    if let Some(version) = spec.package_version() {
        metadata = metadata.with_package_version(version);
    }
    metadata
}

#[must_use]
pub(super) const fn dataset_auto_reset_mode(mode: VectorAutoResetMode) -> AutoResetMode {
    match mode {
        VectorAutoResetMode::NextStep => AutoResetMode::NextStep,
        VectorAutoResetMode::SameStep => AutoResetMode::SameStep,
        VectorAutoResetMode::Disabled => AutoResetMode::None,
    }
}
