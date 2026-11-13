//! Telemetry event contract for the `gymnasium_rs` workspace.
//!
//! This module owns the workspace-wide convention for operational diagnostics
//! emitted through [`tracing`]. It is a documented, schema-tested contract
//! over the existing emission sites — not a telemetry runtime: it adds no
//! subscriber, exporter, metrics layer, or propagation machinery.
//!
//! # Transport and ownership
//!
//! Libraries emit `tracing` spans and events but never install subscribers;
//! process boundaries (the CLI, downstream applications) own filtering,
//! formatting, and export. Telemetry is always advisory: every mandatory
//! failure travels the `Result` error path, and ERROR-level events only
//! duplicate such failures for diagnostics (see Severity for the one
//! drop-time exception). A disabled, missing, or
//! misconfigured subscriber must never change behavior or hide an error.
//!
//! The CLI writes telemetry to stderr under `RUST_LOG`; stdout remains
//! machine-consumed command/terminal protocol and never carries telemetry.
//!
//! # Stable names
//!
//! Span names use dot-separated `gymnasium.<area>.<operation>` identifiers.
//! Field names are `snake_case`. Renaming, removing, or retyping a stable
//! span or field is a breaking schema change (see Versioning).
//!
//! Lifecycle spans (INFO) delimit one externally meaningful unit of work and
//! are the schema-tested correlation roots. Each records
//! [`RUN_ID_FIELD`] and [`TELEMETRY_SCHEMA_FIELD`] in addition to the listed
//! required fields:
//!
//! | Span | Required fields |
//! | --- | --- |
//! | `gymnasium.cli.command` | `command` |
//! | `gymnasium.rollout.record` | `execution`, `requested_steps`, `seed` (+ `num_envs`, `auto_reset_mode` for vector execution); `environment_id` after successful ID lookup |
//! | `gymnasium.rollout.record_to` | the `gymnasium.rollout.record` fields + `episodes_per_chunk` |
//! | `gymnasium.tui.session` | `output`, `mode`, `tile_count` |
//!
//! Diagnostic spans (DEBUG) — `gymnasium.registry.construct`,
//! `gymnasium.native.construct`, `gymnasium.python.construct` — describe
//! internal operations. They carry no run ID of their own: when they matter
//! for correlation they run nested inside a lifecycle span, and library
//! defaults where no lifecycle span exists (plain environment construction
//! and stepping) stay run-ID-free by design.
//!
//! Native construction and recorded-rollout spans declare `environment_id`
//! without an initial value. The existing catalog lookup records its canonical
//! public row ID and its complete resolved `environment_options` map when it succeeds, including when a later operation fails.
//! Spans created before admission retain their lifecycle correlation when lookup
//! fails, but have no `environment_id` value. Subscribers must capture span updates;
//! the ID is not necessarily present when a span is first created. Registry
//! construction already has an admitted spec and records its canonical ID.
//! Python construction records only the declared render-mode category: `none`,
//! `human`, `rgb_array`, `ansi`, `scene`, or `other`.
//!
//! # Versioning
//!
//! [`TELEMETRY_SCHEMA_VERSION`] identifies the event schema and is recorded
//! on every lifecycle span as the [`TELEMETRY_SCHEMA_FIELD`] field, so any
//! captured stream is self-describing. The version bumps when a stable span
//! or field is renamed, removed, retyped, or changes meaning. Purely
//! additive fields and spans do not bump it.
//!
//! Version 2 admits canonical native IDs after lookup instead of recording raw
//! inputs, removes Python construction IDs, dataset metadata `env_id`, registry
//! `entry_point`, and provider-version string fields, and classifies custom
//! Python render modes as `other`. Original provider arguments, dataset metadata
//! and mandatory error results are unchanged. Version 1 consumers that require
//! those fields or only inspect initial span attributes must migrate.
//!
//! Version 3 identifies native environments by public row ID plus `environment_options`.
//! Options contain only catalog-declared names and values, including defaults; the map is
//! recorded as a debug object field. Unknown input and arbitrary parameter maps are excluded.
//!
//! # Run correlation
//!
//! One fresh [`RunId`] is generated per lifecycle unit — one CLI invocation,
//! one recorded rollout operation, one TUI session — and recorded on that
//! unit's lifecycle span as [`RUN_ID_FIELD`]. Nested units keep their own
//! IDs (a CLI-driven rollout has both the command's and the rollout's);
//! relating them is the subscriber-visible span hierarchy, which is all the
//! state this contract relies on. Run IDs are 128-bit process-entropy values
//! and never participate in environment seeding or sampling streams.
//!
//! # Severity
//!
//! - ERROR: the operation failed; the same failure is delivered on the
//!   mandatory `Result` path. Telemetry is never the only carrier, with one
//!   exception: best-effort cleanup in a `Drop` guard has no `Result` path, so
//!   a close failure there (after an earlier error already returned) is
//!   reported only as an ERROR event.
//! - WARN: degraded-but-continuing behavior or provider-supplied anomalies.
//! - INFO: lifecycle boundaries and completion summaries.
//! - DEBUG: construction, validation, and IO diagnostics.
//! - TRACE: high-frequency per-call diagnostics; still payload-free.
//!
//! # Cardinality
//!
//! Categorical fields use closed enumerations, admitted canonical registry IDs,
//! or compile-time Rust type names. Unknown IDs, aliases supplied by callers,
//! arbitrary dataset metadata, entry points, custom render-mode text and
//! provider-supplied version strings are not categorical fields. Do not truncate
//! or hash arbitrary text to disguise its unbounded cardinality.
//!
//! Counts, seeds and run IDs are explicit numerical/correlation fields; their
//! number of distinct values is not bounded by a small per-process catalog.
//! They are not metric labels. Metric-name-like values must respect the dataset
//! ingress 256-series bound. Filesystem paths, provider versions and error text
//! may appear in `path`/`error`/message diagnostics, never as aggregation keys.
//! Registered IDs can also grow with application registrations; this convention
//! is an admission policy, not a total telemetry storage or process-memory bound.
//!
//! # Privacy
//!
//! Per-transition payloads never appear as telemetry fields: observations,
//! actions, rewards, infos, terminal observations, and render frames stay in
//! the dataset/record path. [`FORBIDDEN_TELEMETRY_FIELDS`] is the tested
//! deny-list of payload field names; schema tests sweep every captured field
//! against it and pin the exact field vocabulary of the lifecycle spans.
//!
//! # Consumer gate
//!
//! Metrics layers, exporters, and trace propagation are deliberately absent.
//! They may only be added once a real consumer and a bounded field policy
//! exist; this module then owns their field budget.

use std::fmt::{self, Display};

/// Version of the telemetry event schema described in this module.
///
/// Recorded on every lifecycle span as [`TELEMETRY_SCHEMA_FIELD`]. Bumps on
/// breaking changes to stable span/field names, types, or meaning; additive
/// changes keep the version.
pub const TELEMETRY_SCHEMA_VERSION: u32 = 3;

/// Field name carrying [`TELEMETRY_SCHEMA_VERSION`] on lifecycle spans.
pub const TELEMETRY_SCHEMA_FIELD: &str = "telemetry_schema";

/// Field name carrying the [`RunId`] of a lifecycle unit on its span.
pub const RUN_ID_FIELD: &str = "run_id";

/// Per-transition payload field names that must never appear in telemetry.
///
/// Schema tests sweep every captured span and event field name against this
/// deny-list. The normative rule is broader than the list: no field may carry
/// observation, action, reward, info, or rendered-frame payloads under any
/// name.
pub const FORBIDDEN_TELEMETRY_FIELDS: &[&str] = &[
    "observation",
    "observations",
    "final_observation",
    "final_observations",
    "obs",
    "action",
    "actions",
    "reward",
    "rewards",
    "info",
    "infos",
    "final_info",
    "final_infos",
    "terminated",
    "truncated",
    "terminations",
    "truncations",
    "render_frame",
    "frame",
    "pixels",
    "state",
];

/// Correlation identifier of one telemetry lifecycle unit.
///
/// One `RunId` is generated per CLI invocation, recorded rollout operation,
/// or TUI session and recorded on that unit's lifecycle span as
/// [`RUN_ID_FIELD`]. Displays as exactly 32 lowercase hexadecimal digits.
///
/// Generation draws 128 bits from the thread-local entropy source and is
/// intentionally independent of every seeded RNG stream: creating run IDs
/// can never perturb environment seeding, sampling, or recorded datasets.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct RunId(u128);

impl RunId {
    /// Generates a fresh process-entropy run ID.
    #[must_use]
    pub fn generate() -> Self {
        Self(rand::random())
    }

    /// Rebuilds a run ID from its raw value (deterministic tests, replay).
    #[must_use]
    pub const fn from_raw(value: u128) -> Self {
        Self(value)
    }

    /// Returns the raw 128-bit value.
    #[must_use]
    pub const fn as_raw(self) -> u128 {
        self.0
    }
}

impl Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:032x}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_version_is_pinned_and_recorded_under_stable_field_names() {
        assert_eq!(TELEMETRY_SCHEMA_VERSION, 3);
        assert_eq!(TELEMETRY_SCHEMA_FIELD, "telemetry_schema");
        assert_eq!(RUN_ID_FIELD, "run_id");
    }

    #[test]
    fn run_id_displays_as_32_lowercase_hex_digits() {
        let rendered = RunId::from_raw(0x00ab_cdef_0123_4567_89ab_cdef_0123_4567).to_string();
        assert_eq!(rendered, "00abcdef0123456789abcdef01234567");
        assert_eq!(rendered.len(), 32);

        let generated = RunId::generate().to_string();
        assert_eq!(generated.len(), 32);
        assert!(
            generated
                .chars()
                .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()),
            "run ID must be lowercase hex: {generated}"
        );
    }

    #[test]
    fn run_id_round_trips_raw_values_and_distinguishes_generated_units() {
        let raw = 0x1234_5678_9abc_def0_1234_5678_9abc_def0_u128;
        assert_eq!(RunId::from_raw(raw).as_raw(), raw);
        assert_eq!(RunId::from_raw(raw), RunId::from_raw(raw));

        // 128-bit entropy: two lifecycle units never share an ID in practice.
        assert_ne!(RunId::generate(), RunId::generate());
    }

    #[test]
    fn payload_deny_list_covers_transition_payload_families() {
        for family in [
            "observation",
            "action",
            "reward",
            "info",
            "final_observation",
            "final_info",
            "frame",
        ] {
            assert!(
                FORBIDDEN_TELEMETRY_FIELDS.contains(&family),
                "deny-list must cover payload family '{family}'"
            );
        }
        // The deny-list stays exact-match and lowercase so schema tests can
        // sweep captured field names without normalization surprises.
        for name in FORBIDDEN_TELEMETRY_FIELDS {
            assert_eq!(*name, name.to_ascii_lowercase());
        }
    }
}
