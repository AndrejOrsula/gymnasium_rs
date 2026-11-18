//! Shared provider-protocol layer of the Python backend: constructing,
//! version-gating, closing, and rendering a Python Gymnasium environment, and
//! converting its reset/step transitions into typed Rust values.
//!
//! # Private seam map
//!
//! The reset/step/info conversion each have ONE private owner:
//!
//! - `reset` — the reset call protocol: kwargs assembly (seed/options), the
//!   2-tuple output-shape rule, and reset-info extraction.
//! - `step` — the step output protocol: the 5-tuple output-shape rule and
//!   reward/terminated/truncated/info metadata extraction.
//! - `info` — info-dict conversion in both directions: Rust
//!   [`InfoValue`](crate::InfoValue) trees to Python dictionaries and
//!   provider info-dict extraction shared by the reset and step owners.
//!
//! This module keeps the session-level concerns every adapter shares:
//! construction ([`make_env`]/[`from_py_env`]) with its major-version gate,
//! build-failure cleanup, close, render dispatch, render-fps metadata, and
//! action validation.

mod action;
mod construction;
mod info;
mod lifecycle;
mod render;
mod reset;
mod step;

pub(crate) use action::validate_python_action;
pub(crate) use construction::{from_py_env, make_env};
pub(crate) use lifecycle::{close_env, close_on_build_error};
pub(crate) use render::{python_render_fps, render_env_output};
pub(crate) use reset::{call_reset, extract_reset_info};
pub(crate) use step::{expect_step_output, extract_step_metadata};

#[cfg(test)]
mod tests {
    #[test]
    fn identical_versions_do_not_mismatch() {
        assert!(!super::construction::gymnasium_major_version_mismatch(
            "1.3.0", "1.3.0"
        ));
    }

    #[test]
    fn minor_and_patch_drift_are_not_a_major_mismatch() {
        assert!(!super::construction::gymnasium_major_version_mismatch(
            "1.4.2", "1.3.0"
        ));
        assert!(!super::construction::gymnasium_major_version_mismatch(
            "1.3.0", "1.4.2"
        ));
    }

    #[test]
    fn major_drift_is_a_mismatch_in_either_direction() {
        assert!(super::construction::gymnasium_major_version_mismatch(
            "2.0.0", "1.3.0"
        ));
        assert!(super::construction::gymnasium_major_version_mismatch(
            "0.29.1", "1.3.0"
        ));
    }

    #[test]
    fn malformed_versions_compare_as_whole_strings() {
        assert!(!super::construction::gymnasium_major_version_mismatch(
            "dev", "dev"
        ));
        assert!(super::construction::gymnasium_major_version_mismatch(
            "dev", "1.3.0"
        ));
    }
}
