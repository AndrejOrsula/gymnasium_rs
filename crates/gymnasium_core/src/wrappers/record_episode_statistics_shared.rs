//! Shared mechanics for scalar and vector episode statistics wrappers.

#[cfg(feature = "serde")]
pub(super) mod episode_return_serde;
mod recorder;

pub(in crate::wrappers) use recorder::{Recorder, accumulated, episode_info};
