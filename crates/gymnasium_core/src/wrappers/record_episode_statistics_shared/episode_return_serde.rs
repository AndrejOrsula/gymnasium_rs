//! Serde adapters for episode-return snapshots.

mod episode_return;
use episode_return::EpisodeReturn;

pub(in crate::wrappers) mod lanes;
pub(in crate::wrappers) mod single;
