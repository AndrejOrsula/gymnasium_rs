//! Shared mechanics for scalar and vector episode statistics wrappers.
//!
//! Both wrappers are one recorder over a different number of lanes: the scalar keeps one pair of
//! counters, the vector one per lane. The counter arithmetic, the restore validation and the
//! refusal to replace a provider's `episode` entry live here once; [`Recorder`] names the wrapper,
//! and for the vector one the lane, in their errors.

use crate::env::Info;
use crate::{GymnasiumError, Result};
use num_traits::ToPrimitive;

/// Which recorder a check serves.
#[derive(Debug, Clone, Copy)]
pub(in crate::wrappers) enum Recorder {
    /// `RecordEpisodeStatistics`: one lane, errors carry no location.
    Scalar,
    /// `VectorRecordEpisodeStatistics`: errors name the lane.
    Lanes,
}

impl Recorder {
    /// The episode length after one more counted step, refusing an exhausted counter. `lane` is
    /// ignored by [`Recorder::Scalar`].
    pub(in crate::wrappers) fn next_length(self, length: u64, lane: usize) -> Result<u64> {
        length.checked_add(1).ok_or_else(|| {
            GymnasiumError::ValueError(match self {
                Self::Scalar => "RecordEpisodeStatistics episode length exhausted".to_string(),
                Self::Lanes => {
                    format!("VectorRecordEpisodeStatistics episode length exhausted at lane {lane}")
                }
            })
        })
    }

    /// Prove restored counters, lane by lane, before any is installed: a zero length cannot hold
    /// a non-zero or NaN return, which only a counted step can have accumulated.
    pub(in crate::wrappers) fn validate_counters(
        self,
        returns: &[f64],
        lengths: &[u64],
    ) -> Result<()> {
        for (lane, (&episode_return, &episode_length)) in returns.iter().zip(lengths).enumerate() {
            if episode_length == 0 && episode_return != 0.0 {
                return Err(GymnasiumError::ValueError(match self {
                    Self::Scalar => "RecordEpisodeStatistics episode length is zero but the \
                                     episode return is non-zero"
                        .to_string(),
                    Self::Lanes => format!(
                        "VectorRecordEpisodeStatistics lane {lane} episode length is zero but \
                         its episode return is non-zero"
                    ),
                }));
            }
        }
        Ok(())
    }

    /// Gymnasium refuses rather than replace a provider's own `episode` entry: fail when an
    /// episode ends on a step whose info already has one.
    pub(in crate::wrappers) fn refuse_existing_episode(self, has_episode: bool) -> Result<()> {
        if has_episode {
            return Err(GymnasiumError::ValueError(
                match self {
                    Self::Scalar => {
                        "RecordEpisodeStatistics cannot add `episode`: the step info already has it"
                    }
                    Self::Lanes => {
                        "VectorRecordEpisodeStatistics cannot add `episode`: the step infos \
                         already have it"
                    }
                }
                .to_string(),
            ));
        }
        Ok(())
    }
}

/// `episode_return` with a reward converted to `f64` added; an unavailable conversion contributes
/// `0.0`. Floating-point NaN and infinities convert successfully and stay in the accumulated
/// return. Both wrappers' `set_state` accept such a return back, so a snapshot taken after it
/// restores.
pub(in crate::wrappers) fn accumulated<R: ToPrimitive>(episode_return: f64, reward: &R) -> f64 {
    episode_return + reward.to_f64().unwrap_or(0.0)
}

#[must_use]
pub(in crate::wrappers) fn episode_info(episode_return: f64, episode_length: u64) -> Info {
    let mut episode = Info::new();
    episode.insert("r", episode_return);
    episode.insert("l", episode_length);
    episode
}
