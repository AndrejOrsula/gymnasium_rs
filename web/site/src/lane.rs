//! One lane of a [`Swarm`](crate::Swarm): its seed, action stream and statistics. The lane's
//! environment state lives in the swarm's host batch.

use gymnasium::envs::FlappyFeaturesV1;

use crate::Transition;
use crate::controller::Memory;
use crate::rng::SplitMix64;

pub(crate) struct Lane {
    /// Seed of the lane's environment and of its random actions, restored by
    /// [`Swarm::reset`](crate::Swarm::reset).
    pub(crate) seed: u64,
    pub(crate) rng: SplitMix64,
    pub(crate) episode_return: f32,
    pub(crate) episode_steps: u64,
    /// Completed episodes and the sum of their returns since the last swarm reset, parameter
    /// write or policy-return clear.
    pub(crate) completed: u32,
    pub(crate) return_sum: f64,
    /// The episode in flight crossed a parameter write or policy-return clear, so its return is
    /// not recorded.
    pub(crate) straddles_write: bool,
    /// [`controller::act`](crate::controller::act)'s state for this lane, kept through other
    /// policies' steps by [`controller::follow`](crate::controller::follow) and cleared when
    /// the episode ends.
    pub(crate) memory: Memory,
    /// Per-lane Flappy temporal history, advanced once for every successful decision.
    pub(crate) flappy_features: FlappyFeaturesV1,
    pub(crate) flappy_features_initialized: bool,
    /// The lane's most recent step since construction or the last
    /// [`Swarm::reset`](crate::Swarm::reset).
    pub(crate) last: Option<Transition>,
}

impl Lane {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            seed,
            rng: SplitMix64::for_actions(seed),
            episode_return: 0.0,
            episode_steps: 0,
            completed: 0,
            return_sum: 0.0,
            straddles_write: false,
            memory: Memory::Empty,
            flappy_features: FlappyFeaturesV1::new(),
            flappy_features_initialized: false,
            last: None,
        }
    }

    /// Forget the episode in flight; the batch has just reset this lane's environment.
    pub(crate) fn begin_episode(&mut self) {
        self.episode_return = 0.0;
        self.episode_steps = 0;
        self.straddles_write = false;
        self.memory.clear();
        self.flappy_features.clear();
        self.flappy_features_initialized = false;
    }
}
