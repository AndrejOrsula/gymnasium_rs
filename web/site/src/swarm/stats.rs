//! What the page reads back about stepping: each lane's last transition and episode in flight,
//! completed-episode returns, and the lifetime counters.

use std::collections::VecDeque;

use gymnasium::GymnasiumResult;

use super::swarm::Swarm;
use crate::lane::Lane;

/// Completed-episode returns retained for the page's statistics.
const RECENT_RETURNS: usize = 128;

/// One lane's most recent step. It outlives the automatic reset that follows a terminated or
/// truncated step, so the page can show how the episode ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transition {
    /// Action applied to the lane on this step.
    pub action: Vec<f32>,
    /// Reward returned by the environment for this step.
    pub reward: f32,
    /// Whether this step ended the episode by termination.
    pub terminated: bool,
    /// The registered episode limit was reached on this step.
    pub truncated: bool,
    /// The native task success flag, when the environment reports one.
    pub success: Option<bool>,
    /// The step's 1-based index within its episode.
    pub episode_step: u64,
}

/// Lifetime counters and the bounded recent-return window.
#[derive(Default)]
pub(super) struct Tally {
    pub(super) total_steps: u64,
    pub(super) episodes: u64,
    recent_returns: VecDeque<f32>,
}

/// One step's signals, lane by lane.
pub(super) struct Signals<'signals> {
    pub(super) rewards: &'signals [f32],
    pub(super) terminated: &'signals [bool],
    pub(super) truncated: &'signals [bool],
    pub(super) success: &'signals [Option<bool>],
    /// Lanes the step reset instead of stepping (resident `NextStep` autoreset); `None` when the
    /// simulator resets in the step that ends an episode.
    pub(super) reset: Option<&'signals [bool]>,
}

impl Swarm {
    /// Environment steps counted across all lanes.
    #[must_use]
    pub fn total_steps(&self) -> u64 {
        self.tally.total_steps
    }

    /// Episodes completed across all lanes.
    #[must_use]
    pub fn episodes(&self) -> u64 {
        self.tally.episodes
    }

    /// Completed episode returns retained in the bounded recent-return window.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn recent_returns(&self) -> impl ExactSizeIterator<Item = f32> + '_ {
        self.tally.recent_returns.iter().copied()
    }

    /// Return accumulated so far in `lane`'s current episode, or `None` for an unknown lane.
    #[must_use]
    pub fn episode_return(&self, lane: usize) -> Option<f32> {
        self.lanes.get(lane).map(|lane| lane.episode_return)
    }

    /// `lane`'s most recent step, if it has stepped since construction or the last reset.
    #[must_use]
    pub fn last_transition(&self, lane: usize) -> Option<&Transition> {
        self.lanes.get(lane)?.last.as_ref()
    }

    /// Mean completed-episode return of each lane since the last reset, accepted parameter write
    /// or policy-return clear; `None` before a lane's first such episode ends.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn lane_mean_returns(&self) -> impl ExactSizeIterator<Item = Option<f32>> + '_ {
        self.lanes.iter().map(|lane| {
            (lane.completed > 0).then(|| (lane.return_sum / f64::from(lane.completed)) as f32)
        })
    }

    /// Completed episodes of each lane since the last reset, accepted parameter write or
    /// policy-return clear.
    #[must_use = "iterators are lazy and do nothing unless consumed"]
    pub fn lane_episodes(&self) -> impl ExactSizeIterator<Item = u32> + '_ {
        self.lanes.iter().map(|lane| lane.completed)
    }

    /// Clear completed-return statistics and exclude episodes already in progress until they
    /// begin again. Environment state, random streams, last transitions, policies and lifetime
    /// step/episode counts stay unchanged.
    ///
    /// # Errors
    ///
    /// The host simulator never fails.
    /// In the browser, a resident swarm refuses with [`GymnasiumError::EnvLifecycleError`] after a
    /// device failure and with [`GymnasiumError::ValueError`] while a device step is in flight.
    ///
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::ValueError`]: gymnasium::GymnasiumError::ValueError
    pub fn clear_policy_returns(&mut self) -> GymnasiumResult<()> {
        #[cfg(target_arch = "wasm32")]
        self.ensure_host_policy_mutable()?;
        for lane in &mut self.lanes {
            // An ended resident lane has already begun its next episode in lane bookkeeping,
            // even though its terminal frame remains visible until the next device step.
            lane.straddles_write = lane.episode_steps > 0;
        }
        self.clear_returns();
        Ok(())
    }

    /// Forget completed-episode returns, overall and per lane.
    pub(super) fn clear_returns(&mut self) {
        for lane in &mut self.lanes {
            lane.completed = 0;
            lane.return_sum = 0.0;
        }
        self.tally.recent_returns.clear();
    }
}

/// Fold one step's signals into the lanes and the tally. A lane the step reset instead of stepping
/// (resident autoreset) keeps its last transition and counts nothing; its episode already ended.
pub(super) fn record(
    lanes: &mut [Lane],
    tally: &mut Tally,
    actions: &[f32],
    width: usize,
    signals: &Signals<'_>,
) {
    for (index, lane) in lanes.iter_mut().enumerate() {
        if signals.reset.is_some_and(|reset| reset[index]) {
            continue;
        }
        let reward = signals.rewards[index];
        let terminated = signals.terminated[index];
        let truncated = signals.truncated[index];
        let success = signals.success.get(index).copied().flatten();
        lane.episode_return += reward;
        lane.episode_steps += 1;
        tally.total_steps += 1;
        let last = lane.last.get_or_insert_with(Transition::default);
        last.action.clear();
        last.action
            .extend_from_slice(&actions[index * width..(index + 1) * width]);
        last.reward = reward;
        last.terminated = terminated;
        last.truncated = truncated;
        last.success = success;
        last.episode_step = lane.episode_steps;
        if terminated || truncated {
            if !lane.straddles_write {
                if tally.recent_returns.len() == RECENT_RETURNS {
                    tally.recent_returns.pop_front();
                }
                tally.recent_returns.push_back(lane.episode_return);
                lane.completed += 1;
                lane.return_sum += f64::from(lane.episode_return);
            }
            tally.episodes += 1;
            lane.begin_episode();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::slice;

    use crate::Policy;

    #[test]
    fn task_success_survives_same_step_autoreset_and_missing_stays_unknown() {
        let mut lane = Lane::new(3);
        let mut tally = Tally::default();
        record(
            slice::from_mut(&mut lane),
            &mut tally,
            &[0.0],
            1,
            &Signals {
                rewards: &[5.0],
                terminated: &[true],
                truncated: &[false],
                success: &[Some(true)],
                reset: None,
            },
        );
        assert_eq!(lane.episode_steps, 0);
        assert_eq!(lane.last.as_ref().and_then(|last| last.success), Some(true));

        record(
            slice::from_mut(&mut lane),
            &mut tally,
            &[0.0],
            1,
            &Signals {
                rewards: &[0.0],
                terminated: &[false],
                truncated: &[false],
                success: &[],
                reset: None,
            },
        );
        assert_eq!(lane.last.as_ref().and_then(|last| last.success), None);
    }

    #[test]
    fn last_transition_reports_each_lanes_step_through_its_reset() {
        let mut swarm =
            Swarm::try_new("flappy", 2, 4).expect("Flappy swarm construction should succeed");
        assert!(swarm.last_transition(0).is_none());
        swarm
            .step(&Policy::Manual(vec![1.0]))
            .expect("valid Flappy manual step should succeed");
        let first = swarm
            .last_transition(0)
            .expect("first Flappy step should record a transition")
            .clone();
        assert_eq!(first.action, vec![1.0]);
        assert_eq!(first.reward.to_bits(), 1.0_f32.to_bits());
        assert_eq!(first.episode_step, 1);
        assert!(!first.terminated && !first.truncated);
        // Flapping until the bird hits the ceiling ends the episode; the transition still says so
        // after the lane has reset.
        let mut steps = 1;
        while !swarm
            .last_transition(0)
            .expect("stepped Flappy lane should have a transition")
            .terminated
        {
            swarm
                .step(&Policy::Manual(vec![1.0]))
                .expect("valid Flappy manual step should succeed");
            steps += 1;
            assert!(steps < 500, "the bird never crashed");
        }
        let fell = swarm
            .last_transition(0)
            .expect("terminating Flappy step should record a transition");
        assert_eq!(fell.episode_step, steps);
        assert!(
            swarm.fresh(0).expect("Flappy lane should exist"),
            "the lane reset after terminating"
        );
        swarm
            .step(&Policy::Manual(vec![0.0]))
            .expect("valid Flappy manual step after reset should succeed");
        assert_eq!(
            swarm
                .last_transition(0)
                .expect("post-reset Flappy step should record a transition")
                .episode_step,
            1
        );
        assert!(swarm.last_transition(2).is_none());
        swarm.reset().expect("Flappy swarm reset should succeed");
        assert!(swarm.last_transition(0).is_none());
    }

    #[test]
    fn clearing_policy_returns_preserves_host_and_scalar_trajectories() {
        for env in ["cartpole", "reacher", "flappy"] {
            let policy = if env == "flappy" {
                Policy::Controller
            } else {
                Policy::Random
            };
            let mut cleared = Swarm::try_new(env, 2, 91)
                .expect("supported environment should construct cleared swarm");
            let mut control = Swarm::try_new(env, 2, 91)
                .expect("supported environment should construct control swarm");
            for _ in 0..7 {
                cleared
                    .step(&policy)
                    .expect("cleared swarm step should succeed");
                control
                    .step(&policy)
                    .expect("control swarm step should succeed");
            }
            let observations = (0..2)
                .map(|lane| {
                    cleared
                        .observation(lane)
                        .expect("constructed lane should have an observation")
                        .to_vec()
                })
                .collect::<Vec<_>>();
            let returns = (0..2)
                .map(|lane| {
                    cleared
                        .episode_return(lane)
                        .expect("stepped lane should have an episode return")
                })
                .collect::<Vec<_>>();
            let last = (0..2)
                .map(|lane| {
                    cleared
                        .last_transition(lane)
                        .expect("stepped lane should have a last transition")
                        .clone()
                })
                .collect::<Vec<_>>();
            let (total_steps, episodes) = (cleared.total_steps(), cleared.episodes());

            cleared
                .clear_policy_returns()
                .expect("first policy-return clear should succeed");
            cleared
                .clear_policy_returns()
                .expect("repeated policy-return clear should succeed");
            assert_eq!(cleared.total_steps(), total_steps);
            assert_eq!(cleared.episodes(), episodes);
            assert_eq!(cleared.recent_returns().len(), 0);
            assert!(cleared.lane_episodes().all(|count| count == 0));
            assert!(cleared.lane_mean_returns().all(|mean| mean.is_none()));
            for lane in 0..2 {
                assert_eq!(
                    cleared
                        .observation(lane)
                        .expect("cleared lane should retain its observation"),
                    observations[lane].as_slice()
                );
                assert_eq!(cleared.episode_return(lane), Some(returns[lane]));
                assert_eq!(cleared.last_transition(lane), Some(&last[lane]));
                assert!(cleared.lanes[lane].straddles_write);
            }

            for _ in 0..200 {
                cleared
                    .step(&policy)
                    .expect("cleared swarm step should succeed");
                control
                    .step(&policy)
                    .expect("control swarm step should succeed");
                assert_eq!(cleared.total_steps(), control.total_steps(), "{env}");
                assert_eq!(cleared.episodes(), control.episodes(), "{env}");
                for lane in 0..2 {
                    assert_eq!(
                        cleared.observation(lane),
                        control.observation(lane),
                        "{env}, lane {lane}"
                    );
                    assert_eq!(
                        cleared.last_transition(lane),
                        control.last_transition(lane),
                        "{env}, lane {lane}"
                    );
                    assert_eq!(
                        cleared.episode_return(lane),
                        control.episode_return(lane),
                        "{env}, lane {lane}"
                    );
                }
            }
        }
    }

    #[test]
    fn clearing_policy_returns_skips_mixed_episode_then_records_next_whole_episode() {
        let mut swarm = Swarm::try_new("mountaincar", 1, 37)
            .expect("MountainCar swarm construction should succeed");
        for _ in 0..25 {
            swarm
                .step(&Policy::Random)
                .expect("MountainCar random step should succeed");
        }
        let lifetime_steps = swarm.total_steps();
        let limit = swarm.host_batch().max_episode_steps().unwrap();
        swarm
            .clear_policy_returns()
            .expect("policy-return clear should succeed");
        assert_eq!(swarm.lanes[0].episode_steps, 25);
        assert!(swarm.lanes[0].straddles_write);

        while swarm.episodes() == 0 {
            swarm
                .step(&Policy::Random)
                .expect("MountainCar random step should succeed until completion");
        }
        assert_eq!(swarm.total_steps(), lifetime_steps + limit - 25);
        assert_eq!(swarm.recent_returns().len(), 0);
        assert_eq!(swarm.lane_episodes().next(), Some(0));

        for _ in 0..limit {
            swarm
                .step(&Policy::Random)
                .expect("MountainCar random step should succeed");
        }
        assert_eq!(swarm.episodes(), 2);
        assert_eq!(swarm.recent_returns().len(), 1);
        assert_eq!(swarm.lane_episodes().next(), Some(1));
    }

    #[test]
    fn clearing_policy_returns_keeps_fresh_and_ended_lanes_eligible() {
        let mut fresh = Swarm::try_new("mountaincar", 2, 41)
            .expect("fresh MountainCar swarm construction should succeed");
        fresh
            .clear_policy_returns()
            .expect("fresh swarm policy-return clear should succeed");
        assert!((0..2).all(|lane| !fresh.lanes[lane].straddles_write));
        let limit = fresh.host_batch().max_episode_steps().unwrap();
        for _ in 0..limit {
            fresh
                .step(&Policy::Random)
                .expect("fresh MountainCar random step should succeed");
        }
        assert_eq!(fresh.episodes(), 2);
        assert_eq!(fresh.lane_episodes().collect::<Vec<_>>(), [1, 1]);
        assert_eq!(fresh.recent_returns().len(), 2);

        // A lane that has just ended has already begun a fresh episode for bookkeeping.
        let mut ended = Swarm::try_new("mountaincar", 1, 43)
            .expect("ended MountainCar swarm construction should succeed");
        for _ in 0..limit {
            ended
                .step(&Policy::Random)
                .expect("ended MountainCar random step should succeed");
        }
        assert_eq!(ended.episodes(), 1);
        assert_eq!(ended.lane_episodes().next(), Some(1));
        assert_eq!(ended.recent_returns().len(), 1);
        assert_eq!(ended.lanes[0].episode_steps, 0);
        assert!(ended.fresh(0).expect("ended MountainCar lane should exist"));
        ended
            .clear_policy_returns()
            .expect("ended swarm policy-return clear should succeed");
        assert_eq!(ended.episodes(), 1);
        assert_eq!(ended.lane_episodes().next(), Some(0));
        assert_eq!(ended.recent_returns().len(), 0);
        assert!(!ended.lanes[0].straddles_write);
        for _ in 0..limit {
            ended
                .step(&Policy::Random)
                .expect("reset MountainCar random step should succeed");
        }
        assert_eq!(ended.episodes(), 2);
        assert_eq!(ended.lane_episodes().next(), Some(1));
        assert_eq!(ended.recent_returns().len(), 1);
    }
}
