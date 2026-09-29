//! Composed wrapper stack: recommended vs mirrored order bookkeeping semantics and whole-stack checkpoint/restore bit-identical continuation.

use gymnasium_core::wrappers::vector::WrappedVectorEnv;
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;
use gymnasium_core::wrappers::vector_normalize_reward::VectorNormalizeReward;
use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatistics;
use gymnasium_core::{VectorAutoResetMode, VectorEnv, VectorResetOptions};

use crate::{
    CounterEnv, CounterVectorEnv, actions, split_env, values, vector_record_episode_entry,
    vector_record_episode_expected,
};

// ---------------------------------------------------------------------------
// The whole vector-wrapper layer composed, checkpointed, and pinned.
// ---------------------------------------------------------------------------

/// Innermost layer of the recommended stack: statistics closest to the environment.
type RecordLayer =
    WrappedVectorEnv<CounterVectorEnv, VectorRecordEpisodeStatistics<CounterVectorEnv>>;
/// Middle layer: reward normalization, which therefore rescales rewards the statistics
/// wrapper has *already* recorded in raw environment units.
type RewardLayer = WrappedVectorEnv<RecordLayer, VectorNormalizeReward<RecordLayer>>;
/// Outermost layer: observation normalization.
type RecommendedStack = WrappedVectorEnv<RewardLayer, VectorNormalizeObservation<RewardLayer>>;

/// The stack order this layer documents as recommended:
///
/// ```text
/// env -> VectorRecordEpisodeStatistics -> VectorNormalizeReward -> VectorNormalizeObservation
/// ```
///
/// Nesting through [`WrappedVectorEnv::wrap`] puts the *first* wrapper closest to the
/// environment, and `WrappedVectorEnv::step` runs the inner env's hooks before its own, so the
/// statistics wrapper sees the raw environment rewards and the agent still receives normalized
/// ones.
fn recommended_stack(env: CounterVectorEnv) -> RecommendedStack {
    WrappedVectorEnv::new(env, VectorRecordEpisodeStatistics::new())
        .wrap(VectorNormalizeReward::new().with_gamma(0.5))
        .wrap(VectorNormalizeObservation::new())
}

/// Innermost layer of the contrast stack: reward normalization directly on the environment.
type MirroredRewardLayer =
    WrappedVectorEnv<CounterVectorEnv, VectorNormalizeReward<CounterVectorEnv>>;
/// The contrast stack: statistics recorded *outside* the reward normalizer.
type MirroredStack =
    WrappedVectorEnv<MirroredRewardLayer, VectorRecordEpisodeStatistics<MirroredRewardLayer>>;

/// The same two behaviors in the *opposite* order (statistics outside the reward normalizer), used
/// as the contrast arm: it must report normalized returns instead of raw ones.
fn mirrored_reward_stack(env: CounterVectorEnv) -> MirroredStack {
    WrappedVectorEnv::new(env, VectorNormalizeReward::new().with_gamma(0.5))
        .wrap(VectorRecordEpisodeStatistics::new())
}

/// The closing property of the vector wrappers: all three wrappers composed over one
/// `SyncVectorEnv`, stepped through a termination. With `VectorRecordEpisodeStatistics` closest to
/// the environment (the recommended order) the reported `"episode"` return is the RAW environment
/// return, while the rewards the caller receives are normalized. The mirrored stack, with the
/// statistics wrapper outside the reward normalizer, reports the normalized return instead — same
/// rewards, different bookkeeping — which is exactly what the stack order chooses.
#[test]
fn vector_wrapper_stack_records_raw_returns_while_emitting_normalized_rewards() {
    let mut recommended = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    let mut mirrored = mirrored_reward_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    recommended.reset(VectorResetOptions::new()).unwrap();
    mirrored.reset(VectorResetOptions::new()).unwrap();

    // Lane 0 terminates on its third step; CounterEnv rewards its 1-based step index, so the raw
    // episode return is 1 + 2 + 3 = 6 over 3 steps.
    let mut normalized_lane_0_return = 0.0_f64;
    let mut recommended_final = None;
    let mut mirrored_final = None;
    for step_index in 1..=3 {
        let recommended_step = recommended.step(actions(&[0, 0])).unwrap();
        let mirrored_step = mirrored.step(actions(&[0, 0])).unwrap();

        // The reward normalizer sits at the same depth relative to the environment in both stacks,
        // so the rewards the caller receives must be bit-identical; only the bookkeeping differs.
        for lane in 0..2 {
            assert_eq!(
                recommended_step.rewards[lane].to_bits(),
                mirrored_step.rewards[lane].to_bits(),
                "step {step_index} lane {lane}: stack order must not change the emitted reward"
            );
        }
        // The statistics wrapper folds in `reward.to_f64()`, so this mirrors its accumulator
        // exactly rather than approximating it.
        normalized_lane_0_return += f64::from(recommended_step.rewards[0]);

        recommended_final = Some(recommended_step);
        mirrored_final = Some(mirrored_step);
    }
    let recommended_step = recommended_final.expect("three steps were taken");
    let mirrored_step = mirrored_final.expect("three steps were taken");

    assert_eq!(
        recommended_step.terminations,
        vec![true, false],
        "lane 0 terminates at terminal_at = 3, lane 1 keeps going"
    );
    assert_eq!(
        vector_record_episode_entry(&recommended_step.infos, 0),
        Some(vector_record_episode_expected(6.0, 3)),
        "innermost statistics wrapper reports the RAW environment return 1 + 2 + 3"
    );
    assert_ne!(
        recommended_step.rewards[0], 3.0,
        "the reward the caller receives was rescaled by the shared running deviation"
    );
    assert_eq!(
        vector_record_episode_entry(&mirrored_step.infos, 0),
        Some(vector_record_episode_expected(normalized_lane_0_return, 3)),
        "with the statistics wrapper OUTSIDE the normalizer it reports the normalized return"
    );
    assert_ne!(
        normalized_lane_0_return, 6.0,
        "the two orders must actually disagree, or this test proves nothing"
    );

    // The outermost observation normalizer also ran: the batched observations are no longer the
    // environment's own counter values (lane 1 is at state 3 with a raw observation of 3.0).
    assert_ne!(
        values(&recommended_step.observations)[1],
        3.0,
        "the outermost VectorNormalizeObservation rescaled the batched observations"
    );
}

/// Checkpointing the whole stack MID-EPISODE: snapshot all three wrappers — both normalizers and
/// the per-lane episode counters — restore them into a freshly built stack, and continue both runs
/// across each lane's termination. The two streams must stay bit-identical in rewards,
/// observations, and emitted `"episode"` payloads.
///
/// Every stateful wrapper of the stack exposes a `state()`/`set_state()` pair, so the snapshot
/// point no longer needs to be a reset boundary (the historical `CHECKPOINT-01` limitation, when
/// `VectorRecordEpisodeStatistics` had no snapshot door and only reset-boundary resume was
/// bit-restorable).
///
/// The restore target's underlying environment is positioned by stepping the INNER vector env
/// directly, before the wrappers are attached. Every wrapper of the restored stack therefore holds
/// state that came exclusively from `set_state`: a no-op restore would leave empty normalizer
/// statistics (identity transforms) and zeroed episode counters (an `"episode"` payload with a
/// too-small return/length at the first termination), which the bite arm below demonstrates.
#[test]
fn vector_wrapper_stack_mid_episode_state_round_trip_reproduces_a_bit_identical_continuation() {
    // Lane 0 terminates at step 5, lane 1 at step 7; after 3 steps both are strictly mid-episode.
    let mut original = recommended_stack(split_env(5, 7, VectorAutoResetMode::NextStep));
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        original.step(actions(&[0, 0])).unwrap();
    }

    let observation_snapshot = original.wrapper.state();
    let reward_snapshot = original.env.wrapper.state();
    let statistics_snapshot = original.env.env.wrapper.state();
    assert!(
        observation_snapshot.count > 0,
        "the snapshot must carry real accumulated statistics, or the restore proves nothing"
    );
    assert_eq!(
        statistics_snapshot.episode_lengths,
        vec![3, 3],
        "the snapshot must be taken mid-episode, or the counter restore proves nothing"
    );
    assert_eq!(statistics_snapshot.episode_returns, vec![6.0, 6.0]);

    /// A stack whose inner env is stepped to the snapshot point BEFORE the wrappers attach, so
    /// wrapper state exists only if `set_state` installs it.
    fn aligned_stack() -> RecommendedStack {
        let mut inner = split_env(5, 7, VectorAutoResetMode::NextStep);
        inner.reset(VectorResetOptions::new()).unwrap();
        for _ in 0..3 {
            inner.step(actions(&[0, 0])).unwrap();
        }
        recommended_stack(inner)
    }

    let mut restored = aligned_stack();
    restored
        .wrapper
        .set_state(observation_snapshot.clone())
        .expect("restoring the observation statistics must succeed");
    restored
        .env
        .wrapper
        .set_state(reward_snapshot.clone())
        .expect("restoring the reward statistics must succeed");
    restored
        .env
        .env
        .wrapper
        .set_state(statistics_snapshot.clone())
        .expect("restoring the episode counters must succeed");
    assert_eq!(restored.wrapper.state(), observation_snapshot);
    assert_eq!(restored.env.wrapper.state(), reward_snapshot);
    assert_eq!(restored.env.env.wrapper.state(), statistics_snapshot);

    // Bite check: an env-aligned stack that never restores must NOT reproduce the stream — its
    // normalizers start empty and its episode counters start at zero, so a no-op `set_state`
    // could not pass this test, including for the episode-payload comparison specifically.
    let mut unrestored = aligned_stack();
    let mut unrestored_diverged = false;
    let mut unrestored_episode_diverged = false;

    for step_index in 1..=5 {
        let original_step = original.step(actions(&[0, 0])).unwrap();
        let restored_step = restored.step(actions(&[0, 0])).unwrap();
        let unrestored_step = unrestored.step(actions(&[0, 0])).unwrap();

        let original_observations = values(&original_step.observations);
        let restored_observations = values(&restored_step.observations);
        let unrestored_observations = values(&unrestored_step.observations);
        assert_eq!(original_observations.len(), restored_observations.len());
        for (index, (original, restored)) in original_observations
            .iter()
            .zip(restored_observations.iter())
            .enumerate()
        {
            assert_eq!(
                original.to_bits(),
                restored.to_bits(),
                "step {step_index}: observation element {index} diverged after the restore"
            );
        }

        for lane in 0..2 {
            assert_eq!(
                original_step.rewards[lane].to_bits(),
                restored_step.rewards[lane].to_bits(),
                "step {step_index} lane {lane}: reward diverged after the restore"
            );
            assert_eq!(
                vector_record_episode_entry(&original_step.infos, lane),
                vector_record_episode_entry(&restored_step.infos, lane),
                "step {step_index} lane {lane}: episode statistics diverged after the restore"
            );
            unrestored_episode_diverged |= {
                let original_entry = vector_record_episode_entry(&original_step.infos, lane);
                original_entry.is_some()
                    && original_entry != vector_record_episode_entry(&unrestored_step.infos, lane)
            };
        }

        unrestored_diverged |= original_observations
            .iter()
            .zip(unrestored_observations.iter())
            .any(|(original, unrestored)| original.to_bits() != unrestored.to_bits())
            || original_step.rewards[0].to_bits() != unrestored_step.rewards[0].to_bits();
    }
    assert!(
        unrestored_diverged,
        "a stack that never restored the snapshot must produce a different stream"
    );
    assert!(
        unrestored_episode_diverged,
        "without the counter restore the terminal `\"episode\"` payload must be wrong (its \
         pre-snapshot return/length is missing), or the counter restore proves nothing"
    );

    // The continuation crossed lane 0's termination at step 5 (episode r = 1+2+3+4+5 = 15, l = 5,
    // of which r = 6, l = 3 came from the restored snapshot) and its NextStep synthetic reset
    // entry, plus lane 1's termination at step 7 and ITS synthetic reset entry on the final step.
    assert_eq!(
        original.env.env.wrapper.episode_lengths(),
        &[2, 0],
        "lane 0 took two steps of its next episode; lane 1's next episode restarts exactly at \
         its synthetic reset entry on the final continuation step"
    );

    assert_eq!(
        original.wrapper.state(),
        restored.wrapper.state(),
        "the observation statistics must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.wrapper.state(),
        restored.env.wrapper.state(),
        "the reward statistics must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.env.wrapper.state(),
        restored.env.env.wrapper.state(),
        "the per-lane episode counters must stay in lockstep after the restore"
    );
}

/// The one empty-state convention shared by every checkpointable wrapper, scalar and vector: a
/// freshly constructed wrapper snapshots as the canonical empty state, empty statistics with a
/// non-zero count are rejected by every restore door, and a zero-count state with a non-zero
/// in-flight accumulator is rejected by every door that carries one. Scalar and vector
/// observation normalizers share [`NormalizeObservationState`] itself, so their snapshots are
/// interchangeable in both directions.
#[test]
fn scalar_and_vector_checkpoint_states_share_one_empty_state_convention() {
    use gymnasium_core::wrappers::normalize::{NormalizeObservation, NormalizeObservationState};
    use gymnasium_core::wrappers::normalize_reward::{NormalizeReward, NormalizeRewardState};
    use gymnasium_core::wrappers::record_episode_statistics::RecordEpisodeStatisticsState;
    use gymnasium_core::wrappers::vector_normalize_reward::VectorNormalizeRewardState;
    use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatisticsState;
    use gymnasium_core::{GymnasiumError, RecordEpisodeStatistics};

    // Fresh wrappers snapshot as the canonical empty state.
    assert_eq!(
        RecordEpisodeStatistics::<CounterEnv>::new().state(),
        RecordEpisodeStatisticsState {
            episode_return: 0.0,
            episode_length: 0,
        }
    );
    assert_eq!(
        VectorRecordEpisodeStatistics::<CounterVectorEnv>::new().state(),
        VectorRecordEpisodeStatisticsState {
            episode_returns: Vec::new(),
            episode_lengths: Vec::new(),
        }
    );
    let scalar_empty = NormalizeObservation::<CounterEnv>::new().state();
    let vector_empty = VectorNormalizeObservation::<CounterVectorEnv>::new().state();
    assert_eq!(scalar_empty, vector_empty, "one shared empty snapshot");

    // A fresh snapshot restores onto a fresh wrapper of the sibling kind in both directions.
    NormalizeObservation::<CounterEnv>::new()
        .set_state(vector_empty)
        .expect("a fresh vector snapshot must restore onto a fresh scalar wrapper");
    VectorNormalizeObservation::<CounterVectorEnv>::new()
        .set_state(scalar_empty)
        .expect("a fresh scalar snapshot must restore onto a fresh vector wrapper");

    // Empty statistics with a non-zero count are rejected by both observation doors identically.
    let empty_parts_with_count = NormalizeObservationState {
        mean: Vec::new(),
        m2: Vec::new(),
        count: 1,
    };
    for (door, result) in [
        (
            "scalar",
            NormalizeObservation::<CounterEnv>::new().set_state(empty_parts_with_count.clone()),
        ),
        (
            "vector",
            VectorNormalizeObservation::<CounterVectorEnv>::new().set_state(empty_parts_with_count),
        ),
    ] {
        assert!(
            matches!(result, Err(GymnasiumError::ValueError(_))),
            "{door}: empty mean/m2 with count > 0 must be rejected"
        );
    }

    // A zero-count state with a non-zero in-flight accumulator is rejected by every door that
    // carries one, scalar and vector alike.
    assert!(matches!(
        NormalizeReward::<CounterEnv>::new().set_state(NormalizeRewardState {
            discounted_return: 1.0,
            mean: 0.0,
            m2: 0.0,
            count: 0,
        }),
        Err(GymnasiumError::ValueError(_))
    ));
    assert!(matches!(
        VectorNormalizeReward::<CounterVectorEnv>::new().set_state(VectorNormalizeRewardState {
            discounted_returns: vec![1.0],
            mean: 0.0,
            m2: 0.0,
            count: 0,
        }),
        Err(GymnasiumError::ValueError(_))
    ));
    assert!(matches!(
        RecordEpisodeStatistics::<CounterEnv>::new().set_state(RecordEpisodeStatisticsState {
            episode_return: 1.0,
            episode_length: 0,
        }),
        Err(GymnasiumError::ValueError(_))
    ));
    assert!(matches!(
        VectorRecordEpisodeStatistics::<CounterVectorEnv>::new().set_state(
            VectorRecordEpisodeStatisticsState {
                episode_returns: vec![1.0],
                episode_lengths: vec![0],
            }
        ),
        Err(GymnasiumError::ValueError(_))
    ));
}
