//! Composed wrapper stack: recommended vs mirrored order bookkeeping semantics and whole-stack checkpoint/restore bit-identical continuation.

use gymnasium_core::wrappers::vector::WrappedVectorEnv;
use gymnasium_core::wrappers::vector_normalize::VectorNormalizeObservation;
use gymnasium_core::wrappers::vector_normalize_reward::VectorNormalizeReward;
use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatistics;
use gymnasium_core::{VectorAutoResetMode, VectorResetOptions};

use crate::{
    actions, split_env, values, vector_record_episode_entry, vector_record_episode_expected,
    CounterVectorEnv,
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

/// Checkpointing the whole stack: snapshot both normalizers, restore them into a freshly built
/// stack, and continue both runs across a termination — the two streams must stay bit-identical in
/// rewards, observations and emitted `"episode"` payloads.
///
/// The snapshot is deliberately taken right after a full `reset`, because
/// `VectorRecordEpisodeStatistics` exposes no `state()`/`set_state()` pair (its counters are
/// per-lane episode bookkeeping, not running statistics). A full reset zeroes those counters in
/// both stacks, which is what makes the *whole* stack — not just the two normalizers — restorable
/// to a common point. Checkpointing mid-episode would restore the statistics faithfully but would
/// leave the freshly built statistics wrapper's counters at zero.
#[test]
fn vector_wrapper_stack_state_round_trip_reproduces_a_bit_identical_continuation() {
    let mut original = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..2 {
        original.step(actions(&[0, 0])).unwrap();
    }
    original.reset(VectorResetOptions::new()).unwrap();

    let observation_snapshot = original.wrapper.state();
    let reward_snapshot = original.env.wrapper.state();
    assert!(
        observation_snapshot.count > 0,
        "the snapshot must carry real accumulated statistics, or the restore proves nothing"
    );

    let mut restored = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    restored.reset(VectorResetOptions::new()).unwrap();
    restored
        .wrapper
        .set_state(observation_snapshot.clone())
        .expect("restoring the observation statistics must succeed");
    restored
        .env
        .wrapper
        .set_state(reward_snapshot.clone())
        .expect("restoring the reward statistics must succeed");
    assert_eq!(restored.wrapper.state(), observation_snapshot);
    assert_eq!(restored.env.wrapper.state(), reward_snapshot);

    // Bite check: an identically built stack that resets but never restores must NOT reproduce the
    // stream, so a no-op `set_state` could not pass this test.
    let mut unrestored = recommended_stack(split_env(3, 5, VectorAutoResetMode::NextStep));
    unrestored.reset(VectorResetOptions::new()).unwrap();
    let mut unrestored_diverged = false;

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

    // The run crossed lane 0's termination (step 3) and its NextStep synthetic reset entry
    // (step 4), so the episode payloads compared above were not all `None`.
    assert_eq!(
        original.env.env.wrapper.episode_lengths(),
        &[1, 5],
        "lane 0 restarted after its termination; lane 1 is still in its first episode"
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
        original.env.env.wrapper.episode_returns(),
        restored.env.env.wrapper.episode_returns(),
        "the per-lane episode counters must stay in lockstep after the restore"
    );
    assert_eq!(
        original.env.env.wrapper.episode_lengths(),
        restored.env.env.wrapper.episode_lengths()
    );
}
