//! `VectorRecordEpisodeStatistics`: per-lane episode return/length bookkeeping — emission at each lane's own end (termination or truncation-only), autoreset zeroing, partial resets, and width guards.

use gymnasium_core::wrappers::record_episode_statistics::RecordEpisodeStatistics;
use gymnasium_core::wrappers::vector::{VectorWrapper, WrappedVectorEnv};
use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatistics;
use gymnasium_core::{
    GymnasiumError, Info, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo,
    VectorResetOptions, VectorStepReturn, WrappedEnv,
};
use ndarray::{Array, IxDyn};

use crate::{CounterEnv, CounterVectorEnv, NativeCounterVectorEnv};

/// Three-worker [`SyncVectorEnv`] whose lanes end at three *different* steps, so per-lane episode
/// boundaries can be observed independently of one another.
fn staggered_env(terminal_at: [usize; 3], mode: VectorAutoResetMode) -> SyncVectorEnv<CounterEnv> {
    SyncVectorEnv::from_envs(
        vec![
            CounterEnv::with(0, terminal_at[0]).unwrap(),
            CounterEnv::with(1, terminal_at[1]).unwrap(),
            CounterEnv::with(2, terminal_at[2]).unwrap(),
        ],
        mode,
    )
    .unwrap()
}

#[test]
fn exhausted_episode_counter_rejects_all_lanes_before_mutating_statistics_or_infos() {
    use gymnasium_core::VectorRecordEpisodeStatisticsState;
    for mode in [
        VectorAutoResetMode::Disabled,
        VectorAutoResetMode::SameStep,
        VectorAutoResetMode::NextStep,
    ] {
        let mut env = staggered_env([1, 1, 1], mode);
        env.reset(VectorResetOptions::new()).unwrap();
        let mut step = env.step(crate::actions(&[0, 0, 0])).unwrap();
        let mut wrapper = VectorRecordEpisodeStatistics::new();
        wrapper
            .set_state(VectorRecordEpisodeStatisticsState {
                episode_returns: vec![2.0, 3.0, 4.0],
                episode_lengths: vec![1, u64::MAX, 3],
            })
            .unwrap();
        let before = wrapper.state();
        let infos = step.infos.clone();
        assert!(matches!(
            wrapper.wrap_step_return(&env, &mut step),
            Err(GymnasiumError::ValueError(_))
        ));
        assert_eq!(wrapper.state(), before);
        assert_eq!(step.infos, infos);
        if mode == VectorAutoResetMode::NextStep {
            let mut reset_step = env.step(crate::actions(&[0, 0, 0])).unwrap();
            wrapper.wrap_step_return(&env, &mut reset_step).unwrap();
        } else {
            let mut reset = env.reset(VectorResetOptions::new()).unwrap();
            wrapper.wrap_reset_return(&env, &mut reset).unwrap();
        }
        assert_eq!(wrapper.episode_lengths(), &[0, 0, 0]);
        assert_eq!(wrapper.episode_returns(), &[0.0, 0.0, 0.0]);
    }
}

#[test]
fn malformed_statistics_steps_preserve_fresh_and_restored_state() {
    use gymnasium_core::VectorRecordEpisodeStatisticsState;

    for restored in [false, true] {
        for defect in 0..4 {
            let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
            env.reset(VectorResetOptions::new()).unwrap();
            let mut step = env.step(crate::actions(&[0, 0])).unwrap();
            match defect {
                0 => {
                    step.terminations.pop();
                }
                1 => {
                    step.final_observation_mask[1] = true;
                    step.final_observations = Some(step.observations.clone());
                }
                2 => {
                    let mut other = crate::single_worker_env(10, VectorAutoResetMode::Disabled);
                    other.reset(VectorResetOptions::new()).unwrap();
                    step = other.step(crate::actions(&[0])).unwrap();
                }
                3 => {
                    step.auto_reset_mask[1] = true;
                }
                _ => unreachable!(),
            }
            let mut wrapper = VectorRecordEpisodeStatistics::new();
            if restored {
                wrapper
                    .set_state(VectorRecordEpisodeStatisticsState {
                        episode_returns: vec![3.0, 6.0],
                        episode_lengths: vec![2, 3],
                    })
                    .unwrap();
            }
            let before = wrapper.state();
            let infos = step.infos.clone();
            let final_infos = step.final_infos.clone();
            assert!(
                wrapper.wrap_step_return(&env, &mut step).is_err(),
                "defect {defect}, restored {restored}"
            );
            assert_eq!(
                wrapper.state(),
                before,
                "defect {defect}, restored {restored}"
            );
            assert_eq!(step.infos, infos);
            assert_eq!(step.final_infos, final_infos);
        }
    }
}

#[test]
fn malformed_statistics_resets_preserve_fresh_and_restored_state() {
    use gymnasium_core::VectorRecordEpisodeStatisticsState;

    for restored in [false, true] {
        for defect in 0..3 {
            let mut env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
            let mut reset = env.reset(VectorResetOptions::new()).unwrap();
            match defect {
                0 => {
                    reset.reset_mask.pop();
                }
                1 => {
                    reset.infos = VectorInfo::new(1);
                }
                2 => {
                    let mut other = crate::single_worker_env(10, VectorAutoResetMode::Disabled);
                    reset = other.reset(VectorResetOptions::new()).unwrap();
                }
                _ => unreachable!(),
            }
            let mut wrapper = VectorRecordEpisodeStatistics::new();
            if restored {
                wrapper
                    .set_state(VectorRecordEpisodeStatisticsState {
                        episode_returns: vec![3.0, 6.0],
                        episode_lengths: vec![2, 3],
                    })
                    .unwrap();
            }
            let before = wrapper.state();
            let infos = reset.infos.clone();
            assert!(
                wrapper.wrap_reset_return(&env, &mut reset).is_err(),
                "defect {defect}, restored {restored}"
            );
            assert_eq!(
                wrapper.state(),
                before,
                "defect {defect}, restored {restored}"
            );
            assert_eq!(reset.infos, infos);
        }
    }
}

#[test]
fn statistics_rejects_terminal_transitions_without_same_step_autoreset() {
    let mut env = crate::split_env(1, 1, VectorAutoResetMode::SameStep);
    env.reset(VectorResetOptions::new()).unwrap();
    let mut step = env.step(crate::actions(&[0, 0])).unwrap();
    step.auto_reset_mask.fill(false);
    step.final_observation_mask.fill(false);
    step.final_observations = None;
    step.final_infos = VectorInfo::new(2);
    let mut wrapper = VectorRecordEpisodeStatistics::new();
    let before = wrapper.state();
    let infos = step.infos.clone();
    assert!(wrapper.wrap_step_return(&env, &mut step).is_err());
    assert_eq!(wrapper.state(), before);
    assert_eq!(step.infos, infos);
}

#[test]
fn vector_record_episode_statistics_matches_the_scalar_wrapper_for_a_single_worker() {
    // A one-lane vector env is exactly the scalar case, so `VectorRecordEpisodeStatistics` must
    // emit the same `"episode"` payload as `RecordEpisodeStatistics` on the same steps.
    let mut vector = WrappedVectorEnv::new(
        crate::single_worker_env(3, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    let mut scalar = WrappedEnv::new(CounterEnv::with(0, 3).unwrap())
        .with_wrapper(RecordEpisodeStatistics::new());

    vector.reset(VectorResetOptions::new()).unwrap();
    scalar.reset().unwrap();

    for step_index in 1..=3 {
        let vector_step = vector.step(crate::actions(&[0])).unwrap();
        let scalar_step = scalar.step(crate::scalar_action(0)).unwrap();

        assert_eq!(
            crate::vector_record_episode_entry(&vector_step.infos, 0).as_ref(),
            scalar_step.info.get("episode"),
            "step {step_index}: the single lane must emit the scalar wrapper's exact payload"
        );
    }

    // CounterEnv rewards its 1-based step index, so the three-step episode returns 1 + 2 + 3.
    let final_step = {
        let mut vector = WrappedVectorEnv::new(
            crate::single_worker_env(3, VectorAutoResetMode::Disabled),
            VectorRecordEpisodeStatistics::new(),
        );
        vector.reset(VectorResetOptions::new()).unwrap();
        vector.step(crate::actions(&[0])).unwrap();
        vector.step(crate::actions(&[0])).unwrap();
        vector.step(crate::actions(&[0])).unwrap()
    };
    assert_eq!(
        crate::vector_record_episode_entry(&final_step.infos, 0),
        Some(crate::vector_record_episode_expected(6.0, 3)),
        "the terminal step carries the whole episode's return and length"
    );
}

#[test]
fn vector_record_episode_statistics_emits_per_lane_at_each_lanes_own_end_step() {
    // Lanes end at steps 2, 3 and 4 respectively; under `NextStep` autoreset each ended lane then
    // contributes a synthetic reset entry on the following step, which must not be counted.
    let mut vector = WrappedVectorEnv::new(
        staggered_env([2, 3, 4], VectorAutoResetMode::NextStep),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    // Step 1: every lane takes a plain transition worth reward 1.
    let step = vector.step(crate::actions(&[0, 0, 0])).unwrap();
    assert!(step.infos.get("episode").is_none(), "no lane has ended yet");
    assert_eq!(vector.wrapper.episode_returns(), &[1.0, 1.0, 1.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[1, 1, 1]);

    // Step 2: lane 0 ends (reward 2, so return 3 over 2 steps); the others keep going.
    let step = vector.step(crate::actions(&[0, 0, 0])).unwrap();
    assert_eq!(step.terminations, vec![true, false, false]);
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 0),
        Some(crate::vector_record_episode_expected(3.0, 2)),
        "only the ending lane reports, with its own return/length"
    );
    assert_eq!(crate::vector_record_episode_entry(&step.infos, 1), None);
    assert_eq!(crate::vector_record_episode_entry(&step.infos, 2), None);

    // Step 3: lane 0 is a synthetic `NextStep` reset entry (skipped, counters zeroed); lane 1 ends.
    let step = vector.step(crate::actions(&[0, 0, 0])).unwrap();
    assert_eq!(step.auto_reset_mask, vec![true, false, false]);
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 0),
        None,
        "the synthetic reset entry is not an episode end"
    );
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 1),
        Some(crate::vector_record_episode_expected(6.0, 3)),
        "lane 1 ended on its own step with return 1 + 2 + 3 over three steps"
    );
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 6.0, 6.0],
        "the skipped lane's counters restarted at zero without counting the reset entry"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 3, 3]);

    // Step 4: lane 0 is mid-way through its *second* episode; lane 2 ends.
    let step = vector.step(crate::actions(&[0, 0, 0])).unwrap();
    assert_eq!(
        vector.wrapper.episode_returns()[0],
        1.0,
        "lane 0's new episode counts from its first real transition only"
    );
    assert_eq!(vector.wrapper.episode_lengths()[0], 1);
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 2),
        Some(crate::vector_record_episode_expected(10.0, 4)),
        "lane 2 ended with 1 + 2 + 3 + 4 over four steps"
    );

    // Step 5: lane 0's second episode ends and reports the same statistics as its first.
    let step = vector.step(crate::actions(&[0, 0, 0])).unwrap();
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 0),
        Some(crate::vector_record_episode_expected(3.0, 2)),
        "counters restart correctly across an autoreset, so the second episode matches the first"
    );
}

#[test]
fn vector_record_episode_statistics_zeroes_a_same_step_lane_within_the_same_call() {
    let mut vector = WrappedVectorEnv::new(
        crate::split_env(2, 10, VectorAutoResetMode::SameStep),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.step(crate::actions(&[0, 0])).unwrap();
    let step = vector.step(crate::actions(&[0, 0])).unwrap();

    assert_eq!(step.auto_reset_mask, vec![true, false]);
    assert_eq!(
        crate::vector_record_episode_entry(&step.infos, 0),
        Some(crate::vector_record_episode_expected(3.0, 2)),
        "a same-step autoreset lane carries a real terminal step and must still report it"
    );
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 3.0],
        "the same-step lane's counters restart within the same call"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 2]);
}

#[test]
fn vector_record_episode_statistics_zeroes_only_the_lanes_a_partial_reset_touched() {
    let mut vector = WrappedVectorEnv::new(
        crate::split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(crate::actions(&[0, 0])).unwrap();
    vector.step(crate::actions(&[0, 0])).unwrap();
    assert_eq!(vector.wrapper.episode_returns(), &[3.0, 3.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[2, 2]);

    vector
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    assert_eq!(
        vector.wrapper.episode_returns(),
        &[0.0, 3.0],
        "a partial reset zeroes only the masked lane's counters"
    );
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 2]);

    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.episode_returns(), &[0.0, 0.0]);
    assert_eq!(vector.wrapper.episode_lengths(), &[0, 0]);
}

#[test]
fn vector_record_episode_statistics_rejects_a_vector_width_change() {
    let mut vector = WrappedVectorEnv::new(
        crate::split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.episode_returns().len(), 2);

    // Establish a second wrapper at one lane, then feed it a two-lane step return.
    let mut single = WrappedVectorEnv::new(
        crate::single_worker_env(10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    single.reset(VectorResetOptions::new()).unwrap();
    let mut step = vector.env.step(crate::actions(&[0, 0])).unwrap();
    let message = crate::error_string(single.wrapper.wrap_step_return(&vector.env, &mut step));
    assert!(
        message.contains("established for 1 vector worker(s)") && message.contains("got 2"),
        "unexpected error message: {message}"
    );
}

#[test]
fn vector_record_episode_statistics_rejects_width_drift_before_provider_step() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = crate::error_string(vector.step(crate::actions(&[0])));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established counter width must be rejected before the provider step mutates a lane"
    );
}

#[test]
fn vector_record_episode_statistics_rejects_width_drift_before_provider_reset() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorRecordEpisodeStatistics::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(crate::actions(&[0, 0])).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = crate::error_string(vector.reset(VectorResetOptions::new()));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established counter width must be rejected before the provider reset mutates a lane"
    );
}

/// A truncation-only step end (`truncations[i]` set, `terminations[i]` clear) must emit the
/// `"episode"` entry just like a termination does. Driven through a hand-built step return because
/// `CounterEnv` only ever terminates.
#[test]
fn vector_record_episode_statistics_emits_on_a_truncation_only_step() {
    let env = crate::single_worker_env(10, VectorAutoResetMode::Disabled);
    let mut wrapper: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();

    let step_return = |reward: f32, truncated: bool| VectorStepReturn::<CounterVectorEnv> {
        observations: Array::from_shape_vec(IxDyn(&[1, 1]), vec![0.0_f32]).unwrap(),
        rewards: vec![reward],
        terminations: vec![false],
        truncations: vec![truncated],
        infos: VectorInfo::new(1),
        auto_reset_mask: vec![false],
        final_observation_mask: vec![false],
        final_observations: None,
        final_infos: VectorInfo::new(1),
    };

    let mut ongoing = step_return(2.0, false);
    wrapper.wrap_step_return(&env, &mut ongoing).unwrap();
    assert_eq!(
        crate::vector_record_episode_entry(&ongoing.infos, 0),
        None,
        "an ongoing step must not report an episode"
    );

    let mut truncating = step_return(5.0, true);
    wrapper.wrap_step_return(&env, &mut truncating).unwrap();
    assert_eq!(
        crate::vector_record_episode_entry(&truncating.infos, 0),
        Some(crate::vector_record_episode_expected(7.0, 2)),
        "a truncation-only end must report the episode return and length"
    );
    assert_eq!(
        wrapper.episode_returns(),
        &[7.0],
        "a Transition lane keeps its counters until the explicit reset that must follow"
    );
    assert_eq!(wrapper.episode_lengths(), &[2]);
}

/// Restoring a mid-episode snapshot onto a fresh wrapper over an env positioned at the same point
/// reproduces the exact `"episode"` payload the original emits at each lane's episode end.
#[test]
fn vector_record_episode_statistics_state_round_trip_restores_mid_episode_lane_counters() {
    let mut original = WrappedVectorEnv::new(
        crate::split_env(4, 6, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..2 {
        original.step(crate::actions(&[0, 0])).unwrap();
    }

    let snapshot = original.wrapper.state();
    assert_eq!(
        snapshot.episode_lengths,
        vec![2, 2],
        "the snapshot must be taken mid-episode, or the restore proves nothing"
    );
    assert_eq!(snapshot.episode_returns, vec![3.0, 3.0]);

    // Position the restore target's env at the same point BEFORE the wrapper attaches, so the
    // wrapper's counters exist only because `set_state` installs them.
    let mut inner = crate::split_env(4, 6, VectorAutoResetMode::Disabled);
    inner.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..2 {
        inner.step(crate::actions(&[0, 0])).unwrap();
    }
    let mut restored = WrappedVectorEnv::new(inner, VectorRecordEpisodeStatistics::new());
    restored
        .wrapper
        .set_state(snapshot.clone())
        .expect("restoring a freshly snapshotted state must succeed");
    assert_eq!(
        restored.wrapper.state(),
        snapshot,
        "state() immediately after set_state() must equal the snapshot"
    );

    // Lane 0 ends at step 4 (r = 1+2+3+4 = 10, l = 4); both streams must agree on every step.
    for step_index in 3..=4 {
        let original_step = original.step(crate::actions(&[0, 0])).unwrap();
        let restored_step = restored.step(crate::actions(&[0, 0])).unwrap();
        for lane in 0..2 {
            assert_eq!(
                crate::vector_record_episode_entry(&original_step.infos, lane),
                crate::vector_record_episode_entry(&restored_step.infos, lane),
                "step {step_index} lane {lane}: episode payload diverged after the restore"
            );
        }
        if step_index == 4 {
            assert_eq!(
                crate::vector_record_episode_entry(&original_step.infos, 0),
                Some(crate::vector_record_episode_expected(10.0, 4)),
                "the terminal payload must include the pre-snapshot return and length"
            );
        }
    }
    assert_eq!(original.wrapper.state(), restored.wrapper.state());
}

/// A NaN or infinite reward propagates into its lane's return (the documented accumulation rule),
/// so the mid-episode snapshot taken after it must restore onto a fresh wrapper, and both wrappers
/// must then report the same non-finite returns, bit for bit, at the episode end.
#[test]
fn vector_record_episode_statistics_state_round_trip_after_non_finite_rewards() {
    use gymnasium_core::InfoValue;

    let env = crate::split_env(10, 10, VectorAutoResetMode::Disabled);
    let step_return = |rewards: [f32; 2], truncated: bool| VectorStepReturn::<CounterVectorEnv> {
        observations: Array::from_shape_vec(IxDyn(&[2, 1]), vec![0.0_f32; 2]).unwrap(),
        rewards: rewards.to_vec(),
        terminations: vec![false; 2],
        truncations: vec![truncated; 2],
        infos: VectorInfo::new(2),
        auto_reset_mask: vec![false; 2],
        final_observation_mask: vec![false; 2],
        final_observations: None,
        final_infos: VectorInfo::new(2),
    };
    let bits = |returns: &[f64]| {
        returns
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };

    let mut original: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();
    for rewards in [[1.5, 2.0], [f32::NAN, f32::INFINITY]] {
        original
            .wrap_step_return(&env, &mut step_return(rewards, false))
            .unwrap();
    }
    let snapshot = original.state();
    assert!(snapshot.episode_returns[0].is_nan());
    assert_eq!(snapshot.episode_returns[1], f64::INFINITY);
    assert_eq!(
        snapshot.episode_lengths,
        vec![2, 2],
        "snapshot is mid-episode"
    );

    let mut restored: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();
    restored
        .set_state(snapshot.clone())
        .expect("a state the wrapper reached must restore");
    assert_eq!(
        bits(restored.episode_returns()),
        bits(&snapshot.episode_returns)
    );
    assert_eq!(
        restored.episode_lengths(),
        snapshot.episode_lengths.as_slice()
    );

    let mut reports = Vec::new();
    for wrapper in [&mut original, &mut restored] {
        let mut ending = step_return([1.0, 1.0], true);
        wrapper.wrap_step_return(&env, &mut ending).unwrap();
        let lanes = (0..2)
            .map(|lane| {
                let Some(InfoValue::Map(episode)) =
                    crate::vector_record_episode_entry(&ending.infos, lane)
                else {
                    panic!("lane {lane}: expected a nested episode map");
                };
                let Some(InfoValue::F64(episode_return)) = episode.get("r") else {
                    panic!("lane {lane}: expected an f64 episode return");
                };
                assert_eq!(episode.get("l"), Some(&InfoValue::U64(3)), "lane {lane}");
                *episode_return
            })
            .collect::<Vec<_>>();
        reports.push(lanes);
    }
    // Arithmetic on a NaN yields some NaN whose sign and payload IEEE 754 leaves open (Miri
    // randomizes them), so NaNs compare by class and everything else by bits.
    let same = |left: f64, right: f64| {
        if left.is_nan() {
            right.is_nan()
        } else {
            left.to_bits() == right.to_bits()
        }
    };
    for (lane, (&original, &restored)) in reports[0].iter().zip(&reports[1]).enumerate() {
        assert!(
            same(original, restored),
            "lane {lane}: reported returns diverged after the restore: {original} and {restored}"
        );
    }
    assert!(reports[0][0].is_nan());
    assert_eq!(reports[0][1], f64::INFINITY);
}

/// Every invalid [`VectorRecordEpisodeStatisticsState`] is rejected without mutating the wrapper:
/// internal length disagreement, a zero-length lane with a non-zero or NaN return, and a lane count
/// that disagrees with the established vector width.
#[test]
fn vector_record_episode_statistics_set_state_rejects_invalid_states_without_mutation() {
    use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatisticsState;

    let mut established = WrappedVectorEnv::new(
        crate::split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorRecordEpisodeStatistics::new(),
    );
    established.reset(VectorResetOptions::new()).unwrap();
    established.step(crate::actions(&[0, 0])).unwrap();
    let before = established.wrapper.state();

    for (case, state) in [
        (
            "internally inconsistent lengths",
            VectorRecordEpisodeStatisticsState {
                episode_returns: vec![1.0, 2.0],
                episode_lengths: vec![1],
            },
        ),
        (
            "zero-length lane with a NaN return",
            VectorRecordEpisodeStatisticsState {
                episode_returns: vec![f64::NAN, 2.0],
                episode_lengths: vec![0, 1],
            },
        ),
        (
            "zero-length lane with non-zero return",
            VectorRecordEpisodeStatisticsState {
                episode_returns: vec![1.0, 2.0],
                episode_lengths: vec![0, 1],
            },
        ),
        (
            "width mismatch against the established wrapper",
            VectorRecordEpisodeStatisticsState {
                episode_returns: vec![1.0, 2.0, 3.0],
                episode_lengths: vec![1, 1, 1],
            },
        ),
    ] {
        let message = crate::error_string(established.wrapper.set_state(state));
        assert!(
            !message.is_empty(),
            "{case}: rejection must carry a message"
        );
        assert_eq!(
            established.wrapper.state(),
            before,
            "{case}: a rejected state must leave the wrapper unchanged"
        );
    }

    // A fresh wrapper has no established width, so it adopts any internally consistent state.
    let mut fresh: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();
    fresh
        .set_state(VectorRecordEpisodeStatisticsState {
            episode_returns: vec![1.5, 0.0, 2.5],
            episode_lengths: vec![2, 0, 1],
        })
        .expect("a fresh wrapper must adopt an internally consistent three-lane state");
    assert_eq!(fresh.episode_returns(), &[1.5, 0.0, 2.5]);
    assert_eq!(fresh.episode_lengths(), &[2, 0, 1]);
}

/// Gymnasium refuses to add episode statistics when the infos already carry `episode`; replacing
/// a provider's entry silently would lose it.
#[test]
fn an_existing_episode_info_entry_is_refused_before_any_mutation() {
    let mut env = staggered_env([1, 3, 3], VectorAutoResetMode::Disabled);
    env.reset(VectorResetOptions::new()).unwrap();
    let mut step = env.step(crate::actions(&[0, 0, 0])).unwrap();
    let mut provider_info = Info::new();
    provider_info.insert("episode", "provider");
    step.infos.insert_worker_info(2, provider_info).unwrap();

    let mut wrapper = VectorRecordEpisodeStatistics::new();
    let before = wrapper.state();
    let infos = step.infos.clone();
    let error = wrapper.wrap_step_return(&env, &mut step).unwrap_err();
    assert!(error.to_string().contains("already have it"), "{error}");
    assert_eq!(wrapper.state(), before);
    assert_eq!(step.infos, infos);
}

/// A snapshot holding non-finite lane returns must survive JSON, which has no NaN or infinity:
/// finite lanes stay numbers and non-finite ones travel as named strings.
#[cfg(feature = "serde")]
#[test]
fn vector_record_episode_statistics_state_json_round_trip_keeps_non_finite_returns() {
    use gymnasium_core::wrappers::vector_record_episode_statistics::VectorRecordEpisodeStatisticsState;

    let state = VectorRecordEpisodeStatisticsState {
        episode_returns: vec![1.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY],
        episode_lengths: vec![1, 2, 3, 4],
    };
    let json = serde_json::to_string(&state).unwrap();
    assert_eq!(
        json,
        r#"{"episode_returns":[1.5,"NaN","inf","-inf"],"episode_lengths":[1,2,3,4]}"#
    );
    let restored: VectorRecordEpisodeStatisticsState = serde_json::from_str(&json).unwrap();
    let bits = |returns: &[f64]| {
        returns
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        bits(&restored.episode_returns),
        bits(&state.episode_returns)
    );
    assert_eq!(restored.episode_lengths, state.episode_lengths);
    let mut wrapper: VectorRecordEpisodeStatistics<CounterVectorEnv> =
        VectorRecordEpisodeStatistics::new();
    wrapper
        .set_state(restored)
        .expect("a JSON-restored snapshot must install");
}
