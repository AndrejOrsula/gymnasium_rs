//! `VectorNormalizeReward`: shared reward statistics with per-lane discounted-return accumulators — scalar equivalence, autoreset skip policy, width guards, non-finite rejection, and state round-trips.

use gymnasium_core::wrappers::normalize_reward::NormalizeReward;
use gymnasium_core::wrappers::vector::{VectorWrapper, WrappedVectorEnv};
use gymnasium_core::wrappers::vector_normalize_reward::{
    VectorNormalizeReward, VectorNormalizeRewardState,
};
use gymnasium_core::{
    Env, GymnasiumError, SyncVectorEnv, VectorAutoResetMode, VectorEnv, VectorInfo,
    VectorResetOptions, VectorStepReturn, WrappedEnv, Wrapper,
};
use ndarray::{Array, IxDyn};

use crate::{
    actions, error_string, scalar_action, single_worker_env, split_env, CounterEnv,
    NativeCounterVectorEnv,
};

#[test]
fn vector_normalize_reward_matches_the_scalar_wrapper_for_a_single_worker() {
    // A one-lane vector env is exactly the scalar case, so `VectorNormalizeReward` must reproduce
    // `NormalizeReward` bit for bit — including the running statistics it accumulates.
    let mut vector = WrappedVectorEnv::new(
        single_worker_env(20, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    let mut scalar = WrappedEnv::new(CounterEnv::with(0, 20).unwrap())
        .with_wrapper(NormalizeReward::new().with_gamma(0.5));

    vector.reset(VectorResetOptions::new()).unwrap();
    scalar.reset().unwrap();

    for step_index in 0..6 {
        let vector_step = vector.step(actions(&[0])).unwrap();
        let scalar_step = scalar.step(scalar_action(0)).unwrap();

        assert_eq!(
            vector_step.rewards[0].to_bits(),
            scalar_step.reward.to_bits(),
            "step {step_index}: vector lane 0 must normalize bit-identically to the scalar wrapper"
        );
    }

    let vector_state = vector.wrapper.state();
    // The scalar wrapper is behind `WrappedEnv`'s boxed wrapper list, so its statistics are
    // compared through the values the vector wrapper must have matched: same sample sequence,
    // same Welford update order, one lane.
    assert_eq!(
        vector_state.count, 6,
        "one lane over six steps folds exactly six discounted returns"
    );
    assert_eq!(
        vector_state.discounted_returns.len(),
        1,
        "the accumulator vector is sized to num_envs"
    );
    // gamma = 0.5 with rewards 1, 2, 3, 4, 5, 6 (CounterEnv rewards its step index).
    let mut expected_return = 0.0_f64;
    for reward in 1..=6 {
        expected_return = expected_return * 0.5 + f64::from(reward);
    }
    assert_eq!(
        vector_state.discounted_returns[0], expected_return,
        "the lane accumulator is the discounted return of the whole episode so far"
    );
}

#[test]
fn vector_normalize_reward_shares_statistics_and_restarts_only_the_ended_lane() {
    // Lane 0 terminates on step 2, lane 1 keeps going. Under `NextStep` autoreset lane 0 then
    // contributes a synthetic reset entry on step 3, which must be skipped entirely.
    let mut vector = WrappedVectorEnv::new(
        split_env(2, 10, VectorAutoResetMode::NextStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(step.terminations, vec![false, false]);
    assert_eq!(
        vector.wrapper.count(),
        2,
        "both lanes fold into the one shared estimator on every step"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[1.0, 1.0],
        "both lanes accumulated reward 1"
    );

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.terminations,
        vec![true, false],
        "only lane 0 terminates at terminal_at = 2"
    );
    assert_eq!(
        vector.wrapper.count(),
        4,
        "the terminating lane still contributes its final discounted return"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "the ended lane restarts; the running lane keeps accumulating (1 * 0.5 + 2)"
    );

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.auto_reset_mask,
        vec![true, false],
        "lane 0 is the NextStep synthetic reset entry"
    );
    assert_eq!(
        vector.wrapper.count(),
        5,
        "the synthetic autoreset entry must not advance the shared estimator"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 4.25],
        "the skipped lane stays at zero; the running lane is 2.5 * 0.5 + 3"
    );
    assert_eq!(
        step.rewards[0], 0.0,
        "the synthetic reset entry's placeholder reward is passed through untouched"
    );
    assert_ne!(
        step.rewards[1], 3.0,
        "the real transition's reward was rescaled by the shared running deviation"
    );
}

#[test]
fn vector_normalize_reward_zeroes_only_the_lanes_a_partial_reset_touched() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(vector.wrapper.discounted_returns(), &[2.5, 2.5]);

    let count_before = vector.wrapper.count();
    vector
        .reset(VectorResetOptions::new().with_reset_mask(vec![true, false]))
        .unwrap();
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "a partial reset zeroes only the masked lane's accumulator"
    );
    assert_eq!(
        vector.wrapper.count(),
        count_before,
        "resets never discard the shared running statistics"
    );

    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 0.0],
        "a full reset zeroes every lane's accumulator"
    );
    assert_eq!(
        vector.wrapper.count(),
        count_before,
        "a full reset still keeps the shared running statistics"
    );
}

#[test]
fn vector_normalize_reward_reset_rejects_invalid_configuration_before_wrapper_mutation() {
    for mut wrapper in [
        VectorNormalizeReward::new().with_gamma(f64::NAN),
        VectorNormalizeReward::new().with_epsilon(0.0),
    ] {
        wrapper
            .set_state(VectorNormalizeRewardState {
                discounted_returns: vec![2.5, 3.5],
                mean: 1.0,
                m2: 0.5,
                count: 2,
            })
            .unwrap();
        let mut vector =
            WrappedVectorEnv::new(split_env(10, 10, VectorAutoResetMode::Disabled), wrapper);
        let before = vector.wrapper.state();
        let provider_before = vector
            .env
            .envs()
            .iter()
            .map(|env| env.state)
            .collect::<Vec<_>>();

        let error = match vector.reset(VectorResetOptions::new()) {
            Ok(_) => panic!("invalid configuration must reject reset"),
            Err(error) => error,
        };

        assert!(error.to_string().contains("must be"), "{error}");
        assert_eq!(vector.wrapper.state(), before);
        assert_eq!(
            vector
                .env
                .envs()
                .iter()
                .map(|env| env.state)
                .collect::<Vec<_>>(),
            provider_before,
            "invalid wrapper configuration must fail before resetting workers"
        );
    }
}

#[test]
fn vector_normalize_reward_step_rejects_invalid_configuration_before_worker_mutation() {
    for wrapper in [
        VectorNormalizeReward::new().with_gamma(1.0),
        VectorNormalizeReward::new().with_epsilon(0.0),
    ] {
        let mut env = split_env(10, 10, VectorAutoResetMode::Disabled);
        env.reset(VectorResetOptions::new()).unwrap();
        let provider_before = env.envs().iter().map(|env| env.state).collect::<Vec<_>>();
        let mut vector = WrappedVectorEnv::new(env, wrapper);
        let wrapper_before = vector.wrapper.state();

        let error = vector
            .step(actions(&[0, 0]))
            .err()
            .expect("invalid configuration must reject step");

        assert!(error.to_string().contains("must be"), "{error}");
        assert_eq!(vector.wrapper.state(), wrapper_before);
        assert_eq!(
            vector
                .env
                .envs()
                .iter()
                .map(|env| env.state)
                .collect::<Vec<_>>(),
            provider_before,
            "invalid wrapper configuration must fail before stepping workers"
        );
    }
}

#[test]
fn vector_normalize_reward_rejects_gamma_outside_the_unit_interval() {
    type Wrapper = VectorNormalizeReward<SyncVectorEnv<CounterEnv>>;
    for gamma in [1.0, 1.5, -0.1] {
        assert!(
            Wrapper::new().try_with_gamma(gamma).is_err(),
            "gamma {gamma} must be rejected by try_with_gamma"
        );
    }
    assert!(Wrapper::new().try_with_gamma(0.0).is_ok());
    assert!(Wrapper::new().try_with_gamma(0.99).is_ok());

    // A lenient builder value outside [0, 1) is rejected by the next wrapper
    // operation before any wrapper state changes.
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(1.0),
    );
    let before = vector.wrapper.state();
    let error = match vector.reset(VectorResetOptions::new()) {
        Ok(_) => panic!("gamma = 1.0 must reject the wrapped reset"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("gamma"), "{error}");
    assert_eq!(vector.wrapper.state(), before);
}

#[test]
fn vector_normalize_reward_state_round_trip_reproduces_bit_identical_normalization() {
    let mut original = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.9),
    );
    original.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        original.step(actions(&[0, 0])).unwrap();
    }

    let snapshot = original.wrapper.state();
    let mut restored = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new().with_gamma(0.9),
    );
    restored.reset(VectorResetOptions::new()).unwrap();
    for _ in 0..3 {
        restored.env.step(actions(&[0, 0])).unwrap();
    }
    restored
        .wrapper
        .set_state(snapshot.clone())
        .expect("restoring a freshly snapshotted state must succeed");
    assert_eq!(
        restored.wrapper.state(),
        snapshot,
        "state() immediately after set_state() must equal the snapshot"
    );

    let original_step = original.step(actions(&[0, 0])).unwrap();
    let restored_step = restored.step(actions(&[0, 0])).unwrap();
    for lane in 0..2 {
        assert_eq!(
            original_step.rewards[lane].to_bits(),
            restored_step.rewards[lane].to_bits(),
            "lane {lane}: the restored wrapper must reproduce bit-identical output"
        );
    }
    assert_eq!(original.wrapper.state(), restored.wrapper.state());
}

#[test]
fn vector_normalize_reward_set_state_rejects_a_vector_width_mismatch() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let mut snapshot = vector.wrapper.state();
    assert_eq!(snapshot.discounted_returns.len(), 2);
    snapshot.discounted_returns.push(0.0);

    let message = error_string(vector.wrapper.set_state(snapshot));
    assert!(
        message.contains("3 discounted return(s)") && message.contains("2 vector worker(s)"),
        "unexpected error message: {message}"
    );
}

#[test]
fn vector_normalize_reward_rejects_established_width_drift_before_provider_step() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.step(actions(&[0])));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established wrapper width must be rejected before the provider step mutates a lane"
    );
}

#[test]
fn vector_normalize_reward_rejects_established_width_drift_before_provider_reset() {
    let mut vector = WrappedVectorEnv::new(
        NativeCounterVectorEnv::new(2, 10, VectorAutoResetMode::Disabled).unwrap(),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    vector.step(actions(&[0, 0])).unwrap();

    vector.env.states.pop();
    vector.env.done.pop();
    let provider_before = vector.env.states.clone();

    let message = error_string(vector.reset(VectorResetOptions::new()));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 1"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.env.states, provider_before,
        "established wrapper width must be rejected before the provider reset mutates a lane"
    );
}

// --- Additional coverage ------------------------------------------------------------------

#[test]
fn vector_normalize_reward_counts_the_real_terminal_reward_of_a_same_step_autoreset_lane() {
    // Under `SameStep` autoreset a terminating worker is reset *within* the same call, so
    // `auto_reset_mask[i]` is set while `rewards[i]` is the worker's REAL terminal reward. Such a
    // lane must therefore be processed normally — this test pins the
    // `NextStepAutoReset`-only skip against the literal `auto_reset_mask` reading, which would
    // silently discard this reward and never restart the lane.
    let mut vector = WrappedVectorEnv::new(
        split_env(2, 10, VectorAutoResetMode::SameStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    vector.reset(VectorResetOptions::new()).unwrap();

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(step.terminations, vec![false, false]);
    assert_eq!(vector.wrapper.count(), 2);
    assert_eq!(vector.wrapper.discounted_returns(), &[1.0, 1.0]);

    let step = vector.step(actions(&[0, 0])).unwrap();
    assert_eq!(
        step.terminations,
        vec![true, false],
        "lane 0 terminates at terminal_at = 2"
    );
    assert_eq!(
        step.auto_reset_mask,
        vec![true, false],
        "SameStep autoreset marks the terminating lane, unlike the NextStep synthetic entry"
    );
    assert_eq!(
        step.final_observation_mask,
        vec![true, false],
        "the SameStep terminal observation is carried separately"
    );

    assert_eq!(
        vector.wrapper.count(),
        4,
        "BOTH lanes fold this step: the SameStep lane's terminal reward is real, not synthetic"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 2.5],
        "the SameStep lane's accumulator restarts within the same call; the other lane continues"
    );

    // Shared statistics over the folded discounted returns [1, 1, 2.5, 2.5] (all exact in f64):
    // mean 1.75, m2 2.25. If the terminating lane had been skipped these would be 1 / 1.5 / 3.
    let state = vector.wrapper.state();
    assert_eq!(state.count, 4);
    assert_eq!(
        state.mean, 1.75,
        "shared running mean over all four samples"
    );
    assert_eq!(state.m2, 2.25, "shared Welford m2 over all four samples");

    // The terminal reward is rescaled by statistics that ALREADY include its own discounted
    // return (samples [1, 1, 2.5] => variance 0.5), which pins the ordering: the accumulator is
    // zeroed only AFTER `stats.update` and the division.
    let expected = (2.0_f64 / (0.5_f64 + 1e-8).sqrt()) as f32;
    assert_eq!(
        step.rewards[0].to_bits(),
        expected.to_bits(),
        "the SameStep terminal reward is normalized, and by post-update statistics"
    );
}

#[test]
fn vector_normalize_reward_state_fields_track_the_scalar_wrapper_across_a_termination() {
    // Arm B of the N = 1 equivalence check: drive a bare scalar `NormalizeReward` directly (rather
    // than through `WrappedEnv`) so its `state()` is reachable, and compare EVERY state field --
    // `mean` in particular is invisible in a reward-only comparison, because the rescaling never
    // subtracts it.
    //
    // The run deliberately crosses an episode boundary (terminal_at = 3, six steps). The scalar
    // arm zeroes its accumulator via `post_reset` exactly where the vector arm zeroes on
    // `terminated`, so the scalar wrapper is a bitwise oracle for the zeroing placement too.
    let mut vector = WrappedVectorEnv::new(
        single_worker_env(3, VectorAutoResetMode::NextStep),
        VectorNormalizeReward::new().with_gamma(0.5),
    );
    let mut scalar = NormalizeReward::<CounterEnv>::new().with_gamma(0.5);
    // `wrap_reward`/`post_reset` ignore the `&E` argument; this instance is never stepped.
    let scalar_env = CounterEnv::with(0, 3).unwrap();
    // A twin env producing the identical raw reward stream to feed the scalar arm.
    let mut raw_env = CounterEnv::with(0, 3).unwrap();
    raw_env.reset().unwrap();
    vector.reset(VectorResetOptions::new()).unwrap();

    let mut processed = 0_usize;
    let mut skipped = 0_usize;
    for step_index in 0..6 {
        let vector_step = vector.step(actions(&[0])).unwrap();

        if vector_step.auto_reset_mask[0] {
            // NextStep synthetic entry: a scalar wrapper never observes this transition at all.
            skipped += 1;
            continue;
        }
        processed += 1;

        let raw = raw_env.step(scalar_action(0)).unwrap();
        assert_eq!(
            vector_step.terminations[0], raw.terminated,
            "step {step_index}: the twin env must stay in lockstep with the vector lane"
        );

        let mut expected = raw.reward;
        Wrapper::wrap_reward(&mut scalar, &scalar_env, &mut expected).unwrap();
        assert_eq!(
            vector_step.rewards[0].to_bits(),
            expected.to_bits(),
            "step {step_index}: vector lane 0 must normalize bit-identically to the scalar wrapper"
        );

        if raw.terminated || raw.truncated {
            Wrapper::post_reset(&mut scalar, &scalar_env).unwrap();
            raw_env.reset().unwrap();
        }

        let vector_state = vector.wrapper.state();
        let scalar_state = scalar.state();
        assert_eq!(
            vector_state.mean.to_bits(),
            scalar_state.mean.to_bits(),
            "step {step_index}: shared running mean must match the scalar wrapper bit for bit"
        );
        assert_eq!(
            vector_state.m2.to_bits(),
            scalar_state.m2.to_bits(),
            "step {step_index}: Welford m2 must match the scalar wrapper bit for bit"
        );
        assert_eq!(
            vector_state.count, scalar_state.count,
            "step {step_index}: sample count must match the scalar wrapper"
        );
        assert_eq!(
            vector_state.discounted_returns[0].to_bits(),
            scalar_state.discounted_return.to_bits(),
            "step {step_index}: the lane accumulator must match the scalar wrapper, including the \
             restart at the episode boundary"
        );
    }

    assert_eq!(
        (processed, skipped),
        (5, 1),
        "terminal_at = 3 over six steps yields five real transitions and one synthetic entry"
    );
    assert_eq!(
        vector.wrapper.state().count,
        5,
        "only the five real transitions were folded into the statistics"
    );
}

#[test]
fn vector_normalize_reward_rejects_a_step_return_whose_lane_count_changed() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    // Establishes num_envs = 2.
    vector.reset(VectorResetOptions::new()).unwrap();
    assert_eq!(vector.wrapper.discounted_returns().len(), 2);

    // A real `VectorEnv` cannot change width mid-run, so drive the hook directly with a
    // hand-built three-lane step return: the accumulators are per-lane, so silently accepting a
    // different width would re-attribute every lane's discounted return.
    let mut mismatched: VectorStepReturn<SyncVectorEnv<CounterEnv>> = VectorStepReturn {
        observations: Array::from_shape_vec(IxDyn(&[3, 1]), vec![0.0_f32; 3]).unwrap(),
        rewards: vec![1.0, 1.0, 1.0],
        terminations: vec![false; 3],
        truncations: vec![false; 3],
        infos: VectorInfo::new(3),
        auto_reset_mask: vec![false; 3],
        final_observation_mask: vec![false; 3],
        final_observations: None,
        final_infos: VectorInfo::new(3),
    };

    let message = error_string(VectorWrapper::wrap_step_return(
        &mut vector.wrapper,
        &vector.env,
        &mut mismatched,
    ));
    assert!(
        message.contains("established for 2 vector worker(s)") && message.contains("got 3"),
        "unexpected error message: {message}"
    );
    assert_eq!(
        vector.wrapper.discounted_returns(),
        &[0.0, 0.0],
        "a rejected step return must leave the accumulators untouched"
    );
    assert_eq!(
        vector.wrapper.count(),
        0,
        "a rejected step return must not advance the shared statistics"
    );
}

#[test]
fn vector_normalize_reward_rejects_non_finite_rewards_before_mutation() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    let state_before = vector.wrapper.state();

    let mut step = vector.env.step(actions(&[0, 0])).unwrap();
    step.rewards[1] = f32::NAN;
    let error = VectorWrapper::wrap_step_return(&mut vector.wrapper, &vector.env, &mut step)
        .expect_err("a non-finite reward must be rejected");

    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert!(step.rewards[0].is_finite());
    assert!(step.rewards[1].is_nan());
    assert_eq!(vector.wrapper.state(), state_before);
}

#[test]
fn vector_normalize_reward_rejects_non_finite_restored_state_before_mutation() {
    let mut vector = WrappedVectorEnv::new(
        split_env(10, 10, VectorAutoResetMode::Disabled),
        VectorNormalizeReward::new(),
    );
    vector.reset(VectorResetOptions::new()).unwrap();
    let before = vector.wrapper.state();
    let mut invalid = before.clone();
    invalid.mean = f64::NAN;

    let error = vector
        .wrapper
        .set_state(invalid)
        .expect_err("non-finite restored statistics must be rejected");

    assert!(matches!(error, GymnasiumError::ValueError(_)));
    assert_eq!(vector.wrapper.state(), before);
}

#[test]
fn reward_set_state_checked_refuses_a_wrong_lane_count_on_a_fresh_wrapper() {
    // The previously-vacuous case: a FRESH wrapper has no established `num_envs`, so plain
    // `set_state` adopts any internally consistent lane count.
    let three_lanes = VectorNormalizeRewardState {
        discounted_returns: vec![0.5, -0.25, 1.0],
        mean: 0.5,
        m2: 3.0,
        count: 9,
    };
    let mut wrapper = VectorNormalizeReward::<SyncVectorEnv<CounterEnv>>::new();

    let err = wrapper
        .set_state_checked(three_lanes.clone(), 2)
        .expect_err("a declared worker count of 2 must refuse a 3-lane state on a fresh wrapper");
    assert!(matches!(err, GymnasiumError::ValueError(_)));
    assert_eq!(
        wrapper.discounted_returns(),
        &[] as &[f64],
        "the refused state must not be installed"
    );

    wrapper
        .set_state_checked(three_lanes.clone(), 3)
        .expect("the matching declared worker count must be accepted");
    assert_eq!(wrapper.state(), three_lanes);

    // An empty state declares no lane count and restores against any declared worker count.
    let mut fresh = VectorNormalizeReward::<SyncVectorEnv<CounterEnv>>::new();
    fresh
        .set_state_checked(
            VectorNormalizeRewardState {
                discounted_returns: Vec::new(),
                mean: 0.0,
                m2: 0.0,
                count: 0,
            },
            4,
        )
        .expect("an empty state is width-agnostic");
    let err = fresh
        .set_state_checked(three_lanes, 0)
        .expect_err("a zero declared worker count is meaningless and must be refused");
    assert!(matches!(err, GymnasiumError::ValueError(_)));
}
