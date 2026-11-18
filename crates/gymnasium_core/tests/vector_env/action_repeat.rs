//! `ActionRepeat` on the vector path: a lane that ends mid-repeat reports its pre-reset elapsed
//! count (< n) in `final_infos` — the unconditional pre-reset info clone the autoreset layer
//! already draws — while alive lanes report the full count in `infos`.

use gymnasium_core::{
    ActionRepeat, ELAPSED_STEPS_KEY, InfoValue, SyncVectorEnv, VectorAutoResetMode, VectorEnv,
    VectorResetOptions,
};

use crate::CounterEnv;

#[test]
fn action_repeat_elapsed_count_rides_final_infos_when_a_lane_ends_mid_repeat() {
    // Lane 0 terminates at state 2 (mid-repeat for n = 3); lane 1 stays alive well past it.
    let mut env = SyncVectorEnv::from_envs(
        vec![
            ActionRepeat::try_new(
                CounterEnv::with(0, 2).expect("the counter worker configuration is valid"),
                3,
            )
            .expect("the repeat count is positive"),
            ActionRepeat::try_new(
                CounterEnv::with(1, 10).expect("the counter worker configuration is valid"),
                3,
            )
            .expect("the repeat count is positive"),
        ],
        VectorAutoResetMode::SameStep,
    )
    .expect("the vector environment has two valid workers");
    env.reset(VectorResetOptions::new())
        .expect("the vector environment resets successfully");

    let step = env
        .step(crate::actions(&[0, 1]))
        .expect("both action repeats complete successfully");
    assert_eq!(step.terminations, vec![true, false]);

    // The ended lane's PRE-reset elapsed count (2 executed sub-steps, < 3) rides `final_infos`
    // as a per-lane U64; the alive lane contributes nothing there.
    assert_eq!(
        step.final_infos
            .get(ELAPSED_STEPS_KEY)
            .expect("the ended lane reports elapsed steps in final info"),
        &[Some(InfoValue::U64(2)), None]
    );
    // Post-reset `infos`: lane 0 carries the reset info (no elapsed key — absence is the
    // consumer's dt = 1 backfill), lane 1 carries the full repeat count.
    assert_eq!(
        step.infos
            .get(ELAPSED_STEPS_KEY)
            .expect("the alive lane reports its elapsed steps in info"),
        &[None, Some(InfoValue::U64(3))]
    );
    // Rewards are the per-lane Float sums of executed sub-steps: 1 + 2 and 1 + 2 + 3.
    assert_eq!(step.rewards, vec![3.0, 6.0]);
}
