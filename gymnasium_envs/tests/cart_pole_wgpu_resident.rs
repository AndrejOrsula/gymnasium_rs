//! The `WgpuResidentCartPole` multi-step wedge API end-to-end: `reset` + `step_k` run a
//! GPU-resident rollout (state never leaves the device between steps; physics, termination,
//! reward and NextStep autoreset all on-device via an in-kernel PRNG) and return the whole
//! K-step sequence with a single host sync. Only under `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use gymnasium_envs::WgpuResidentCartPole;

#[test]
fn wgpu_resident_step_k_collects_and_autoresets() {
    let n = 8usize;
    let mut env = WgpuResidentCartPole::new(n, 42);
    assert_eq!(env.num_envs(), n);

    // Reset draws fresh on-device init states in the CartPole reset range.
    let init = env.reset();
    assert_eq!(init.len(), n);
    for o in &init {
        assert!(
            (-0.05..0.05).contains(&o[0]),
            "init x {} not in reset range",
            o[0]
        );
    }

    // Push right every step: each lane drifts to x > 2.4, terminates, and autoresets.
    let k = 250usize;
    let actions: Vec<Vec<u32>> = (0..k).map(|_| vec![1u32; n]).collect();
    let roll = env.step_k(&actions);

    assert_eq!(roll.observations.len(), k, "K observation rows");
    assert_eq!(roll.observations[0].len(), n, "N lanes per row");
    assert_eq!(roll.rewards.len(), k);
    assert_eq!(roll.terminated.len(), k);
    assert_eq!(roll.first.len(), k);

    // Constant push must terminate some lane, and a terminated lane must autoreset.
    let any_term = roll.terminated.iter().flatten().any(|&t| t);
    let any_reset = roll.first.iter().flatten().any(|&f| f);
    assert!(any_term, "constant push should terminate at least one lane");
    assert!(
        any_reset,
        "a terminated lane should autoreset on-device (first=1)"
    );

    // Reward semantics: reset steps score 0, live steps score 1.
    for (kk, (rew_row, first_row)) in roll.rewards.iter().zip(&roll.first).enumerate() {
        for (i, (&r, &f)) in rew_row.iter().zip(first_row).enumerate() {
            if f {
                assert_eq!(r, 0.0, "reset step {kk} lane {i}: reward must be 0");
            } else {
                assert_eq!(r, 1.0, "live step {kk} lane {i}: reward must be 1");
            }
        }
    }

    // A reset lane's observation is a fresh state back in the reset range.
    let mut checked = 0usize;
    for (kk, first_row) in roll.first.iter().enumerate() {
        for (i, &f) in first_row.iter().enumerate() {
            if f {
                let x = roll.observations[kk][i][0];
                assert!((-0.05..0.05).contains(&x), "reset obs x {x} out of range");
                checked += 1;
            }
        }
    }
    assert!(
        checked > 0,
        "should have verified at least one reset observation"
    );
    println!(
        "WgpuResidentCartPole step_k: {k} steps x {n} lanes, {checked} on-device autoresets observed (one host sync)"
    );
}
