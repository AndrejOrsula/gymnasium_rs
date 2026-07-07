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

/// `obs_packed_handle` packs the four per-dim resident state arrays into one row-major
/// `[N, OBS_DIM]` device buffer (the shape a policy net / the Burn bridge wants). It must
/// equal the current state — here the fresh init returned by `reset` — lane-for-lane.
#[test]
fn wgpu_resident_obs_packed_handle_matches_per_dim_state() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 6usize;
    let mut env = WgpuResidentCartPole::new(n, 7);
    let init = env.reset(); // Vec<[f32; 4]> — the current resident state after reset.

    let handle = env.obs_packed_handle();
    let client = WgpuRuntime::client(&Default::default());
    let packed = f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
    assert_eq!(packed.len(), n * 4, "packed obs must be [N, OBS_DIM]");

    for (i, row) in init.iter().enumerate() {
        for (d, &want) in row.iter().enumerate() {
            assert_eq!(
                packed[i * 4 + d],
                want,
                "lane {i} dim {d}: packed obs must match the per-dim resident state"
            );
        }
    }
    println!("WgpuResidentCartPole obs_packed_handle: {n}x4 packed obs matches per-dim state");
}

/// `step_device` advances the resident rollout from an on-device action `Handle` (as an
/// on-device policy would produce), with no host actions: the state must change and a live
/// step must score reward 1.
#[test]
fn wgpu_resident_step_device_advances_from_device_action_handle() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 3);
    let _ = env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let read = |h| f32::from_bytes(&client.read_one_unchecked(h)).to_vec();
    let obs_before = read(env.obs_packed_handle());

    // A device action handle (all push-right), standing in for an on-device policy's output.
    let action = client.create_from_slice(u32::as_bytes(&vec![1u32; n]));
    let step = env.step_device(action);

    let reward = read(step.reward);
    let obs_after = read(env.obs_packed_handle());
    assert_eq!(reward.len(), n);
    assert!(
        reward.iter().all(|&r| r == 1.0),
        "live step reward must be 1"
    );
    assert_ne!(
        obs_before, obs_after,
        "state must advance after step_device"
    );
    println!("WgpuResidentCartPole step_device: advanced {n} lanes from a device action handle");
}

/// The resident kernels tile across a `CubeCount` grid, so `num_envs` may exceed one
/// workgroup (a single-cube launch caps at the device max, ~1024). N = 2048 forces tiling:
/// every lane must still init, step, terminate and autoreset correctly across cube boundaries.
#[test]
fn wgpu_resident_step_k_tiles_beyond_one_workgroup() {
    let n = 2048usize; // > any device's max threads-per-workgroup -> requires CubeCount tiling
    let mut env = WgpuResidentCartPole::new(n, 5);

    let init = env.reset();
    assert_eq!(init.len(), n);
    for o in &init {
        assert!(
            (-0.05..0.05).contains(&o[0]),
            "every tiled lane must init in range"
        );
    }

    let k = 40usize;
    let actions: Vec<Vec<u32>> = (0..k).map(|_| vec![1u32; n]).collect();
    let roll = env.step_k(&actions);
    assert_eq!(roll.observations.len(), k);
    assert_eq!(roll.observations[0].len(), n);
    // Step 0 has no prior termination, so every one of the N tiled lanes takes a live step.
    assert!(
        roll.rewards[0].iter().all(|&r| r == 1.0),
        "all {n} tiled lanes must step live on step 0"
    );
    // Constant push terminates + autoresets somewhere across the tiles.
    assert!(roll.terminated.iter().flatten().any(|&t| t));
    assert!(roll.first.iter().flatten().any(|&f| f));
    println!("WgpuResidentCartPole tiled: {n} lanes (> 1 workgroup) x {k} steps ran across a CubeCount grid");
}

/// `render_packed_handle` draws each lane's state to an on-device `[N, C, H, W]` image: it must
/// light some pixels, respond to state changes, and encode cart position (pushing right shifts
/// the cart's brightness into the right half of the frame).
#[test]
fn wgpu_resident_render_encodes_cart_position() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 4usize;
    let (c, h, w) = (
        WgpuResidentCartPole::RENDER_C,
        WgpuResidentCartPole::RENDER_H,
        WgpuResidentCartPole::RENDER_W,
    );
    let mut env = WgpuResidentCartPole::new(n, 1);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();

    let img0 = read(env.render_packed_handle());
    assert_eq!(img0.len(), n * c * h * w, "render is [N, C, H, W]");
    assert!(
        img0.iter().any(|&v| v > 0.5),
        "render must light some pixels"
    );

    // Push right for a bounded window (x grows positive, no termination): the cart moves right.
    let actions: Vec<Vec<u32>> = (0..40).map(|_| vec![1u32; n]).collect();
    let _ = env.step_k(&actions);
    let img1 = read(env.render_packed_handle());
    assert!(img0 != img1, "render must change as the state changes");

    // Brightness of channel 0's cart band (bottom 3 rows) in the RIGHT half, summed over lanes.
    let right_cart_mass = |img: &[f32]| -> f32 {
        let mut s = 0.0f32;
        for lane in 0..n {
            let base = lane * c * h * w; // channel 0
            for r in (h - 3)..h {
                for col in (w / 2)..w {
                    s += img[base + r * w + col];
                }
            }
        }
        s
    };
    let before = right_cart_mass(&img0);
    let after = right_cart_mass(&img1);
    assert!(
        after > before,
        "pushing right must shift the cart's brightness rightward: before={before} after={after}"
    );
    println!("WgpuResidentCartPole render: {n}x{c}x{h}x{w} on-device; cart right-mass {before} -> {after} after pushing right");
}

/// The render's element count (`N·C·H·W`) overflows a 1D cube grid's 65535-per-dim limit at
/// large N, so `render_packed_handle` tiles across a 2D grid. N = 9000 forces it: every lane —
/// including the LAST — must still render (a mis-linearized `ABSOLUTE_POS` would drop the tail).
#[test]
fn wgpu_resident_render_2d_grid_covers_all_lanes() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 9000usize; // num_cubes = n*C*H*W/64 > 65535 -> 2D cube grid
    let (c, h, w) = (
        WgpuResidentCartPole::RENDER_C,
        WgpuResidentCartPole::RENDER_H,
        WgpuResidentCartPole::RENDER_W,
    );
    let mut env = WgpuResidentCartPole::new(n, 2);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let img = f32::from_bytes(&client.read_one_unchecked(env.render_packed_handle())).to_vec();

    assert_eq!(img.len(), n * c * h * w);
    assert!(
        img.iter().all(|&v| (0.0..=1.0).contains(&v)),
        "render values must be in [0, 1]"
    );
    let last = &img[(n - 1) * c * h * w..];
    assert!(
        last.iter().any(|&v| v > 0.5),
        "the last lane must render under the 2D cube grid"
    );
    println!(
        "WgpuResidentCartPole render: {n} lanes rendered across a 2D cube grid (tail lane ok)"
    );
}
