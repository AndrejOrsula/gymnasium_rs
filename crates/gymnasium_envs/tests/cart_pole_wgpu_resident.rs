//! The `WgpuResidentCartPole` multi-step wedge API end-to-end: `reset` + `step_k` run a
//! GPU-resident rollout (state never leaves the device between steps; physics, termination,
//! reward and NextStep autoreset all on-device via an in-kernel PRNG) and return the whole
//! K-step sequence with one batched read of its retained summary buffers. Only under
//! `--features cubecl-wgpu`.
#![cfg(feature = "cubecl-wgpu")]

use cubecl::server::Handle;
use gymnasium_core::{BackendKind, CubeClWgpuBuffer, DeviceDType, DeviceKind, VectorAutoResetMode};
use gymnasium_envs::{ResidentPixelEnv, WgpuResidentCartPole};

/// The packed `[N, OBS_DIM]` STATE observation as a raw handle to read back, taken through the
/// typed lease that is now the only door onto it.
fn obs_handle(env: &WgpuResidentCartPole) -> Handle {
    env.obs_packed_buffer()
        .expect("resident obs lease metadata must match its allocation")
        .into_handle()
}

/// The `[N, C, H, W]` pixel render as a raw handle to read back, via the typed lease.
fn render_handle(env: &WgpuResidentCartPole) -> Handle {
    ResidentPixelEnv::render_packed_buffer(env)
        .expect("resident render lease metadata must match its allocation")
        .into_handle()
}

/// A typed `[N]` `u32` action lease over a handle allocated by the default WGPU client.
fn action_lease(
    handle: Handle,
    shape: Vec<usize>,
) -> gymnasium_core::GymnasiumResult<CubeClWgpuBuffer> {
    use cubecl::wgpu::WgpuDevice;

    // SAFETY: every caller below allocates `handle` from the default WGPU client, which is the
    // client whose selector is `WgpuDevice::default()`.
    unsafe {
        CubeClWgpuBuffer::try_from_handle(handle, shape, DeviceDType::U32, WgpuDevice::default())
    }
}

#[test]
fn wgpu_resident_constructor_is_fallible_and_device_explicit() {
    use cubecl::wgpu::WgpuDevice;

    let error = match WgpuResidentCartPole::try_new(0, 1) {
        Err(error) => error,
        Ok(_) => panic!("zero resident lanes must be rejected without initializing WGPU"),
    };
    assert!(error.to_string().contains("num_envs must be at least 1"));

    // `new` intentionally keeps its compatibility panic contract; fallible callers use `try_new`.
    assert!(std::panic::catch_unwind(|| WgpuResidentCartPole::new(0, 1)).is_err());

    let render_width = WgpuResidentCartPole::RENDER_C
        * WgpuResidentCartPole::RENDER_H
        * WgpuResidentCartPole::RENDER_W;
    let too_many_for_render = (u32::MAX as usize / render_width) + 1;
    let error = match WgpuResidentCartPole::try_new(too_many_for_render, 1) {
        Err(error) => error,
        Ok(_) => panic!("render launch counts beyond u32 must fail before allocating"),
    };
    assert!(
        error.to_string().contains("CartPole render element count")
            && error.to_string().contains("u32 kernel-index limit")
    );

    let env = WgpuResidentCartPole::try_new_on(1, 1, WgpuDevice::default())
        .expect("explicit default-device construction");
    assert_eq!(env.device(), &WgpuDevice::default());
    assert_eq!(
        <WgpuResidentCartPole as ResidentPixelEnv>::device(&env),
        env.device()
    );
}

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
    let roll = env.step_k(&actions).expect("valid resident rollout");

    assert_eq!(roll.observations.len(), k, "K observation rows");
    assert_eq!(roll.observations[0].len(), n, "N lanes per row");
    assert_eq!(roll.rewards.len(), k);
    assert_eq!(roll.terminated.len(), k);
    assert_eq!(roll.truncated.len(), k);
    assert!(
        roll.truncated.iter().flatten().all(|&flag| !flag),
        "bare resident CartPole has no TimeLimit truncation"
    );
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
        "WgpuResidentCartPole step_k: {k} steps x {n} lanes, {checked} on-device autoresets observed (one batched summary-buffer read)"
    );
}

#[test]
fn wgpu_resident_host_actions_are_checked_atomically() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 43);
    env.reset_device();
    let client = WgpuRuntime::client(&Default::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
    let before = read(obs_handle(&env));

    // The second row is outside Discrete(2). The full K-row pre-pass must reject it before the
    // first valid row can launch and mutate the resident state.
    let error = env
        .step_k(&[vec![1u32; n], vec![2u32; n]])
        .expect_err("out-of-domain host action must fail before any launch");
    assert!(error.to_string().contains("CartPole step 1"));
    assert!(error.to_string().contains("must be in [0, 2)"));
    assert_eq!(read(obs_handle(&env)), before);

    // A malformed later row is rejected by the same pre-pass, including its exact lane width.
    let error = env
        .step_k(&[vec![1u32; n], vec![1u32; n - 1]])
        .expect_err("short host action row must fail before any launch");
    assert!(error.to_string().contains("CartPole step 1"));
    assert!(error.to_string().contains("got [3]"));
    assert_eq!(read(obs_handle(&env)), before);
}

/// `obs_packed_buffer` packs the four per-dim resident state arrays into one row-major
/// `[N, OBS_DIM]` device buffer (the shape a policy net / the Burn bridge wants). It must
/// equal the current state — here the fresh init returned by `reset` — lane-for-lane, and the
/// lease must describe that shape/dtype/device.
#[test]
fn wgpu_resident_obs_packed_buffer_matches_per_dim_state() {
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let n = 6usize;
    let mut env = WgpuResidentCartPole::new(n, 7);
    let init = env.reset(); // Vec<[f32; 4]> — the current resident state after reset.

    let lease = env
        .obs_packed_buffer()
        .expect("resident obs lease metadata must match its allocation");
    assert_eq!(lease.shape(), &[n, WgpuResidentCartPole::OBS_DIM]);
    assert_eq!(lease.dtype(), DeviceDType::F32);
    assert_eq!(lease.device(), &WgpuDevice::default());
    let client = WgpuRuntime::client(&Default::default());
    let packed = f32::from_bytes(&client.read_one_unchecked(lease.into_handle())).to_vec();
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
    println!("WgpuResidentCartPole obs_packed_buffer: {n}x4 packed obs matches per-dim state");
}

/// `step_device` advances the resident rollout from an on-device action lease (as an
/// on-device policy would produce), with no host actions: the state must change and a live
/// step must score reward 1.
#[test]
fn wgpu_resident_step_device_advances_from_device_action_lease() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 3);
    let _ = env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let read = |h| f32::from_bytes(&client.read_one_unchecked(h)).to_vec();
    let obs_before = read(obs_handle(&env));

    // A device action lease (all push-right), standing in for an on-device policy's output.
    let action = action_lease(
        client.create_from_slice(u32::as_bytes(&vec![1u32; n])),
        vec![n],
    )
    .expect("typed pixel action");
    let step = env.step_device(action).expect("typed resident step");

    let reward = read(step.reward_buffer().expect("reward lease").into_handle());
    let obs_after = read(obs_handle(&env));
    assert_eq!(reward.len(), n);
    assert!(
        reward.iter().all(|&r| r == 1.0),
        "live step reward must be 1"
    );
    assert_ne!(
        obs_before, obs_after,
        "state must advance after step_device"
    );
    println!("WgpuResidentCartPole step_device: advanced {n} lanes from a device action lease");
}

/// The typed action door is the ONLY door: a mis-described action is rejected either when the
/// lease is minted (byte extent, handle offsets) or by `step_device` (shape/dtype/device), and in
/// every case the resident state is left untouched.
#[test]
fn wgpu_resident_typed_pixel_step_rejects_wrong_actions_without_mutation() {
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    assert_eq!(
        <WgpuResidentCartPole as ResidentPixelEnv>::AUTO_RESET_MODE,
        VectorAutoResetMode::NextStep
    );

    let n = 4usize;
    let mut env = WgpuResidentCartPole::new(n, 29);
    let _ = env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
    let before = read(obs_handle(&env));

    // Too few bytes for `[N]` u32: rejected at the mint, so no lease ever reaches the env.
    let short_action = client.create_from_slice(u32::as_bytes(&vec![1u32; n - 1]));
    let error = action_lease(short_action, vec![n])
        .expect_err("wrong action byte length must fail before any lease exists");
    assert!(
        error
            .to_string()
            .contains("shape [4] with dtype u32 requires 16 bytes")
            && error.to_string().contains("got 12 bytes"),
        "error must report expected action shape and byte length: {error}"
    );
    assert_eq!(
        read(obs_handle(&env)),
        before,
        "rejected action must not advance resident state"
    );

    let mut invalid_offset_action = client.create_from_slice(u32::as_bytes(&vec![1u32; n]));
    invalid_offset_action.offset_start = Some((n * core::mem::size_of::<u32>() + 1) as u64);
    let error = action_lease(invalid_offset_action, vec![n])
        .expect_err("invalid raw handle offsets must fail without arithmetic underflow");
    assert!(
        error.to_string().contains("offsets") && error.to_string().contains("exceed"),
        "error must describe invalid handle offsets: {error}"
    );
    assert_eq!(read(obs_handle(&env)), before);

    // Right bytes, wrong SHAPE: the lease mints, and `step_device` rejects it before any launch.
    let wrong_shape = action_lease(
        client.create_from_slice(u32::as_bytes(&vec![1u32; n])),
        vec![2, 2],
    )
    .expect("metadata matches the raw byte extent");
    let error = env
        .step_device(wrong_shape)
        .expect_err("typed action shape must be checked before launch");
    assert!(error.to_string().contains("shape must be [4], got [2, 2]"));
    assert_eq!(read(obs_handle(&env)), before);

    // Right bytes and shape, wrong DTYPE: also rejected before any launch.
    // SAFETY: the handle is allocated here by the default WGPU client.
    let wrong_dtype = unsafe {
        CubeClWgpuBuffer::try_from_handle(
            client.create_from_slice(f32::as_bytes(&vec![1.0f32; n])),
            vec![n],
            DeviceDType::F32,
            WgpuDevice::default(),
        )
    }
    .expect("metadata matches the raw byte extent");
    let error = env
        .step_device(wrong_dtype)
        .expect_err("typed action dtype must be checked before launch");
    assert!(error.to_string().contains("dtype must be u32, got f32"));
    assert_eq!(read(obs_handle(&env)), before);

    // Correct metadata is not enough: device-resident values are checked by a provider-side
    // validation kernel before the environment kernel can mutate resident state.
    let invalid_value = action_lease(
        client.create_from_slice(u32::as_bytes(&vec![2u32; n])),
        vec![n],
    )
    .expect("metadata matches the raw byte extent");
    let error = env
        .step_device(invalid_value)
        .expect_err("out-of-domain device action must fail before launch");
    assert!(error.to_string().contains("outside [0, 2)"));
    assert_eq!(read(obs_handle(&env)), before);
}

#[test]
fn wgpu_resident_typed_pixel_buffers_preserve_transport_metadata() {
    use cubecl::prelude::*;
    use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

    let n = 2usize;
    let mut env = WgpuResidentCartPole::new(n, 37);
    let _ = env.reset();
    let client = WgpuRuntime::client(&Default::default());

    let render = ResidentPixelEnv::render_packed_buffer(&env)
        .expect("resident render metadata must match allocation");
    assert_eq!(
        render.shape(),
        &[
            n,
            WgpuResidentCartPole::RENDER_C,
            WgpuResidentCartPole::RENDER_H,
            WgpuResidentCartPole::RENDER_W,
        ]
    );
    assert_eq!(render.dtype(), DeviceDType::F32);
    assert_eq!(render.device(), &WgpuDevice::default());
    let metadata = render.metadata();
    assert_eq!(metadata.backend, BackendKind::CubeClWgpu);
    assert_eq!(
        metadata.device,
        DeviceKind::Provider {
            backend: "cubecl-wgpu",
            device: "DefaultDevice".to_string(),
        }
    );
    assert!(metadata.is_contiguous);

    let action = action_lease(
        client.create_from_slice(u32::as_bytes(&vec![1u32; n])),
        vec![n],
    )
    .expect("typed pixel action");
    let step = env.step_device(action).expect("typed resident step");
    assert_eq!(step.device(), env.device());
    assert_eq!(step.num_envs(), n);
    assert_eq!(step.auto_reset_mode(), VectorAutoResetMode::NextStep);
    assert_eq!(step.reward_buffer().unwrap().shape(), &[n]);
    assert_eq!(step.reward_buffer().unwrap().dtype(), DeviceDType::F32);
    assert_eq!(step.terminated_buffer().unwrap().dtype(), DeviceDType::U32);
    assert_eq!(step.truncated_buffer().unwrap().dtype(), DeviceDType::U32);
    assert_eq!(step.first_buffer().unwrap().dtype(), DeviceDType::U32);
    assert_eq!(
        step.observation_buffer().unwrap().shape(),
        &[
            n,
            WgpuResidentCartPole::RENDER_C,
            WgpuResidentCartPole::RENDER_H,
            WgpuResidentCartPole::RENDER_W,
        ]
    );
    assert_eq!(
        step.final_observation_buffer().unwrap().shape(),
        step.observation_buffer().unwrap().shape()
    );
    assert_eq!(step.infos().num_envs(), n);
    assert!(step.infos().is_empty());
    assert_eq!(step.final_infos().num_envs(), n);
    assert!(step.final_infos().is_empty());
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
    let roll = env.step_k(&actions).expect("valid resident rollout");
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
    println!(
        "WgpuResidentCartPole tiled: {n} lanes (> 1 workgroup) x {k} steps ran across a CubeCount grid"
    );
}

/// `render_packed_buffer` draws each lane's state to an on-device `[N, C, H, W]` image: it must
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

    let img0 = read(render_handle(&env));
    assert_eq!(img0.len(), n * c * h * w, "render is [N, C, H, W]");
    assert!(
        img0.iter().any(|&v| v > 0.5),
        "render must light some pixels"
    );

    // Push right for a bounded window (x grows positive, no termination): the cart moves right.
    let actions: Vec<Vec<u32>> = (0..40).map(|_| vec![1u32; n]).collect();
    let _ = env.step_k(&actions).expect("valid resident rollout");
    let img1 = read(render_handle(&env));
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
    println!(
        "WgpuResidentCartPole render: {n}x{c}x{h}x{w} on-device; cart right-mass {before} -> {after} after pushing right"
    );
}

/// The render's element count (`N·C·H·W`) overflows a 1D cube grid's 65535-per-dim limit at
/// large N, so the render tiles across a 2D grid. N = 9000 forces it: every lane —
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
    let img = f32::from_bytes(&client.read_one_unchecked(render_handle(&env))).to_vec();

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

/// The "action-signal extra refcount" — exact cause pinned. Since the raw-handle surface was
/// deleted (A4), `DeviceStep`'s typed signal accessors CLONE the transition's retained handle
/// instead of moving it out: the accessors take `&self` so one transition can be read
/// repeatedly, which costs +1 handle reference per minted lease while the `DeviceStep` is
/// alive. Consequences pinned here: (1) a minted signal lease shares its allocation with the
/// retained copy (`can_mut()` false — CubeCL's pool cannot recycle it and a copy-on-write
/// consumer such as the Burn bridge must copy instead of mutating in place); (2) the extra
/// reference is BOUNDED by the transition's lifetime — dropping the `DeviceStep` leaves the
/// lease as sole owner (`can_mut()` true), so nothing leaks and values are unaffected either way.
#[test]
fn wgpu_resident_signal_lease_shares_the_step_handle_until_the_step_drops() {
    use cubecl::prelude::*;
    use cubecl::wgpu::WgpuRuntime;

    let mut env = WgpuResidentCartPole::new(3, 7);
    env.reset();
    let client = WgpuRuntime::client(&Default::default());
    let action = action_lease(
        client.create_from_slice(u32::as_bytes(&[1u32, 0, 1])),
        vec![3],
    )
    .expect("typed action lease");
    let step = env.step_device(action).expect("resident step");

    let reward_handle = step
        .reward_buffer()
        .expect("typed reward lease")
        .into_handle();
    assert!(
        !reward_handle.can_mut(),
        "while the DeviceStep retains its copy, a minted signal lease must share the \
         allocation (the &self accessor clones the handle: the +1 reference)"
    );

    // A second mint from the same step is another independent +1; both stay readable.
    let reward_again = step
        .reward_buffer()
        .expect("the accessor is repeatable by design")
        .into_handle();
    assert!(!reward_again.can_mut());
    drop(reward_again);

    drop(step);
    assert!(
        reward_handle.can_mut(),
        "dropping the DeviceStep must release its retained copy, leaving the lease as the \
         sole owner — the extra reference is bounded by the transition's lifetime"
    );
}
