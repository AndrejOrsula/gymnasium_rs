//! `ResidentPendulum` end-to-end on every enabled CubeCL runtime: the CONTINUOUS resident env steps
//! from an on-device `f32` torque action lease, packs a `[cos θ, sin θ, θ̇]` obs, and autoresets
//! at the 200-step cap — all on-device.

use super::Rt;
use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl_runtime::runtime::Runtime;
use gymnasium_core::{CubeClBuffer, DeviceDType, GymnasiumResult, VectorAutoResetMode};
use gymnasium_envs::{ResidentContinuousEnv, ResidentPendulum};

type Dev = <Rt as Runtime>::Device;
type Lease = CubeClBuffer<Rt>;
type Pendulum = ResidentPendulum<Rt>;

/// The packed `[N, OBS_DIM]` observation as a raw handle to read back, taken through the typed
/// lease that is now the only door onto it.
fn obs_handle(env: &Pendulum) -> Handle {
    env.obs_packed_buffer()
        .expect("resident obs lease metadata must match its allocation")
        .into_handle()
}

/// A typed `f32` action lease over a handle allocated by the default client.
fn action_lease(handle: Handle, shape: Vec<usize>) -> GymnasiumResult<Lease> {
    // SAFETY: every caller below allocates `handle` from the default client, whose selector is
    // `Dev::default()`. A raw CubeCL Handle carries no runtime or device identity, and safe typed
    // lease APIs expose only resident-owned buffers, so they cannot import these fixture allocations.
    unsafe { Lease::try_from_handle(handle, shape, DeviceDType::F32, Dev::default()) }
}

/// A well-formed `[N, ACT_DIM]` torque lease holding `value` in every slot.
fn torque(client: &Client, n: usize, value: f32) -> Lease {
    action_lease(
        client.create_from_slice(f32::as_bytes(&vec![value; n * Pendulum::ACT_DIM])),
        vec![n, Pendulum::ACT_DIM],
    )
    .expect("typed continuous action")
}

fn assert_reward_matches_observed_angle(env: &mut Pendulum) -> Vec<u32> {
    let observations = env.lane_observations().expect("observations before step");
    let step = env
        .step_host_actions(&vec![0.0; env.num_envs()])
        .expect("zero-torque step");
    let client = Rt::client(env.device());
    let rewards = f32::from_bytes(
        &client
            .read_one(
                step.reward_buffer()
                    .expect("get Pendulum reward lease")
                    .into_handle(),
            )
            .expect("read Pendulum rewards"),
    )
    .to_vec();
    let first = u32::from_bytes(
        &client
            .read_one(
                step.first_buffer()
                    .expect("get Pendulum first-step lease")
                    .into_handle(),
            )
            .expect("read Pendulum first-step flags"),
    )
    .to_vec();
    for (lane, obs) in observations.iter().enumerate() {
        let theta = f64::from(obs[1]).atan2(f64::from(obs[0]));
        let omega = f64::from(obs[2]);
        let expected = if first[lane] == 1 {
            0.0
        } else {
            -(theta * theta + 0.1 * omega * omega)
        };
        assert!(
            (f64::from(rewards[lane]) - expected).abs() < 1.0e-4,
            "lane {lane}: observation {obs:?} implies reward {expected}, got {}",
            rewards[lane]
        );
    }
    first
}

#[test]
fn wide_pendulum_reset_angles_preserve_reward_geometry() {
    use gymnasium_core::EnvParams;
    use gymnasium_envs::classic_control::pendulum_params::PendulumParams;

    for bound in [0.0, std::f64::consts::PI, 4.0 * std::f64::consts::PI, 1.0e6] {
        let params = PendulumParams {
            gravity: 0.0,
            reset_theta_bound: bound,
            reset_thetadot_bound: 0.0,
            ..PendulumParams::defaults()
        };
        let mut env = Pendulum::try_new_with_params_on(8, 42, params, Dev::default())
            .expect("every declared reset-angle bound is admitted");
        env.try_reset_device().expect("explicit reset");
        if bound != 0.0 {
            let observations = env
                .lane_observations()
                .expect("read Pendulum lane observations");
            assert!(observations.iter().any(|obs| obs[1] > 0.0));
            assert!(observations.iter().any(|obs| obs[1] < 0.0));
        }
        for step in 0..203 {
            let first = assert_reward_matches_observed_angle(&mut env);
            assert!(first.iter().all(|value| *value == u32::from(step == 200)));
        }
        env.set_lanes_params(&[
            (
                1,
                PendulumParams {
                    reset_theta_bound: 1.0e6,
                    ..params
                },
            ),
            (
                2,
                PendulumParams {
                    reset_theta_bound: 0.0,
                    ..params
                },
            ),
        ])
        .expect("retarget selected reset ranges");
        env.try_reset_device()
            .expect("reset after lane retargeting");
        assert_reward_matches_observed_angle(&mut env);
        assert_eq!(
            env.lane_observations()
                .expect("read Pendulum observations after lane reset")[2],
            [1.0, 0.0, 0.0]
        );
    }
}

#[test]
fn resident_pendulum_steps_and_autoresets() {
    let n = 16usize;
    let mut env = Pendulum::new(n, 42);
    assert_eq!(env.num_envs(), n);
    env.reset();
    let client = Rt::client(&Dev::default());

    // Pendulum never self-terminates → a lane resets at the 200-step cap. Run > 200 steps.
    let k = 250usize;
    let mut any_reset = false;
    let mut any_truncation = false;
    for _ in 0..k {
        let step = env
            .step_device(torque(&client, n, 0.0))
            .expect("typed resident step");
        let signal = |buffer: Lease| client.read_one_unchecked(buffer.into_handle());
        let reward = f32::from_bytes(&signal(step.reward_buffer().expect("reward lease"))).to_vec();
        let terminated =
            u32::from_bytes(&signal(step.terminated_buffer().expect("terminated lease"))).to_vec();
        let truncated =
            u32::from_bytes(&signal(step.truncated_buffer().expect("truncated lease"))).to_vec();
        let first = u32::from_bytes(&signal(step.first_buffer().expect("first lease"))).to_vec();
        assert_eq!(reward.len(), n);
        for i in 0..n {
            assert_eq!(
                terminated[i], 0,
                "Pendulum has no terminal state; the step cap is a truncation"
            );
            any_truncation |= truncated[i] == 1;
            if first[i] == 1 {
                assert_eq!(reward[i], 0.0, "reset step reward must be 0");
                any_reset = true;
            } else {
                // Pendulum reward is a cost -(θ² + 0.1θ̇² + 0.001u²) ≤ 0.
                assert!(reward[i] <= 0.0, "live pendulum reward is a cost (≤ 0)");
            }
        }
    }
    assert!(
        any_reset,
        "a lane must hit the 200-step cap and autoreset on-device (first=1)"
    );
    assert!(
        any_truncation,
        "the 200-step TimeLimit boundary must be reported as truncated"
    );
    println!("Pendulum: {k}x{n} on-device steps, step-cap autoresets observed");
}

#[test]
fn resident_pendulum_obs_is_cos_sin_thetadot() {
    let n = 8usize;
    let mut env = Pendulum::new(n, 7);
    env.reset();
    let client = Rt::client(&Dev::default());
    let obs = f32::from_bytes(&client.read_one_unchecked(obs_handle(&env))).to_vec();
    assert_eq!(obs.len(), n * Pendulum::OBS_DIM, "obs is [N, 3]");
    for i in 0..n {
        let (c, s) = (obs[i * 3], obs[i * 3 + 1]);
        assert!(
            (c * c + s * s - 1.0).abs() < 1e-3,
            "cos²+sin²≈1 (lane {i}: {c},{s})"
        );
    }
    println!("Pendulum obs: {n}x3 = [cos θ, sin θ, θ̇] on-device");
}

/// Tiling across a `CubeCount` grid at N > one workgroup: every lane — including the last — must
/// init, pack its obs, and step.
#[test]
fn resident_pendulum_tiles_beyond_one_workgroup() {
    let n = 2048usize;
    let mut env = Pendulum::new(n, 5);
    env.reset();
    let client = Rt::client(&Dev::default());

    let obs = f32::from_bytes(&client.read_one_unchecked(obs_handle(&env))).to_vec();
    assert_eq!(obs.len(), n * 3);
    let last = &obs[(n - 1) * 3..];
    assert!(
        (last[0] * last[0] + last[1] * last[1] - 1.0).abs() < 1e-3,
        "the last tiled lane must pack a valid obs"
    );

    let step = env
        .step_device(torque(&client, n, 1.0))
        .expect("typed resident step");
    let reward = f32::from_bytes(
        &client.read_one_unchecked(step.reward_buffer().expect("reward lease").into_handle()),
    )
    .to_vec();
    assert!(
        reward.iter().all(|&r| r <= 0.0),
        "all {n} tiled lanes step (reward is a cost)"
    );
    println!("Pendulum tiled: {n} lanes rendered + stepped across a CubeCount grid");
}

/// The typed action door is the ONLY door: a mis-sized action is rejected when the lease is minted
/// (byte extent) and a mis-shaped one by `step_device`, leaving the resident state untouched.
#[test]
fn resident_typed_continuous_step_rejects_wrong_actions_without_mutation() {
    assert_eq!(
        <Pendulum as ResidentContinuousEnv<Rt>>::AUTO_RESET_MODE,
        VectorAutoResetMode::NextStep
    );

    let n = 3usize;
    let mut env = Pendulum::new(n, 41);
    env.reset();
    let client = Rt::client(&Dev::default());
    let read = |handle| f32::from_bytes(&client.read_one_unchecked(handle)).to_vec();
    let before = read(obs_handle(&env));

    // One torque too many: rejected at the mint, so no lease ever reaches the env.
    let oversized_action = client.create_from_slice(f32::as_bytes(&vec![0.0f32; n + 1]));
    let error = action_lease(oversized_action, vec![n, Pendulum::ACT_DIM])
        .expect_err("wrong action byte length must fail before any lease exists");
    assert!(
        error
            .to_string()
            .contains("shape [3, 1] with dtype f32 requires 12 bytes")
            && error.to_string().contains("got 16 bytes"),
        "error must report expected action shape and byte length: {error}"
    );
    assert_eq!(
        read(obs_handle(&env)),
        before,
        "rejected action must not advance resident state"
    );

    // Right bytes, wrong SHAPE (the flat `[N]` a caller might reach for): `step_device` rejects it
    // before any launch.
    let flat_action = action_lease(
        client.create_from_slice(f32::as_bytes(&vec![0.0f32; n])),
        vec![n],
    )
    .expect("metadata matches the raw byte extent");
    let error = env
        .step_device(flat_action)
        .expect_err("typed action shape must be checked before launch");
    assert!(error.to_string().contains("shape must be [3, 1], got [3]"));
    assert_eq!(read(obs_handle(&env)), before);

    // Correct metadata is not enough: the provider-side validation kernel rejects both NaN and
    // values outside Pendulum's [-2, 2] action domain before resident state can change.
    for invalid_values in [vec![f32::NAN; n], vec![3.0f32; n]] {
        let invalid_action = action_lease(
            client.create_from_slice(f32::as_bytes(&invalid_values)),
            vec![n, Pendulum::ACT_DIM],
        )
        .expect("metadata matches the raw byte extent");
        let error = env
            .step_device(invalid_action)
            .expect_err("invalid device action values must fail before launch");
        assert!(error.to_string().contains("not finite or is outside"));
        assert_eq!(read(obs_handle(&env)), before);
    }
}

#[test]
fn resident_typed_continuous_buffers_use_matrix_action_shape() {
    let n = 3usize;
    let mut env = Pendulum::new(n, 43);
    assert_eq!(Pendulum::ACTION_LOW_PER_DIM, &[Pendulum::ACTION_LOW]);
    assert_eq!(Pendulum::ACTION_HIGH_PER_DIM, &[Pendulum::ACTION_HIGH]);
    assert_eq!(
        Pendulum::action_bounds().expect("valid per-dimension action bounds"),
        (Pendulum::ACTION_LOW_PER_DIM, Pendulum::ACTION_HIGH_PER_DIM)
    );
    env.reset();
    let client = Rt::client(&Dev::default());

    let observation = env
        .obs_packed_buffer()
        .expect("resident observation metadata must match allocation");
    assert_eq!(observation.shape(), &[n, Pendulum::OBS_DIM]);
    assert_eq!(observation.dtype(), DeviceDType::F32);

    let step = env
        .step_device(torque(&client, n, 0.0))
        .expect("typed resident step");
    assert_eq!(step.device(), env.device());
    assert_eq!(step.num_envs(), n);
    assert_eq!(step.auto_reset_mode(), VectorAutoResetMode::NextStep);
    assert_eq!(
        step.reward_buffer()
            .expect("get Pendulum reward lease")
            .shape(),
        &[n]
    );
    assert_eq!(
        step.observation_buffer()
            .expect("get Pendulum observation lease")
            .shape(),
        &[n, Pendulum::OBS_DIM]
    );
    assert_eq!(
        step.final_observation_buffer()
            .expect("get Pendulum final-observation lease")
            .shape(),
        &[n, Pendulum::OBS_DIM]
    );
    assert_eq!(step.infos().num_envs(), n);
    assert!(step.infos().is_empty());
    assert_eq!(step.final_infos().num_envs(), n);
    assert!(step.final_infos().is_empty());
}
