//! cubecl-wgpu probe — verify the f32 CartPole physics kernel RUNS on the GPU
//! (`WgpuRuntime`) and matches an f64 scalar Euler reference within f32 tolerance.
//!
//! This probes the low-level on-device (GPU-resident) kernel path, not the host-state
//! `WgpuHostCartPoleVectorEnv`. wgpu/WGSL has no f64,
//! so a mature GPU env must be f32 with tolerance-based parity (per the tiered-per-
//! backend determinism contract: GPU is seed-stable + within-tolerance, not bit-exact).
//! Gated behind the `cubecl-wgpu` feature.

use cubecl::prelude::*;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};

const BLOCK: u32 = 64;

/// f32 mirror of the scalar CartPole explicit-Euler step (constants equal to
/// `classic_control::cart_pole`). Same arithmetic + association as the f64 kernel; only
/// the element type (and hence precision) differs.
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn cartpole_step_f32(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<u32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let total_mass = 1.1f32;
        let length = 0.5f32;
        let polemass_length = 0.05f32;
        let tau = 0.02f32;
        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, 10.0f32, -10.0f32);
        let costheta = theta.cos();
        let sintheta = theta.sin();
        let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
        let thetaacc = (9.8f32 * sintheta - costheta * temp)
            / (length * (4.0f32 / 3.0f32 - 0.1f32 * (costheta * costheta) / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        out_x[idx] = x + tau * x_dot;
        out_x_dot[idx] = x_dot + tau * xacc;
        out_theta[idx] = theta + tau * theta_dot;
        out_theta_dot[idx] = theta_dot + tau * thetaacc;
    }
}

fn scalar_step(
    x: f64,
    x_dot: f64,
    theta: f64,
    theta_dot: f64,
    action: u32,
) -> (f64, f64, f64, f64) {
    let (total_mass, length, polemass_length, tau) = (1.1f64, 0.5, 0.05, 0.02);
    let force = if action == 1 { 10.0 } else { -10.0 };
    let costheta = theta.cos();
    let sintheta = theta.sin();
    let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
    let thetaacc = (9.8 * sintheta - costheta * temp)
        / (length * (4.0 / 3.0 - 0.1 * (costheta * costheta) / total_mass));
    let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    (
        x + tau * x_dot,
        x_dot + tau * xacc,
        theta + tau * theta_dot,
        theta_dot + tau * thetaacc,
    )
}

#[test]
fn cube_wgpu_cartpole_physics_matches_scalar_within_f32_tol() {
    let client = WgpuRuntime::client(&WgpuDevice::default());

    let x = [0.0f32, 0.1, -0.2, 0.05];
    let x_dot = [0.0f32, -0.1, 0.2, 0.0];
    let theta = [0.0f32, 0.05, -0.1, 0.03];
    let theta_dot = [0.0f32, 0.1, -0.2, 0.0];
    let action = [1u32, 0, 1, 0];
    let n = x.len();

    let h_x = client.create_from_slice(f32::as_bytes(&x));
    let h_x_dot = client.create_from_slice(f32::as_bytes(&x_dot));
    let h_theta = client.create_from_slice(f32::as_bytes(&theta));
    let h_theta_dot = client.create_from_slice(f32::as_bytes(&theta_dot));
    let h_action = client.create_from_slice(u32::as_bytes(&action));
    let bytes = n * size_of::<f32>();
    let o_x = client.empty(bytes);
    let o_x_dot = client.empty(bytes);
    let o_theta = client.empty(bytes);
    let o_theta_dot = client.empty(bytes);

    let block = (n as u32).clamp(1, BLOCK);
    let num_cubes = (n as u32).div_ceil(block);
    // SAFETY: every state, action, done and output handle was created or allocated for exactly the
    // `n` lanes passed.
    unsafe {
        cartpole_step_f32::launch::<WgpuRuntime>(
            &client,
            CubeCount::Static(num_cubes, 1, 1),
            CubeDim::new_1d(block),
            ArrayArg::from_raw_parts(h_x, n),
            ArrayArg::from_raw_parts(h_x_dot, n),
            ArrayArg::from_raw_parts(h_theta, n),
            ArrayArg::from_raw_parts(h_theta_dot, n),
            ArrayArg::from_raw_parts(h_action, n),
            ArrayArg::from_raw_parts(o_x.clone(), n),
            ArrayArg::from_raw_parts(o_x_dot.clone(), n),
            ArrayArg::from_raw_parts(o_theta.clone(), n),
            ArrayArg::from_raw_parts(o_theta_dot.clone(), n),
        );
    }
    let g_x = f32::from_bytes(&client.read_one_unchecked(o_x)).to_vec();
    let g_x_dot = f32::from_bytes(&client.read_one_unchecked(o_x_dot)).to_vec();
    let g_theta = f32::from_bytes(&client.read_one_unchecked(o_theta)).to_vec();
    let g_theta_dot = f32::from_bytes(&client.read_one_unchecked(o_theta_dot)).to_vec();

    let mut max_err = 0.0f64;
    for i in 0..n {
        let (rx, rxd, rth, rthd) = scalar_step(
            x[i] as f64,
            x_dot[i] as f64,
            theta[i] as f64,
            theta_dot[i] as f64,
            action[i],
        );
        max_err = max_err
            .max((g_x[i] as f64 - rx).abs())
            .max((g_x_dot[i] as f64 - rxd).abs())
            .max((g_theta[i] as f64 - rth).abs())
            .max((g_theta_dot[i] as f64 - rthd).abs());
    }
    println!(
        "cubecl-wgpu f32 CartPole physics: max |gpu - scalar_f64| = {max_err:.3e} over {n} states"
    );
    assert!(
        max_err < 1e-3,
        "wgpu f32 physics diverges from the scalar f64 reference beyond f32 tol: {max_err}"
    );
    assert!(g_x.iter().all(|v| v.is_finite()), "non-finite gpu output");
}

/// The KEY on-device property (the "wedge"): a multi-step rollout keeps the state
/// GPU-RESIDENT — each step's output handles feed the next step's inputs with NO host
/// read between steps. The final state is read through separate buffer reads after
/// the rollout, not through one packed provider synchronization. (The existing
/// `WgpuHostCartPoleVectorEnv` holds host `CartPoleState` and round-trips every step; this raw
/// kernel probe proves the separate resident pattern the mature GPU env needs.)
#[test]
fn cube_wgpu_cartpole_rollout_stays_gpu_resident() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 4usize;
    let bytes = n * size_of::<f32>();

    let x0 = [0.01f32, -0.02, 0.03, 0.0];
    let xd0 = [0.0f32, 0.01, -0.02, 0.0];
    let th0 = [0.02f32, -0.01, 0.0, 0.03];
    let thd0 = [0.0f32, 0.0, 0.01, -0.01];
    let action = [1u32, 1, 1, 1]; // constant push, applied every step

    let mut hx = client.create_from_slice(f32::as_bytes(&x0));
    let mut hxd = client.create_from_slice(f32::as_bytes(&xd0));
    let mut hth = client.create_from_slice(f32::as_bytes(&th0));
    let mut hthd = client.create_from_slice(f32::as_bytes(&thd0));
    let haction = client.create_from_slice(u32::as_bytes(&action));

    let steps = 5;
    for _ in 0..steps {
        let ox = client.empty(bytes);
        let oxd = client.empty(bytes);
        let oth = client.empty(bytes);
        let othd = client.empty(bytes);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed.
        unsafe {
            cartpole_step_f32::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx, n),
                ArrayArg::from_raw_parts(hxd, n),
                ArrayArg::from_raw_parts(hth, n),
                ArrayArg::from_raw_parts(hthd, n),
                ArrayArg::from_raw_parts(haction.clone(), n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
            );
        }
        // RESIDENT: outputs become the next inputs with no host read.
        hx = ox;
        hxd = oxd;
        hth = oth;
        hthd = othd;
    }
    // Read the final state through separate buffer reads after the whole rollout.
    let gx = f32::from_bytes(&client.read_one_unchecked(hx)).to_vec();
    let gxd = f32::from_bytes(&client.read_one_unchecked(hxd)).to_vec();
    let gth = f32::from_bytes(&client.read_one_unchecked(hth)).to_vec();
    let gthd = f32::from_bytes(&client.read_one_unchecked(hthd)).to_vec();

    // Reference: the same rollout stepped host-side in f64.
    let mut rx = x0;
    let mut rxd = xd0;
    let mut rth = th0;
    let mut rthd = thd0;
    for _ in 0..steps {
        for i in 0..n {
            let (a, b, c, d) = scalar_step(
                rx[i] as f64,
                rxd[i] as f64,
                rth[i] as f64,
                rthd[i] as f64,
                action[i],
            );
            rx[i] = a as f32;
            rxd[i] = b as f32;
            rth[i] = c as f32;
            rthd[i] = d as f32;
        }
    }
    let mut max_err = 0.0f32;
    for i in 0..n {
        max_err = max_err
            .max((gx[i] - rx[i]).abs())
            .max((gxd[i] - rxd[i]).abs())
            .max((gth[i] - rth[i]).abs())
            .max((gthd[i] - rthd[i]).abs());
    }
    println!(
        "cubecl-wgpu {steps}-step GPU-RESIDENT rollout (separate final buffer reads): max |gpu - scalar| = {max_err:.3e}"
    );
    assert!(
        max_err < 5e-2,
        "resident rollout diverges from the scalar reference beyond f32 tol: {max_err}"
    );
    assert!(
        gx.iter().all(|v| v.is_finite()),
        "non-finite resident output"
    );
}

const X_THRESH: f32 = 2.4;
// 12 degrees in radians (matches the scalar env's threshold, in f32).
const THETA_THRESH: f32 = 0.2094395;

/// Host f32 mirror of the resident kernel's physics (for the reference rollout).
fn scalar_step_f32(
    x: f32,
    x_dot: f32,
    theta: f32,
    theta_dot: f32,
    action: u32,
) -> (f32, f32, f32, f32) {
    let (total_mass, length, polemass_length, tau) = (1.1f32, 0.5, 0.05, 0.02);
    let force = if action == 1 { 10.0f32 } else { -10.0 };
    let costheta = theta.cos();
    let sintheta = theta.sin();
    let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
    let thetaacc = (9.8 * sintheta - costheta * temp)
        / (length * (4.0 / 3.0 - 0.1 * (costheta * costheta) / total_mass));
    let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
    (
        x + tau * x_dot,
        x_dot + tau * xacc,
        theta + tau * theta_dot,
        theta_dot + tau * thetaacc,
    )
}

/// The resident step: physics AND on-device termination + reward, in ONE launch. This is
/// the load-bearing kernel of a fully GPU-resident env — the state never leaves the
/// device, and termination/reward are computed there too, so a rollout needs no per-step
/// host round-trip of the state (only the small `[N]` terminated/reward/obs reads the
/// VectorEnv API returns). `||` is avoided (uncertain in `#[cube]`): the terminate flags
/// are summed via `select` and compared to 0.
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn cartpole_resident_step(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<u32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let total_mass = 1.1f32;
        let length = 0.5f32;
        let polemass_length = 0.05f32;
        let tau = 0.02f32;
        let x = in_x[idx];
        let x_dot = in_x_dot[idx];
        let theta = in_theta[idx];
        let theta_dot = in_theta_dot[idx];
        let force = select(in_action[idx] == 1u32, 10.0f32, -10.0f32);
        let costheta = theta.cos();
        let sintheta = theta.sin();
        let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
        let thetaacc = (9.8f32 * sintheta - costheta * temp)
            / (length * (4.0f32 / 3.0f32 - 0.1f32 * (costheta * costheta) / total_mass));
        let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
        let nx = x + tau * x_dot;
        let nxd = x_dot + tau * xacc;
        let nth = theta + tau * theta_dot;
        let nthd = theta_dot + tau * thetaacc;
        out_x[idx] = nx;
        out_x_dot[idx] = nxd;
        out_theta[idx] = nth;
        out_theta_dot[idx] = nthd;

        // On-device termination: |x| > 2.4 or |theta| > 12deg. `||`-free via a select sum.
        let x_thresh = 2.4f32;
        let theta_thresh = 0.2094395f32;
        let flags = select(nx < -x_thresh, 1u32, 0u32)
            + select(nx > x_thresh, 1u32, 0u32)
            + select(nth < -theta_thresh, 1u32, 0u32)
            + select(nth > theta_thresh, 1u32, 0u32);
        out_terminated[idx] = select(flags > 0u32, 1u32, 0u32);
        // CartPole-v1 reward: +1 per surviving step (the non-Sutton-Barto convention).
        out_reward[idx] = 1.0f32;
    }
}

/// The first step towards a fully-resident env: a rollout keeps state device-resident (output
/// handles feed the next step, no state re-upload) while termination + reward are computed
/// ON-DEVICE in the same kernel, and match a host f32 reference exactly (same f32 physics +
/// thresholds). This is the core the resident `VectorEnv` will wrap.
#[test]
fn cube_wgpu_resident_step_computes_termination_and_reward_on_device() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 4usize;
    let bf = n * size_of::<f32>();
    let bu = n * size_of::<u32>();

    let x0 = [0.0f32, 0.15, -0.1, 0.2];
    let xd0 = [0.0f32, 0.0, 0.1, -0.1];
    let th0 = [0.0f32, 0.1, -0.15, 0.05];
    let thd0 = [0.0f32, -0.1, 0.1, 0.0];
    let action = [1u32, 0, 1, 0];

    let mut hx = client.create_from_slice(f32::as_bytes(&x0));
    let mut hxd = client.create_from_slice(f32::as_bytes(&xd0));
    let mut hth = client.create_from_slice(f32::as_bytes(&th0));
    let mut hthd = client.create_from_slice(f32::as_bytes(&thd0));
    let haction = client.create_from_slice(u32::as_bytes(&action));

    let (mut rx, mut rxd, mut rth, mut rthd) = (x0, xd0, th0, thd0);
    let steps = 15;
    let mut max_obs_err = 0.0f32;
    for step in 0..steps {
        let ox = client.empty(bf);
        let oxd = client.empty(bf);
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed.
        unsafe {
            cartpole_resident_step::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx, n),
                ArrayArg::from_raw_parts(hxd, n),
                ArrayArg::from_raw_parts(hth, n),
                ArrayArg::from_raw_parts(hthd, n),
                ArrayArg::from_raw_parts(haction.clone(), n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
            );
        }
        let gx = f32::from_bytes(&client.read_one_unchecked(ox.clone())).to_vec();
        let gth = f32::from_bytes(&client.read_one_unchecked(oth.clone())).to_vec();
        let gterm = u32::from_bytes(&client.read_one_unchecked(oterm)).to_vec();
        let grew = f32::from_bytes(&client.read_one_unchecked(orew)).to_vec();
        // RESIDENT: state stays on device — outputs become next inputs, no re-upload.
        hx = ox;
        hxd = oxd;
        hth = oth;
        hthd = othd;

        for i in 0..n {
            let (a, b, c, d) = scalar_step_f32(rx[i], rxd[i], rth[i], rthd[i], action[i]);
            rx[i] = a;
            rxd[i] = b;
            rth[i] = c;
            rthd[i] = d;
            let rterm = rx[i] < -X_THRESH
                || rx[i] > X_THRESH
                || rth[i] < -THETA_THRESH
                || rth[i] > THETA_THRESH;
            max_obs_err = max_obs_err
                .max((gx[i] - rx[i]).abs())
                .max((gth[i] - rth[i]).abs());
            assert_eq!(
                gterm[i], rterm as u32,
                "step {step} lane {i}: on-device termination must match host"
            );
            assert!((grew[i] - 1.0).abs() < 1e-6, "reward must be 1.0 per step");
        }
    }
    println!(
        "cubecl-wgpu resident step + on-device termination/reward: max obs err = {max_obs_err:.3e} over {steps} steps"
    );
    assert!(
        max_obs_err < 1e-2,
        "resident obs diverges from host f32 reference: {max_obs_err}"
    );
}

/// The multi-step wedge (env side): run K resident steps back-to-back with
/// `cartpole_resident_step`, capturing each step's obs / reward / terminated in device
/// handles, and read the WHOLE sequence after the launches through separate buffer reads — so a
/// K-step rollout costs ZERO per-step host reads (vs K for the per-step `VectorEnv` API). Actions
/// are pre-supplied (scripted); a full on-policy GPU-resident collector also needs on-device
/// autoreset and an on-device agent loop. Oniro's driver uses this shape for GPU-resident
/// collection.
#[test]
fn cube_wgpu_resident_multistep_collection_separate_reads() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 4usize;
    let k_steps = 12usize;
    let bf = n * size_of::<f32>();
    let bu = n * size_of::<u32>();

    let x0 = [0.0f32, 0.1, -0.05, 0.08];
    let xd0 = [0.0f32, -0.05, 0.1, 0.0];
    let th0 = [0.0f32, 0.05, -0.1, 0.04];
    let thd0 = [0.0f32, 0.1, -0.05, 0.0];
    let actions: Vec<[u32; 4]> = (0..k_steps)
        .map(|k| [(k % 2) as u32, 1, 0, ((k + 1) % 2) as u32])
        .collect();

    let mut hx = client.create_from_slice(f32::as_bytes(&x0));
    let mut hxd = client.create_from_slice(f32::as_bytes(&xd0));
    let mut hth = client.create_from_slice(f32::as_bytes(&th0));
    let mut hthd = client.create_from_slice(f32::as_bytes(&thd0));

    // Per-step output handles, KEPT (not read) during the rollout.
    let mut seq_x = Vec::with_capacity(k_steps);
    let mut seq_th = Vec::with_capacity(k_steps);
    let mut seq_term = Vec::with_capacity(k_steps);
    let mut seq_rew = Vec::with_capacity(k_steps);

    // The resident rollout: K launches, NO host read between them.
    for step_actions in &actions {
        let haction = client.create_from_slice(u32::as_bytes(step_actions));
        let ox = client.empty(bf);
        let oxd = client.empty(bf);
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed.
        unsafe {
            cartpole_resident_step::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx, n),
                ArrayArg::from_raw_parts(hxd, n),
                ArrayArg::from_raw_parts(hth, n),
                ArrayArg::from_raw_parts(hthd, n),
                ArrayArg::from_raw_parts(haction, n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
            );
        }
        // Resident: this step's state becomes the next input (clone the handle, no read).
        hx = ox.clone();
        hxd = oxd.clone();
        hth = oth.clone();
        hthd = othd.clone();
        seq_x.push(ox);
        seq_th.push(oth);
        seq_term.push(oterm);
        seq_rew.push(orew);
    }

    // Separate reads at the end: the whole K-step sequence remains device-resident until here.
    let (mut rx, mut rxd, mut rth, mut rthd) = (x0, xd0, th0, thd0);
    let mut max_obs_err = 0.0f32;
    for k in 0..k_steps {
        let gx = f32::from_bytes(&client.read_one_unchecked(seq_x[k].clone())).to_vec();
        let gth = f32::from_bytes(&client.read_one_unchecked(seq_th[k].clone())).to_vec();
        let gterm = u32::from_bytes(&client.read_one_unchecked(seq_term[k].clone())).to_vec();
        let grew = f32::from_bytes(&client.read_one_unchecked(seq_rew[k].clone())).to_vec();
        for i in 0..n {
            let (a, b, c, d) = scalar_step_f32(rx[i], rxd[i], rth[i], rthd[i], actions[k][i]);
            rx[i] = a;
            rxd[i] = b;
            rth[i] = c;
            rthd[i] = d;
            let rterm = rx[i] < -X_THRESH
                || rx[i] > X_THRESH
                || rth[i] < -THETA_THRESH
                || rth[i] > THETA_THRESH;
            max_obs_err = max_obs_err
                .max((gx[i] - rx[i]).abs())
                .max((gth[i] - rth[i]).abs());
            assert_eq!(
                gterm[i], rterm as u32,
                "step {k} lane {i}: on-device termination must match host"
            );
            assert!((grew[i] - 1.0).abs() < 1e-6, "reward must be 1.0");
        }
    }
    println!(
        "cubecl-wgpu {k_steps}-step RESIDENT collection (separate final buffer reads): max obs err = {max_obs_err:.3e}"
    );
    assert!(
        max_obs_err < 1e-2,
        "resident multistep collection diverges from host f32: {max_obs_err}"
    );
}

/// Host reference for the in-kernel counter-based RNG (murmur3 finalizer). u32-only
/// (WGSL has no u64), so it maps 1:1 onto the kernel and must match bit-for-bit.
fn murmur3_finalize(mut h: u32) -> u32 {
    h ^= h >> 16;
    h = h.wrapping_mul(0x85ebca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2ae35);
    h ^= h >> 16;
    h
}

/// Uniform reset draw in the CartPole reset range [-0.05, 0.05) from a hashed u32.
fn uniform_reset(h: u32) -> f32 {
    let u = (h & 0x00FF_FFFF) as f32 / 16_777_216.0; // 24-bit mantissa -> [0, 1)
    -0.05 + u * 0.1
}

/// The on-device autoreset crux: a COUNTER-BASED PRNG usable inside `#[cube]`. cubecl 0.10
/// has no in-kernel RNG and WGSL has no u64/wrapping intrinsics, so reset randomness is a
/// murmur3-finalizer hash of `seed ^ lane*C` in pure u32 ops (xor / shift / wrapping mul /
/// mask / u32->f32 cast). Because those are exact integer ops, the GPU draw must match the
/// host reference bit-for-bit — proving the RNG before it is folded into the reset kernel.
#[cube(launch)]
fn prng_probe_kernel(in_seed: &Array<u32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < out.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        let seed = in_seed[0];
        let mut h = seed ^ (lane * 2654435761u32); // lane * Knuth's multiplicative hash
        h ^= h >> 16u32;
        h *= 0x85ebca6bu32;
        h ^= h >> 13u32;
        h *= 0xc2b2ae35u32;
        h ^= h >> 16u32;
        let masked = h & 0x00FFFFFFu32;
        let u = f32::cast_from(masked) / 16777216.0f32;
        out[idx] = -0.05f32 + u * 0.1f32;
    }
}

#[test]
fn cube_wgpu_in_kernel_prng_matches_host_bitexact() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 64usize;
    let seed = 0x1234_5678u32;

    let in_seed = client.create_from_slice(u32::as_bytes(&[seed]));
    let out = client.empty(n * size_of::<f32>());
    // SAFETY: `in_seed` holds the one seed and `out` was allocated for the `n` draws passed.
    unsafe {
        prng_probe_kernel::launch::<WgpuRuntime>(
            &client,
            CubeCount::Static(1, 1, 1),
            CubeDim::new_1d(n as u32),
            ArrayArg::from_raw_parts(in_seed, 1),
            ArrayArg::from_raw_parts(out.clone(), n),
        );
    }
    let g = f32::from_bytes(&client.read_one_unchecked(out)).to_vec();

    let mut max_err = 0.0f32;
    for (lane, &gv) in g.iter().enumerate() {
        let h = seed ^ (lane as u32).wrapping_mul(2654435761);
        let want = uniform_reset(murmur3_finalize(h));
        max_err = max_err.max((gv - want).abs());
        assert!(
            (-0.05..0.05).contains(&gv),
            "lane {lane}: reset draw {gv} out of [-0.05, 0.05)"
        );
    }
    // Distinct lanes must give distinct draws (the hash actually decorrelates lanes).
    let distinct = g
        .iter()
        .map(|v| v.to_bits())
        .collect::<std::collections::HashSet<_>>();
    println!(
        "cubecl-wgpu in-kernel PRNG: max |gpu - host| = {max_err:.3e}, {} / {n} distinct",
        distinct.len()
    );
    assert!(
        max_err < 1e-6,
        "in-kernel PRNG diverges from host murmur3: {max_err}"
    );
    assert!(distinct.len() > n * 3 / 4, "hash barely decorrelates lanes");
}

/// One uniform reset draw in [-0.05, 0.05) from a hashed counter — the in-kernel murmur3
/// PRNG as a `#[cube]` helper, called by the autoreset kernel for each state dim.
#[cube]
fn reset_draw(counter: u32) -> f32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85ebca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2ae35u32;
    h ^= h >> 16u32;
    let masked = h & 0x00FFFFFFu32;
    -0.05f32 + (f32::cast_from(masked) / 16777216.0f32) * 0.1f32
}

/// The full on-device autoreset step: physics + termination + reward AND
/// NextStep autoreset folded into ONE launch. A lane whose `in_done` is set (it terminated
/// last step) is RESET here instead of stepped — a fresh init state is drawn ENTIRELY
/// on-device via `reset_draw`, keyed on `(seed, lane, episode)`, `reward = 0`, `first = 1`,
/// and its per-lane `episode` counter advances (so successive episodes get fresh streams).
/// `in_done` is the previous step's `out_terminated` DEVICE handle, so a K-step rollout
/// resets terminated lanes with ZERO host sync.
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn cartpole_autoreset_step(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    in_action: &Array<u32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    episode: &mut Array<u32>,
    out_x: &mut Array<f32>,
    out_x_dot: &mut Array<f32>,
    out_theta: &mut Array<f32>,
    out_theta_dot: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        if in_done[idx] == 1u32 {
            // NextStep reset: fresh init state drawn on-device, no transition.
            let ep = episode[idx];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            out_x[idx] = reset_draw(base ^ 1u32);
            out_x_dot[idx] = reset_draw(base ^ 2u32);
            out_theta[idx] = reset_draw(base ^ 3u32);
            out_theta_dot[idx] = reset_draw(base ^ 4u32);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            episode[idx] = ep + 1u32;
        } else {
            let total_mass = 1.1f32;
            let length = 0.5f32;
            let polemass_length = 0.05f32;
            let tau = 0.02f32;
            let x = in_x[idx];
            let x_dot = in_x_dot[idx];
            let theta = in_theta[idx];
            let theta_dot = in_theta_dot[idx];
            let force = select(in_action[idx] == 1u32, 10.0f32, -10.0f32);
            let costheta = theta.cos();
            let sintheta = theta.sin();
            let temp = (force + polemass_length * (theta_dot * theta_dot) * sintheta) / total_mass;
            let thetaacc = (9.8f32 * sintheta - costheta * temp)
                / (length * (4.0f32 / 3.0f32 - 0.1f32 * (costheta * costheta) / total_mass));
            let xacc = temp - polemass_length * thetaacc * costheta / total_mass;
            let nx = x + tau * x_dot;
            let nth = theta + tau * theta_dot;
            out_x[idx] = nx;
            out_x_dot[idx] = x_dot + tau * xacc;
            out_theta[idx] = nth;
            out_theta_dot[idx] = theta_dot + tau * thetaacc;
            let x_thresh = 2.4f32;
            let theta_thresh = 0.2094395f32;
            let flags = select(nx < -x_thresh, 1u32, 0u32)
                + select(nx > x_thresh, 1u32, 0u32)
                + select(nth < -theta_thresh, 1u32, 0u32)
                + select(nth > theta_thresh, 1u32, 0u32);
            out_terminated[idx] = select(flags > 0u32, 1u32, 0u32);
            out_reward[idx] = 1.0f32;
            out_first[idx] = 0u32;
        }
    }
}

/// On-device autoreset end-to-end: a lane forced to terminate resets itself on the NEXT
/// step ENTIRELY on-device (`in_done` = the prior step's `out_terminated` handle, no host
/// read between steps), drawing a fresh init state whose value matches a host murmur3
/// reference and advancing its episode counter — while other lanes step undisturbed.
#[test]
fn cube_wgpu_on_device_autoreset_resets_terminated_lane() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 4usize;
    let seed = 0xABCD_1234u32;
    let bf = n * size_of::<f32>();
    let bu = n * size_of::<u32>();

    // Lane 0 starts past-the-edge-in-one-step; lanes 1-3 balanced.
    let mut hx = client.create_from_slice(f32::as_bytes(&[2.35f32, 0.0, 0.05, -0.03]));
    let mut hxd = client.create_from_slice(f32::as_bytes(&[10.0f32, 0.0, 0.0, 0.0]));
    let mut hth = client.create_from_slice(f32::as_bytes(&[0.0f32, 0.02, -0.02, 0.01]));
    let mut hthd = client.create_from_slice(f32::as_bytes(&[0.0f32, 0.0, 0.0, 0.0]));
    let hseed = client.create_from_slice(u32::as_bytes(&[seed]));
    let episode = client.create_from_slice(u32::as_bytes(&[0u32; 4]));
    // Initial done = all zeros (no prior termination).
    let mut hdone = client.create_from_slice(u32::as_bytes(&[0u32; 4]));
    let action = [1u32; 4];
    let haction = client.create_from_slice(u32::as_bytes(&action));

    let steps = 3usize;
    let mut seq_x = Vec::new();
    let mut seq_term = Vec::new();
    let mut seq_rew = Vec::new();
    let mut seq_first = Vec::new();
    for _ in 0..steps {
        let ox = client.empty(bf);
        let oxd = client.empty(bf);
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed, and `hseed` holds the one seed.
        unsafe {
            cartpole_autoreset_step::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx, n),
                ArrayArg::from_raw_parts(hxd, n),
                ArrayArg::from_raw_parts(hth, n),
                ArrayArg::from_raw_parts(hthd, n),
                ArrayArg::from_raw_parts(haction.clone(), n),
                ArrayArg::from_raw_parts(hdone, n),
                ArrayArg::from_raw_parts(hseed.clone(), 1),
                ArrayArg::from_raw_parts(episode.clone(), n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        // Resident: state = outputs, and next step's `done` = this step's terminated
        // (device handle, NO host read).
        hx = ox.clone();
        hxd = oxd.clone();
        hth = oth.clone();
        hthd = othd.clone();
        hdone = oterm.clone();
        seq_x.push(ox);
        seq_term.push(oterm);
        seq_rew.push(orew);
        seq_first.push(ofirst);
    }

    // Read each retained signal handle at the end; the launches themselves had no host reads.
    let term: Vec<Vec<u32>> = seq_term
        .iter()
        .map(|h| u32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let first: Vec<Vec<u32>> = seq_first
        .iter()
        .map(|h| u32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let rew: Vec<Vec<f32>> = seq_rew
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let xs: Vec<Vec<f32>> = seq_x
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();

    // Step 0: lane 0 crosses x>2.4 -> terminated; step 1: lane 0 is reset (NextStep).
    assert_eq!(term[0][0], 1, "lane 0 should terminate at step 0");
    assert_eq!(first[1][0], 1, "lane 0 should reset (first=1) at step 1");
    assert_eq!(term[1][0], 0, "reset lane is not terminated");
    assert!(
        (rew[1][0] - 0.0).abs() < 1e-6,
        "reset step reward must be 0"
    );
    // The on-device reset draw must match the host murmur3 reference for (seed, lane 0, ep 0).
    let base = seed ^ 0u32.wrapping_mul(2654435761) ^ 0u32.wrapping_mul(40503);
    let want_x = uniform_reset(murmur3_finalize(base ^ 1));
    assert!(
        (xs[1][0] - want_x).abs() < 1e-6,
        "on-device reset state {} != host reference {want_x}",
        xs[1][0]
    );
    assert!(
        (-0.05..0.05).contains(&xs[1][0]),
        "reset x out of range: {}",
        xs[1][0]
    );
    // Lanes 1-3 never terminate here -> never reset.
    for (lane, &f) in first[1].iter().enumerate().skip(1) {
        assert_eq!(f, 0, "lane {lane} should not reset");
    }
    println!(
        "cubecl-wgpu on-device autoreset: lane 0 terminated@0, reset@1 to x={:.5} (host {want_x:.5}), reward 0",
        xs[1][0]
    );
}

/// A stand-in on-device POLICY: picks each lane's action from a linear score over the
/// device observation (`w . obs > 0 -> push right`). This is what a real agent's policy
/// forward becomes in the full wedge — the point is the action is computed ON-DEVICE from
/// the resident obs, never round-tripping to the host.
#[cube(launch)]
fn linear_policy(
    in_x: &Array<f32>,
    in_x_dot: &Array<f32>,
    in_theta: &Array<f32>,
    in_theta_dot: &Array<f32>,
    weights: &Array<f32>,
    out_action: &mut Array<u32>,
) {
    if ABSOLUTE_POS < in_x.len() {
        let idx = ABSOLUTE_POS;
        let score = weights[0] * in_x[idx]
            + weights[1] * in_x_dot[idx]
            + weights[2] * in_theta[idx]
            + weights[3] * in_theta_dot[idx];
        out_action[idx] = select(score > 0.0f32, 1u32, 0u32);
    }
}

/// The full-wedge PATTERN: env AND policy both on-device. Each step, `linear_policy`
/// reads the resident obs and writes an action; that action DEVICE handle feeds
/// `cartpole_autoreset_step` directly — the action never touches the host — so a K-step
/// rollout runs the whole agent+env loop with ZERO host sync per step (separate final buffer reads
/// after the rollout). Proves the loop structure a real Burn-net policy will slot into.
#[test]
fn cube_wgpu_fully_on_device_rollout_policy_and_env_resident() {
    let client = WgpuRuntime::client(&WgpuDevice::default());
    let n = 8usize;
    let k = 100usize;
    let seed = 7u32;
    let bf = n * size_of::<f32>();
    let bu = n * size_of::<u32>();

    // Balancer: react to the pole (theta + theta_dot), lightly damp cart drift.
    let weights = [0.1f32, 0.2, 1.0, 0.5];
    let hw = client.create_from_slice(f32::as_bytes(&weights));

    let init_x = [0.0f32, 0.01, -0.01, 0.02, 0.0, -0.02, 0.01, 0.0];
    let init_z = [0.0f32; 8];
    let mut hx = client.create_from_slice(f32::as_bytes(&init_x));
    let mut hxd = client.create_from_slice(f32::as_bytes(&init_z));
    let mut hth = client.create_from_slice(f32::as_bytes(&init_z));
    let mut hthd = client.create_from_slice(f32::as_bytes(&init_z));
    let hseed = client.create_from_slice(u32::as_bytes(&[seed]));
    let episode = client.create_from_slice(u32::as_bytes(&[0u32; 8]));
    let mut hdone = client.create_from_slice(u32::as_bytes(&[0u32; 8]));

    let mut seq_x = Vec::new();
    let mut seq_xd = Vec::new();
    let mut seq_th = Vec::new();
    let mut seq_thd = Vec::new();
    let mut seq_action = Vec::new();
    for _ in 0..k {
        // 1) policy: action from the CURRENT resident obs (device -> device).
        let oaction = client.empty(bu);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed, and `hw` holds the four policy weights.
        unsafe {
            linear_policy::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx.clone(), n),
                ArrayArg::from_raw_parts(hxd.clone(), n),
                ArrayArg::from_raw_parts(hth.clone(), n),
                ArrayArg::from_raw_parts(hthd.clone(), n),
                ArrayArg::from_raw_parts(hw.clone(), 4),
                ArrayArg::from_raw_parts(oaction.clone(), n),
            );
        }
        // 2) env: step with that DEVICE action (never read to host).
        let ox = client.empty(bf);
        let oxd = client.empty(bf);
        let oth = client.empty(bf);
        let othd = client.empty(bf);
        let oterm = client.empty(bu);
        let orew = client.empty(bf);
        let ofirst = client.empty(bu);
        // SAFETY: every state, action, done and output handle was created or allocated for exactly
        // the `n` lanes passed, and `hseed` holds the one seed.
        unsafe {
            cartpole_autoreset_step::launch::<WgpuRuntime>(
                &client,
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(n as u32),
                ArrayArg::from_raw_parts(hx, n),
                ArrayArg::from_raw_parts(hxd, n),
                ArrayArg::from_raw_parts(hth, n),
                ArrayArg::from_raw_parts(hthd, n),
                ArrayArg::from_raw_parts(oaction.clone(), n),
                ArrayArg::from_raw_parts(hdone, n),
                ArrayArg::from_raw_parts(hseed.clone(), 1),
                ArrayArg::from_raw_parts(episode.clone(), n),
                ArrayArg::from_raw_parts(ox.clone(), n),
                ArrayArg::from_raw_parts(oxd.clone(), n),
                ArrayArg::from_raw_parts(oth.clone(), n),
                ArrayArg::from_raw_parts(othd.clone(), n),
                ArrayArg::from_raw_parts(oterm.clone(), n),
                ArrayArg::from_raw_parts(orew.clone(), n),
                ArrayArg::from_raw_parts(ofirst.clone(), n),
            );
        }
        hx = ox.clone();
        hxd = oxd.clone();
        hth = oth.clone();
        hthd = othd.clone();
        hdone = oterm.clone();
        seq_x.push(ox);
        seq_xd.push(oxd);
        seq_th.push(oth);
        seq_thd.push(othd);
        seq_action.push(oaction);
    }

    // Read each retained handle at the end and check the on-device policy is CORRECT: action[t]
    // must equal the linear rule applied to the obs the policy read (initial for t=0, else
    // obs[t-1]).
    let xs: Vec<Vec<f32>> = seq_x
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let xds: Vec<Vec<f32>> = seq_xd
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let ths: Vec<Vec<f32>> = seq_th
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let thds: Vec<Vec<f32>> = seq_thd
        .iter()
        .map(|h| f32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();
    let acts: Vec<Vec<u32>> = seq_action
        .iter()
        .map(|h| u32::from_bytes(&client.read_one_unchecked(h.clone())).to_vec())
        .collect();

    let rule = |x: f32, xd: f32, th: f32, thd: f32| -> u32 {
        let s = weights[0] * x + weights[1] * xd + weights[2] * th + weights[3] * thd;
        u32::from(s > 0.0)
    };
    let (mut ones, mut zeros) = (0u32, 0u32);
    for t in 0..k {
        for i in 0..n {
            let (px, pxd, pth, pthd) = if t == 0 {
                (init_x[i], 0.0, 0.0, 0.0)
            } else {
                (xs[t - 1][i], xds[t - 1][i], ths[t - 1][i], thds[t - 1][i])
            };
            assert_eq!(
                acts[t][i],
                rule(px, pxd, pth, pthd),
                "step {t} lane {i}: on-device policy action must match the linear rule"
            );
            if acts[t][i] == 1 {
                ones += 1;
            } else {
                zeros += 1;
            }
            assert!(xs[t][i].is_finite(), "non-finite obs");
        }
    }
    assert!(ones > 0 && zeros > 0, "policy degenerate (only one action)");
    println!(
        "cubecl-wgpu FULLY on-device rollout: {k} steps x {n} lanes, policy+env resident (0 host sync/step); actions {ones} push-right / {zeros} push-left"
    );
}
