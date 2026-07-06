//! cubecl-wgpu probe — verify the f32 CartPole physics kernel RUNS on the GPU
//! (`WgpuRuntime`) and matches an f64 scalar Euler reference within f32 tolerance.
//!
//! This is the on-device (GPU-resident) env FOUNDATION. The cubecl-cpu (CPU-MLIR) path
//! segfaults on tested hosts (upstream alpha, cubecl #1019), and wgpu/WGSL has no f64,
//! so a mature GPU env must be f32 with tolerance-based parity (per the tiered-per-
//! backend determinism contract: GPU is seed-stable + within-tolerance, not bit-exact).
//! Gated behind the `cubecl-wgpu` feature.

use cubecl::prelude::*;
use cubecl::wgpu::WgpuRuntime;

const BLOCK: u32 = 64;

/// f32 mirror of the scalar CartPole explicit-Euler step (constants equal to
/// `classic_control::cart_pole`). Same arithmetic + association as the f64 kernel; only
/// the element type (and hence precision) differs.
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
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
    let client = WgpuRuntime::client(&Default::default());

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
    let bytes = n * core::mem::size_of::<f32>();
    let o_x = client.empty(bytes);
    let o_x_dot = client.empty(bytes);
    let o_theta = client.empty(bytes);
    let o_theta_dot = client.empty(bytes);

    let block = (n as u32).clamp(1, BLOCK);
    let num_cubes = (n as u32).div_ceil(block);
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
/// read between steps, so the whole rollout costs ONE host transfer at the end instead
/// of one per step. (The existing `CubeCartPoleVectorEnv` holds host `CartPoleState` and
/// round-trips every step; this proves the resident pattern the mature GPU env needs.)
#[test]
fn cube_wgpu_cartpole_rollout_stays_gpu_resident() {
    let client = WgpuRuntime::client(&Default::default());
    let n = 4usize;
    let bytes = n * core::mem::size_of::<f32>();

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
    // A single host read for the whole `steps`-step rollout.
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
        "cubecl-wgpu {steps}-step GPU-RESIDENT rollout (1 host read total): max |gpu - scalar| = {max_err:.3e}"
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
