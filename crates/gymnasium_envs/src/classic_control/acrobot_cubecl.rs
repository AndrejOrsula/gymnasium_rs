//! A fully device-resident discrete Acrobot, one of the [`ResidentDiscreteEnv`] families a
//! state-space policy drives on-device. State (`theta1`, `theta2`, `dtheta1`, `dtheta2`) and the
//! per-lane counters live as device handles held across steps;
//! [`ResidentDiscreteEnv::step_device`] takes an `[N]` `u32` action lease (torque `-1`, `0`,
//! `+1` times `torque_magnitude`) and runs one RK4 step, reward and autoreset on-device. The
//! checked door synchronously reads reusable validation flags;
//! [`ResidentAcrobot::step_device_unchecked`] omits that readback when the caller proves the
//! action contract. [`ResidentDiscreteEnv::obs_packed_buffer`] emits `[N, 6] = [cos θ1, sin θ1,
//! cos θ2, sin θ2, θ̇1, θ̇2]`, the host observation.
//!
//! Autoreset fires on EITHER the swing-up goal (`-cos θ1 - cos(θ1 + θ2) > 1`) OR the 500-step
//! cap (Gymnasium's `Acrobot` `max_episode_steps`), the `done`-driven NextStep autoreset every
//! resident family uses; fresh states draw all four components from
//! `[-reset_bound, reset_bound)` on-device with the shared in-kernel murmur3. The goal sets
//! `terminated` (reward `0`; every other step rewards `-1`) and the cap `truncated`; a goal on
//! the capped step reports both, as Gymnasium's TimeLimit does.
//!
//! Physics mirrors the host [`super::acrobot::AcrobotEnv`]: the same four `dsdt` stages in
//! Gymnasium's expression order, the RK4 combination, angle wrapping into `[-π, π]` by additive
//! shifts and velocity clamping, but in f32 (WGSL has no f64), so it is seed-stable and within
//! tolerance of an f32 scalar oracle, not bit-exact with the f64 host. The kernel cannot refuse
//! after commit, so a non-finite RK4 result (which the host refuses) is not reachable from the
//! schema's parameter domains in practice but would propagate rather than fail. Angles still
//! outside `[-π, π]` after 16 shifts are reduced by an f32 floor (the host uses an f64
//! remainder). Constructors check element/byte extents and the u32 index limit; kernels tile
//! across a `CubeCount` grid, and provider memory limits still apply.

use cubecl::prelude::*;
use cubecl::server::Handle;
use gymnasium_core::{CubeClBackend, CubeClBuffer, DeviceDType, EnvParams, GymnasiumResult};

use super::acrobot_params as param_layout;
use super::acrobot_params::{ACROBOT_PARAM_COUNT, AcrobotParams};
#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::family::{self, ResidentAction, ResidentFamily};
use super::resident::{
    ActionValidationSpec, DeviceStep, ResidentCore, ResidentDiscreteEnv, ResidentSceneEnv,
    autoreset_flag_index, catch_provider_panic, check_resident_params, hash_draw, launch_dims,
    read_device_values, validate_f32_buffer,
};

/// Units per cube (mirrors the other resident blocks); bounds the CubeCL thread count.
const AC_CUBE_BLOCK: u32 = 64;

/// The step cap at which a non-terminating lane autoresets, derived from the host env's
/// registered TimeLimit so the two cannot drift apart.
const AC_STEP_CAP: u32 = super::acrobot::ACROBOT_MAX_EPISODE_STEPS as u32;
const _: () = assert!(super::acrobot::ACROBOT_MAX_EPISODE_STEPS <= u32::MAX as u64);
const PI_F32: f32 = core::f32::consts::PI;
const TAU_F32: f32 = core::f32::consts::TAU;

/// Acrobot's per-lane scene, decoded from the packed observation and drawn with the lane's own
/// link geometry.
impl<R: CubeClBackend> ResidentSceneEnv for ResidentAcrobot<R> {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let obs = <Self as ResidentDiscreteEnv<R>>::obs_packed_buffer(self)?;
        let values = read_device_values::<_, f32>(
            &self.core.client(),
            obs.into_handle(),
            self.core.num_envs * 6,
            "Acrobot scene observation",
        )?;
        family::lane_scenes(
            &self.core,
            "Acrobot",
            6,
            values.as_chunks::<6>().0,
            super::scene::acrobot_state,
            super::visual::acrobot_scene,
        )
    }
}

/// Fully on-device Acrobot step WITH autoreset. A live lane integrates one RK4 step of the host
/// `dsdt` under its action's torque, wraps both angles, clamps both velocities and rewards `-1`,
/// or `0` on the swing-up goal; a lane whose autoreset flag is set (goal or cap last step) is
/// RESET instead: four fresh components in `[-reset_bound, reset_bound)`, `reward = 0`,
/// `episode` (counter slot 0) advanced and `step_count` (slot 1) zeroed.
///
/// The four RK4 stages are written out rather than looped so each keeps the host's exact
/// expression order. `in_state`/`out_state` are packed `[N, 4]` lane-major. The kernel binds 7
/// arrays; with CubeCL's metadata buffer that is 8 storage buffers, WebGPU's default per-stage
/// limit (see `resident::StepBuffers`).
#[cube(launch)]
#[expect(
    clippy::too_many_arguments,
    reason = "a CubeCL kernel binds each buffer as its own argument"
)]
fn ac_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<u32>,
    seed: u32,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
) {
    if ABSOLUTE_POS < in_action.len() {
        let idx = ABSOLUTE_POS;
        let p = idx * ACROBOT_PARAM_COUNT;
        let flag = autoreset_flag_index(idx, out_reward.len(), 2);
        if counters[flag] == 1u32 {
            let ep = counters[idx * 2];
            let lane = u32::cast_from(idx);
            let base = seed ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let bound = params[p + param_layout::IDX_RESET_BOUND];
            let span = 2.0f32 * bound;
            out_state[idx * 4] = hash_draw(base ^ 1u32, 0.0f32 - bound, span);
            out_state[idx * 4 + 1] = hash_draw(base ^ 2u32, 0.0f32 - bound, span);
            out_state[idx * 4 + 2] = hash_draw(base ^ 3u32, 0.0f32 - bound, span);
            out_state[idx * 4 + 3] = hash_draw(base ^ 4u32, 0.0f32 - bound, span);
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            counters[flag] = 0u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let y1 = in_state[idx * 4];
            let y2 = in_state[idx * 4 + 1];
            let y3 = in_state[idx * 4 + 2];
            let y4 = in_state[idx * 4 + 3];
            let m1 = params[p + param_layout::IDX_LINK_MASS_1];
            let m2 = params[p + param_layout::IDX_LINK_MASS_2];
            let l1 = params[p + param_layout::IDX_LINK_LENGTH_1];
            let lc1 = params[p + param_layout::IDX_LINK_COM_POS_1];
            let lc2 = params[p + param_layout::IDX_LINK_COM_POS_2];
            let moi = params[p + param_layout::IDX_LINK_MOI];
            let g = params[p + param_layout::IDX_GRAVITY];
            let dt = params[p + param_layout::IDX_DT];
            let magnitude = params[p + param_layout::IDX_TORQUE_MAGNITUDE];
            let torque = select(
                in_action[idx] == 0u32,
                0.0f32 - magnitude,
                select(in_action[idx] == 1u32, 0.0f32, magnitude),
            );
            let lc1_sq = lc1 * lc1;
            let l1_sq = l1 * l1;
            let lc2_sq = lc2 * lc2;
            let t1_1 = y1;
            let t2_1 = y2;
            let v1_1 = y3;
            let v2_1 = y4;
            let sin2_1 = t2_1.sin();
            let cos2_1 = t2_1.cos();
            let d1_1 = m1 * lc1_sq + m2 * (l1_sq + lc2_sq + 2.0f32 * l1 * lc2 * cos2_1) + moi + moi;
            let d2_1 = m2 * (lc2_sq + l1 * lc2 * cos2_1) + moi;
            let phi2_1 = m2 * lc2 * g * (t1_1 + t2_1 - PI_F32 / 2.0f32).cos();
            let phi1_1 = -m2 * l1 * lc2 * v2_1 * v2_1 * sin2_1
                - 2.0f32 * m2 * l1 * lc2 * v2_1 * v1_1 * sin2_1
                + (m1 * lc1 + m2 * l1) * g * (t1_1 - PI_F32 / 2.0f32).cos()
                + phi2_1;
            let dd2_1 =
                (torque + d2_1 / d1_1 * phi1_1 - m2 * l1 * lc2 * v1_1 * v1_1 * sin2_1 - phi2_1)
                    / (m2 * lc2_sq + moi - d2_1 * d2_1 / d1_1);
            let dd1_1 = -(d2_1 * dd2_1 + phi1_1) / d1_1;
            let t1_2 = y1 + dt / 2.0f32 * v1_1;
            let t2_2 = y2 + dt / 2.0f32 * v2_1;
            let v1_2 = y3 + dt / 2.0f32 * dd1_1;
            let v2_2 = y4 + dt / 2.0f32 * dd2_1;
            let sin2_2 = t2_2.sin();
            let cos2_2 = t2_2.cos();
            let d1_2 = m1 * lc1_sq + m2 * (l1_sq + lc2_sq + 2.0f32 * l1 * lc2 * cos2_2) + moi + moi;
            let d2_2 = m2 * (lc2_sq + l1 * lc2 * cos2_2) + moi;
            let phi2_2 = m2 * lc2 * g * (t1_2 + t2_2 - PI_F32 / 2.0f32).cos();
            let phi1_2 = -m2 * l1 * lc2 * v2_2 * v2_2 * sin2_2
                - 2.0f32 * m2 * l1 * lc2 * v2_2 * v1_2 * sin2_2
                + (m1 * lc1 + m2 * l1) * g * (t1_2 - PI_F32 / 2.0f32).cos()
                + phi2_2;
            let dd2_2 =
                (torque + d2_2 / d1_2 * phi1_2 - m2 * l1 * lc2 * v1_2 * v1_2 * sin2_2 - phi2_2)
                    / (m2 * lc2_sq + moi - d2_2 * d2_2 / d1_2);
            let dd1_2 = -(d2_2 * dd2_2 + phi1_2) / d1_2;
            let t1_3 = y1 + dt / 2.0f32 * v1_2;
            let t2_3 = y2 + dt / 2.0f32 * v2_2;
            let v1_3 = y3 + dt / 2.0f32 * dd1_2;
            let v2_3 = y4 + dt / 2.0f32 * dd2_2;
            let sin2_3 = t2_3.sin();
            let cos2_3 = t2_3.cos();
            let d1_3 = m1 * lc1_sq + m2 * (l1_sq + lc2_sq + 2.0f32 * l1 * lc2 * cos2_3) + moi + moi;
            let d2_3 = m2 * (lc2_sq + l1 * lc2 * cos2_3) + moi;
            let phi2_3 = m2 * lc2 * g * (t1_3 + t2_3 - PI_F32 / 2.0f32).cos();
            let phi1_3 = -m2 * l1 * lc2 * v2_3 * v2_3 * sin2_3
                - 2.0f32 * m2 * l1 * lc2 * v2_3 * v1_3 * sin2_3
                + (m1 * lc1 + m2 * l1) * g * (t1_3 - PI_F32 / 2.0f32).cos()
                + phi2_3;
            let dd2_3 =
                (torque + d2_3 / d1_3 * phi1_3 - m2 * l1 * lc2 * v1_3 * v1_3 * sin2_3 - phi2_3)
                    / (m2 * lc2_sq + moi - d2_3 * d2_3 / d1_3);
            let dd1_3 = -(d2_3 * dd2_3 + phi1_3) / d1_3;
            let t1_4 = y1 + dt * v1_3;
            let t2_4 = y2 + dt * v2_3;
            let v1_4 = y3 + dt * dd1_3;
            let v2_4 = y4 + dt * dd2_3;
            let sin2_4 = t2_4.sin();
            let cos2_4 = t2_4.cos();
            let d1_4 = m1 * lc1_sq + m2 * (l1_sq + lc2_sq + 2.0f32 * l1 * lc2 * cos2_4) + moi + moi;
            let d2_4 = m2 * (lc2_sq + l1 * lc2 * cos2_4) + moi;
            let phi2_4 = m2 * lc2 * g * (t1_4 + t2_4 - PI_F32 / 2.0f32).cos();
            let phi1_4 = -m2 * l1 * lc2 * v2_4 * v2_4 * sin2_4
                - 2.0f32 * m2 * l1 * lc2 * v2_4 * v1_4 * sin2_4
                + (m1 * lc1 + m2 * l1) * g * (t1_4 - PI_F32 / 2.0f32).cos()
                + phi2_4;
            let dd2_4 =
                (torque + d2_4 / d1_4 * phi1_4 - m2 * l1 * lc2 * v1_4 * v1_4 * sin2_4 - phi2_4)
                    / (m2 * lc2_sq + moi - d2_4 * d2_4 / d1_4);
            let dd1_4 = -(d2_4 * dd2_4 + phi1_4) / d1_4;
            let nt1 = y1 + dt / 6.0f32 * (v1_1 + 2.0f32 * v1_2 + 2.0f32 * v1_3 + v1_4);
            let nt2 = y2 + dt / 6.0f32 * (v2_1 + 2.0f32 * v2_2 + 2.0f32 * v2_3 + v2_4);
            let nv1 = y3 + dt / 6.0f32 * (dd1_1 + 2.0f32 * dd1_2 + 2.0f32 * dd1_3 + dd1_4);
            let nv2 = y4 + dt / 6.0f32 * (dd2_1 + 2.0f32 * dd2_2 + 2.0f32 * dd2_3 + dd2_4);
            // The host wraps by additive shifts for ordinary finite angles.
            let mut wt1 = nt1;
            let mut wt2 = nt2;
            for _ in 0..16 {
                if wt1 > PI_F32 {
                    wt1 -= TAU_F32;
                }
                if wt1 < 0.0f32 - PI_F32 {
                    wt1 += TAU_F32;
                }
                if wt2 > PI_F32 {
                    wt2 -= TAU_F32;
                }
                if wt2 < 0.0f32 - PI_F32 {
                    wt2 += TAU_F32;
                }
            }
            // Bound work for unusually large, finite parameterized trajectories. Ordinary
            // angles use the additive shifts above, matching the host's normal path.
            if wt1 > PI_F32 || wt1 < 0.0f32 - PI_F32 {
                wt1 -= TAU_F32 * ((wt1 + PI_F32) / TAU_F32).floor();
            }
            if wt2 > PI_F32 || wt2 < 0.0f32 - PI_F32 {
                wt2 -= TAU_F32 * ((wt2 + PI_F32) / TAU_F32).floor();
            }
            wt1 = select(
                wt1 > PI_F32,
                wt1 - TAU_F32,
                select(wt1 < 0.0f32 - PI_F32, wt1 + TAU_F32, wt1),
            );
            wt2 = select(
                wt2 > PI_F32,
                wt2 - TAU_F32,
                select(wt2 < 0.0f32 - PI_F32, wt2 + TAU_F32, wt2),
            );
            let max1 = params[p + param_layout::IDX_MAX_VEL_1];
            let max2 = params[p + param_layout::IDX_MAX_VEL_2];
            let cv1 = select(
                nv1 < 0.0f32 - max1,
                0.0f32 - max1,
                select(nv1 > max1, max1, nv1),
            );
            let cv2 = select(
                nv2 < 0.0f32 - max2,
                0.0f32 - max2,
                select(nv2 > max2, max2, nv2),
            );
            let goal = select(0.0f32 - wt1.cos() - (wt2 + wt1).cos() > 1.0f32, 1u32, 0u32);
            let count = counters[idx * 2 + 1] + 1u32;
            let capped = select(count >= AC_STEP_CAP, 1u32, 0u32);
            let done = select(goal == 1u32, 1u32, capped);
            out_state[idx * 4] = wt1;
            out_state[idx * 4 + 1] = wt2;
            out_state[idx * 4 + 2] = cv1;
            out_state[idx * 4 + 3] = cv2;
            out_terminated[idx] = done;
            out_reward[idx] = select(goal == 1u32, 0.0f32, -1.0f32);
            counters[flag] = done;
            counters[idx * 2 + 1] = count;
        }
    }
}

/// Pack the `[N, 4]` state into a FRESH `[N, 6]` trigonometric observation buffer, on-device.
#[cube(launch)]
fn pack_obs_ac(state: &Array<f32>, out: &mut Array<f32>) {
    if ABSOLUTE_POS < state.len() / 4 {
        let i = ABSOLUTE_POS;
        let t1 = state[i * 4];
        let t2 = state[i * 4 + 1];
        out[i * 6] = t1.cos();
        out[i * 6 + 1] = t1.sin();
        out[i * 6 + 2] = t2.cos();
        out[i * 6 + 3] = t2.sin();
        out[i * 6 + 4] = state[i * 4 + 2];
        out[i * 6 + 5] = state[i * 4 + 3];
    }
}

/// Split the step kernel's internal `done = goal || cap` into Gymnasium's terminated/truncated
/// channels and pack the post-step observation. The goal test is the step kernel's own
/// expression on the same stored angles, so the two cannot disagree; it reads no parameters
/// because the swing-up height is fixed. The retained step counter identifies the cap. Six
/// arrays plus CubeCL's metadata: seven storage buffers.
#[cube(launch)]
fn classify_and_pack_ac(
    state: &Array<f32>,
    done: &Array<u32>,
    counters: &Array<u32>,
    out_terminated: &mut Array<u32>,
    out_truncated: &mut Array<u32>,
    out_obs: &mut Array<f32>,
) {
    if ABSOLUTE_POS < done.len() {
        let i = ABSOLUTE_POS;
        let t1 = state[i * 4];
        let t2 = state[i * 4 + 1];
        let goal = select(0.0f32 - t1.cos() - (t2 + t1).cos() > 1.0f32, 1u32, 0u32);
        let terminal = select(done[i] == 1u32, goal, 0u32);
        let capped = select(counters[i * 2 + 1] >= AC_STEP_CAP, 1u32, 0u32);
        out_terminated[i] = terminal;
        out_truncated[i] = select(
            done[i] == 1u32,
            select(terminal == 1u32, capped, 1u32),
            0u32,
        );
        out_obs[i * 6] = t1.cos();
        out_obs[i * 6 + 1] = t1.sin();
        out_obs[i * 6 + 2] = t2.cos();
        out_obs[i * 6 + 3] = t2.sin();
        out_obs[i * 6 + 4] = state[i * 4 + 2];
        out_obs[i * 6 + 5] = state[i * 4 + 3];
    }
}

/// A device-resident batched discrete Acrobot on CubeCL runtime `R`. State lives as device
/// handles held across steps; [`ResidentDiscreteEnv::step_device`] runs one on-device RK4 step
/// (physics, reward, goal/step-cap autoreset) driven by a `u32` action lease, and
/// [`ResidentDiscreteEnv::obs_packed_buffer`] emits the `[N, 6]` observation without a host
/// round-trip. The checked action door still reads reusable validation flags.
///
/// f32 → seed-stable and within tolerance, not bit-exact. Constructors check lane extents and the
/// u32 index limit; provider memory limits still apply.
#[derive(Debug)]
pub struct ResidentAcrobot<R: CubeClBackend> {
    /// Packed per-lane [theta1, theta2, dtheta1, dtheta2] state, counters, parameters and provider handles.
    /// The per-lane step counter that drives the 500-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore<R>,
}

/// [`ResidentAcrobot`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).
#[cfg(feature = "cubecl-wgpu")]
pub type WgpuResidentAcrobot = ResidentAcrobot<cubecl::wgpu::WgpuRuntime>;

/// [`ResidentAcrobot`] on CubeCL's CPU runtime (feature `cubecl-cpu`): the same kernels JIT-compiled
/// through MLIR/LLVM and run on host threads.
#[cfg(feature = "cubecl-cpu")]
pub type CpuResidentAcrobot = ResidentAcrobot<cubecl::cpu::CpuRuntime>;

impl<R: CubeClBackend> ResidentAcrobot<R> {
    /// One checked step driven by a HOST action row (`[N]` actions in `0..3`).
    ///
    /// The host-side counterpart of [`ResidentDiscreteEnv::step_device`], for a viewer or a
    /// script that holds its actions on the host: the row is uploaded on this environment's
    /// device and stepped through the checked door, so an out-of-range action is refused before
    /// any state change. An inherent method because [`ResidentDiscreteEnv`] has no host-action
    /// door. The step behind it blocks on the validation readback, so this door is native-only;
    /// a browser caller uploads its row and awaits [`ResidentDiscreteEnv::step_device_async`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `actions.len()` differs from the lane count and
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while uploading the row, both before
    /// any state change. Otherwise returns the errors of [`ResidentDiscreteEnv::step_device`],
    /// which refuses an action outside `0..3` before any state change.
    ///
    /// [`GymnasiumError::DependencyError`]: gymnasium_core::GymnasiumError::DependencyError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    pub fn step_host_actions(&mut self, actions: &[u32]) -> GymnasiumResult<DeviceStep<R>> {
        family::step_host_discrete_actions(self, actions)
    }

    /// Build on the default device selector, retaining the original panic-on-invalid-config
    /// constructor for compatibility.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident Acrobot configuration: {error}"))
    }

    /// Fallible constructor using the runtime's default device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_on`].
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, R::Device::default())
    }

    /// Fallible constructor with an explicit device selector.
    ///
    /// # Errors
    ///
    /// Propagates the errors of [`Self::try_new_with_params_on`], called with the default
    /// [`AcrobotParams`].
    pub fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, AcrobotParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`AcrobotParams`] the host environment takes,
    /// cast once to `f32` for the device, and every lane starts at the same level.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain
    /// or a `Static` field differs from its schema default, if `num_envs` is zero, or if the lane
    /// layout overflows `usize` or the `u32` kernel-index limit, and returns the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::DependencyError`] if CubeCL panics while acquiring the runtime or
    /// allocating the initial buffers.
    ///
    /// [`GymnasiumError::DependencyError`]: gymnasium_core::GymnasiumError::DependencyError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: AcrobotParams,
        device: R::Device,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        validate_f32_buffer(num_envs, 6, "Acrobot observation")?;
        let core = ResidentCore::try_new_on(
            num_envs,
            4,
            2,
            &params.to_f32_values(),
            seed,
            device,
            ActionValidationSpec::Discrete { n_actions: 3 },
        )?;
        Ok(Self { core })
    }

    /// device selector used by this environment.
    pub const fn device(&self) -> &R::Device {
        self.core.device()
    }

    /// Give every lane the same parameters, taking effect on the next launch.
    ///
    /// A lane that autoresets on that launch draws its fresh state from the new bounds in the
    /// kernel, with no host synchronisation: the parameters never leave the device between the
    /// write and the draw.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if a field of `params` is outside its schema domain,
    /// a `Static` field differs from its schema default, or a value is not finite once narrowed to
    /// `f32`, and the cross-field [`GymnasiumError::InvalidConfigError`] of
    /// [`EnvParams::validate`]. Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// or with [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which
    /// gates the environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_params(&mut self, params: AcrobotParams) -> GymnasiumResult<()> {
        family::set_params(self, params)
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.10 exposes no sub-range device write through `ComputeClient`, so this uploads the
    /// whole `[N, P]` buffer from the host mirror. That is one allocation and no readback, which
    /// is why the mirror exists.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if `lane` is not below the lane count or if a field
    /// of `params` is outside its schema domain, a `Static` field differs from its schema default,
    /// or a value is not finite once narrowed to `f32`, and the cross-field
    /// [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`]. Returns
    /// [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::SetParams`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lane_params(&mut self, lane: usize, params: AcrobotParams) -> GymnasiumResult<()> {
        family::set_lane_params(self, lane, params)
    }

    /// Change selected lanes with one replacement parameter upload.
    ///
    /// All candidates and lane indices are validated before installation. Duplicate indices
    /// are rejected; an empty batch performs no upload. Previously retained leases remain valid.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for
    /// [`EnvironmentOperation::SetParams`] wrapping a [`GymnasiumError::EnvLifecycleError`] if an
    /// earlier provider failure left the environment terminally gated (see [`Self::disposition`]),
    /// before any candidate is checked. Returns [`GymnasiumError::ValueError`] if a lane index is
    /// out of range or repeated, or if a candidate's field is outside its schema domain, a `Static`
    /// field differs from its schema default, or a value is not finite once narrowed to `f32`, and
    /// the cross-field [`GymnasiumError::InvalidConfigError`] of [`EnvParams::validate`] for a
    /// candidate that fails it. Returns [`GymnasiumError::EnvironmentOperationError`] with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL panics during the upload, which gates the
    /// environment. On error no lane has changed.
    ///
    /// [`EnvironmentOperation::SetParams`]: gymnasium_core::EnvironmentOperation::SetParams
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`GymnasiumError::InvalidConfigError`]: gymnasium_core::GymnasiumError::InvalidConfigError
    /// [`GymnasiumError::ValueError`]: gymnasium_core::GymnasiumError::ValueError
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn set_lanes_params(&mut self, updates: &[(usize, AcrobotParams)]) -> GymnasiumResult<()> {
        family::set_lanes_params(self, updates)
    }

    /// Last known resident mutation disposition. Provider failures are terminally gated as
    /// `ProviderUnknown` or `Poisoned`; invalid caller actions leave this unchanged.
    /// This runtime query also observes failed readbacks drained after cancellation.
    pub fn disposition(&self) -> gymnasium_core::MutationDisposition {
        self.core.disposition()
    }

    #[cfg(test)]
    pub(crate) fn inject_failure(&mut self, stage: ResidentFailureStage) {
        self.core.inject_failure(stage);
    }

    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep<R>> {
        let n = self.core.num_envs;
        let step = self
            .core
            // SAFETY: each extent is the element count its handle holds. `ResidentCore::step` sizes
            // the `StepBuffers` for this env's N lanes of 4 state values, `counter_len` counters
            // and `ACROBOT_PARAM_COUNT` parameters per lane, and both `launch_step_handle` callers
            // (the all-lanes reset and `step_device_unchecked`) pass an exact `[N]` action.
            .step(AC_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                ac_autoreset_step::launch::<R>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 4),
                    ArrayArg::from_raw_parts(action_h, n),
                    b.seed,
                    ArrayArg::from_raw_parts(b.counters.clone(), b.counter_len),
                    ArrayArg::from_raw_parts(b.params.clone(), n * ACROBOT_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 4),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                );
            })?;
        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "Acrobot post-commit output boundary")?;
        let finished = catch_provider_panic(
            "Acrobot boundary classification and observation pack",
            || {
                let client = self.core.client();
                let out_terminated = client.empty(n * size_of::<u32>());
                let out_truncated = client.empty(n * size_of::<u32>());
                let out_obs = client.empty(n * 6 * size_of::<f32>());
                let (cubes, dim) = launch_dims(&client, n as u32, AC_CUBE_BLOCK);
                // SAFETY: the resident state holds N·4 values, the step's terminated flags N values
                // and the counters N·3 (two slots plus autoreset flags), covering the N·2 read
                // here; each output was just allocated above for the length passed.
                unsafe {
                    classify_and_pack_ac::launch::<R>(
                        &client,
                        cubes,
                        dim,
                        ArrayArg::from_raw_parts(self.core.state.clone(), n * 4),
                        ArrayArg::from_raw_parts(step.terminated.clone(), n),
                        ArrayArg::from_raw_parts(self.core.counters.clone(), n * 2),
                        ArrayArg::from_raw_parts(out_terminated.clone(), n),
                        ArrayArg::from_raw_parts(out_truncated.clone(), n),
                        ArrayArg::from_raw_parts(out_obs.clone(), n * 6),
                    );
                }
                #[cfg(test)]
                if self
                    .core
                    .take_failure_if(ResidentFailureStage::ClassificationPanic)
                {
                    panic!("Acrobot classification failure injection");
                }
                Ok((out_terminated, out_truncated, out_obs))
            },
        );
        let (terminated, truncated, obs) = finished.map_err(|source| {
            self.core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)
        })?;
        Ok(step.with_end_flags(terminated, truncated).with_observation(
            obs,
            vec![n, 6],
            DeviceDType::F32,
        ))
    }

    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("Acrobot observation pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let out = client.empty(n * 6 * size_of::<f32>());
            let (cubes, dim) = launch_dims(&client, n as u32, AC_CUBE_BLOCK);
            // SAFETY: the resident state holds N·4 values and `out` was just allocated above for
            // the N·6 values the launch writes.
            unsafe {
                pack_obs_ac::launch::<R>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * 4),
                    ArrayArg::from_raw_parts(out.clone(), n * 6),
                );
            }
            Ok(out)
        })
    }

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of a host reset (mirrors the resident CartPole's
    /// `reset_device`). `launch_step` advances the resident state on-device (autoreset with every
    /// lane `done`) and the returned transition handles are dropped, so nothing crosses to the
    /// host and this never triggers the wasm-unsafe blocking `read_one_unchecked`. A wasm caller
    /// reads the fresh state later via [`ResidentDiscreteEnv::obs_packed_buffer`].
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Reset`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]), or if replacing the autoreset
    /// flags or the reset launch fails; that failure is classified
    /// [`MutationDisposition::ProviderUnknown`] (or [`MutationDisposition::Poisoned`] once the
    /// launch has committed state) and gates the environment until it is reconstructed.
    ///
    /// [`EnvironmentOperation::Reset`]: gymnasium_core::EnvironmentOperation::Reset
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        family::try_reset_device(self)
    }

    /// Compatibility reset convenience. Use [`Self::try_reset_device`] for a typed provider
    /// error; this method records a failure in the resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }
}

impl<R: CubeClBackend> ResidentDiscreteEnv<R> for ResidentAcrobot<R> {
    /// Six-value trigonometric observation.
    const OBS_DIM: usize = 6;
    /// Discrete action count.
    const N_ACTIONS: usize = 3;
    /// Build a resident Acrobot for `num_envs` lanes with RNG `seed`. All lanes start
    /// "done", so the first [`Self::try_reset_device`] draws a fresh state.
    fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, device)
    }

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &R::Device {
        self.core.device()
    }

    fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        Self::try_reset_device(self)
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClBuffer<R>> {
        // SAFETY: `obs_packed_handle` allocates its output from THIS env's own
        // `self.core.client()`, whose selector is `self.core.device()` — the device recorded.
        unsafe {
            family::fresh_output_lease(&self.core, vec![self.core.num_envs, Self::OBS_DIM], || {
                self.obs_packed_handle()
            })
        }
    }

    /// One checked resident step driven by a device `[N]` `u32` action lease.
    /// The action payload stays on-device, but validation is synchronous: reusable validity flags
    /// cross to the host before physics launches. An invalid action therefore leaves resident
    /// state unchanged; a valid call still pays that validation readback. The transition signals
    /// and packed observation remain device leases.
    fn step_device(&mut self, action: CubeClBuffer<R>) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device(self, action)
    }

    async fn step_device_async(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        family::step_device_async(self, action).await
    }
}

impl<R: CubeClBackend> ResidentFamily for ResidentAcrobot<R> {
    type Runtime = R;
    type Params = AcrobotParams;
    const ACTION: ResidentAction = ResidentAction::Discrete;
    const OBSERVATION_ROW: &'static [usize] = &[6];
    const RESET_LABEL: &'static str = "Acrobot reset allocation and launch";
    const UNCHECKED_STEP_LABEL: &'static str = "Acrobot unchecked resident step launch";

    fn core(&self) -> &ResidentCore<R> {
        &self.core
    }

    fn core_mut(&mut self) -> &mut ResidentCore<R> {
        &mut self.core
    }

    fn launch_step_handle(&mut self, action: Handle) -> GymnasiumResult<DeviceStep<R>> {
        Self::launch_step_handle(self, action)
    }

    fn observation_handle(&self) -> GymnasiumResult<Handle> {
        self.obs_packed_handle()
    }

    /// The launch already packed this transition's observation alongside its boundary
    /// classification, so there is nothing left to attach.
    fn attach_observation(&mut self, step: DeviceStep<R>) -> GymnasiumResult<DeviceStep<R>> {
        Ok(step)
    }
}

impl<R: CubeClBackend> ResidentAcrobot<R> {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, boundary
    /// classification, reward, autoreset, and packed observation stay on the selected CubeCL
    /// device; this method performs no host validation or device-to-host readback. Transition
    /// outputs remain fresh so existing [`DeviceStep`] leases stay valid after later steps.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::EnvironmentOperationError`] for [`EnvironmentOperation::Step`]
    /// wrapping a [`GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (see [`Self::disposition`]); with
    /// [`MutationDisposition::ProviderUnknown`] if CubeCL fails while allocating or launching the
    /// step; or with [`MutationDisposition::Poisoned`] if a failure follows the state commit
    /// (assembling the transition's end flags or observation). The last two gate the environment
    /// until it is reconstructed. Action values are not checked, so an invalid action is not
    /// reported.
    ///
    /// [`EnvironmentOperation::Step`]: gymnasium_core::EnvironmentOperation::Step
    /// [`GymnasiumError::EnvLifecycleError`]: gymnasium_core::GymnasiumError::EnvLifecycleError
    /// [`GymnasiumError::EnvironmentOperationError`]: gymnasium_core::GymnasiumError::EnvironmentOperationError
    /// [`MutationDisposition::Poisoned`]: gymnasium_core::MutationDisposition::Poisoned
    /// [`MutationDisposition::ProviderUnknown`]: gymnasium_core::MutationDisposition::ProviderUnknown
    ///
    /// # Safety
    ///
    /// The caller must prove that `action`'s raw handle came from the same
    /// `R::client(self.device())` (CubeCL exposes no raw-handle origin/device identity),
    /// has the actual contiguous `[self.num_envs()]` `u32` extent and dtype described by its
    /// typed lease, contains only values in `[0, 3)`, does not alias any environment-owned state
    /// or scratch allocation, and remains alive and unmodified for the launch. The typed lease metadata can itself be forged
    /// through its unsafe constructor, so the caller owns these raw-handle, shape, dtype, and value
    /// proofs. Violating them can bind foreign memory or propagate invalid values through physics.
    ///
    /// "Alive for the launch" lasts until the step has run, not until this call returns: this
    /// environment queues its work on the CubeCL stream of the thread that built it, and CubeCL
    /// does not keep a queued launch's inputs reserved. An action allocated from any other thread
    /// must be kept until a read of this step's output has submitted the step.
    ///
    /// The checked doors meet the aliasing rule by passing a fresh copy that their validation
    /// launch wrote and nothing else retains.
    pub unsafe fn step_device_unchecked(
        &mut self,
        action: CubeClBuffer<R>,
    ) -> GymnasiumResult<DeviceStep<R>> {
        // SAFETY: forwarded to this method's caller contract above.
        unsafe { family::step_device_unchecked(self, action) }
    }
}
