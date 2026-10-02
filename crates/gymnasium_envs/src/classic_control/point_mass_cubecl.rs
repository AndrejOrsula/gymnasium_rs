//! A fully GPU-resident PointMass2D (feature `cubecl-wgpu`) — the FIRST resident continuous env
//! with `ACT_DIM > 1` and per-dimension-DIFFERING action bounds (`ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`),
//! exercising the `[N, ACT_DIM]` action-lease contract end to end (the kernel reads
//! `in_action[idx * 2 + k]`, not the 1-dim envs' `in_action[idx]`). State (`x`, `y`, `vx`,
//! `vy`) plus a per-lane step counter live as device handles held across steps;
//! [`WgpuResidentPointMass::step_device`] takes a CONTINUOUS `[N, 2]` `f32` thrust lease and runs
//! physics + reward + step-cap autoreset on-device. Its checked door synchronously reads reusable
//! validation flags; [`WgpuResidentPointMass::step_device_unchecked`] omits that readback when
//! the caller proves the action contract.
//! [`ResidentContinuousEnv::obs_packed_buffer`] emits `[N, 4] = [x, y, vx, vy]` (the observation
//! IS the state, like MountainCarContinuous).
//!
//! PointMass never self-terminates, so a lane resets at a fixed step cap (200) via the same
//! `done`-driven NextStep autoreset the resident Pendulum uses (the public transition maps the
//! internal done signal to `truncated`); fresh init states are drawn on-device via the shared
//! in-kernel murmur3 (`‖p‖ ∈ [reset_radius_low, reset_radius_high)`, by default `[1.5, 2.5)`;
//! angle `∈ [-π, π)`; `v = 0`).
//!
//! Physics mirrors the CPU [`super::point_mass::PointMassEnv`] exactly, but in f32 (WGSL has no
//! f64): per-dimension clip into each dimension's OWN bounds before the dynamics while the
//! `-0.05·‖a‖²` reward penalty uses the RAW action; drag-damped integration
//! `v' = v + a·dt - 0.1·v·dt` clamped per component to `±5`; position clamped to the `[-3, 3]²`
//! arena with an inelastic per-component wall stop; reward `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step
//! position. f32/wgpu → seed-stable + within-tolerance of an f32 scalar oracle, not bit-exact;
//! constructors check element/byte extents and the u32 index limit. Kernels tile across a
//! `CubeCount` grid and length-guard each lane; provider memory limits still apply.

use cubecl::prelude::*;
use cubecl::server::Handle;
use cubecl::wgpu::{WgpuDevice, WgpuRuntime};
use gymnasium_core::{CubeClWgpuBuffer, EnvParams, GymnasiumResult};

use super::point_mass_params as param_layout;
use super::point_mass_params::{POINT_MASS_PARAM_COUNT, PointMassParams};

/// PointMass's per-lane scene: the arena and the mass, sized by the lane's own arena bound.
impl super::resident::ResidentSceneEnv for WgpuResidentPointMass {
    fn lane_scenes(&self) -> GymnasiumResult<Vec<gymnasium_core::Scene>> {
        let observations =
            <Self as super::resident::ResidentContinuousEnv>::lane_observations(self)?;
        observations
            .iter()
            .enumerate()
            .map(|(lane, obs)| {
                let params = PointMassParams::from_values(&self.core.lane_params_f64(lane)?)?;
                let state = super::point_mass::PointMassState::new(
                    f64::from(obs[0]),
                    f64::from(obs[1]),
                    f64::from(obs[2]),
                    f64::from(obs[3]),
                );
                Ok(super::visual::point_mass_scene(state, &params))
            })
            .collect()
    }
}

#[cfg(test)]
use super::resident::ResidentFailureStage;
use super::resident::{
    ActionValidationSpec, DeviceStep, ResidentContinuousEnv, ResidentCore, catch_provider_panic,
    check_resident_params, hash_draw, launch_dims, resident_lease, validate_buffer_bytes,
    validate_device_continuous_action_buffer, validate_device_continuous_action_buffer_async,
    validate_launch_elements,
};

/// Units per cube (mirrors the resident Pendulum block); bounds the cubecl thread count.
const PM_CUBE_BLOCK: u32 = 64;

/// The step cap at which the never-terminating PointMass autoresets — the CPU env's
/// `POINT_MASS_MAX_EPISODE_STEPS`. Baked into the kernel AND re-exported as
/// [`ResidentContinuousEnv::MAX_EPISODE_STEPS`] from the SAME const (the resident Pendulum's
/// pattern), so the two can never drift.
const PM_STEP_CAP: u32 = 200;

/// Fully on-device PointMass step WITH step-cap autoreset. The bounds and coefficients quoted
/// below are the defaults; each is read per lane from `params`. A live lane steps the physics
/// (per-dimension thrust clip — `ax` to `[-1, 1]`, `ay` to `[-2, 2]` — drag-damped velocity
/// clamped per component to `[-5, 5]`, position clamped to the `[-3, 3]²` arena with an
/// inelastic per-component wall stop) + the dense reward `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step
/// position and the RAW action; a lane whose `in_done` is set (it hit the 200-step cap last
/// step) is RESET instead — fresh `‖p‖` in the lane's reset-radius range (by default
/// `[1.5, 2.5)`), angle `∈ [-π, π)`, `v = 0` drawn
/// on-device, `reward = 0`, `first = 1`, per-lane `episode` (counter slot 0) advanced +
/// `step_count` (slot 1) zeroed.
/// The action buffer is `[N, 2]` lane-major: lane `i`'s thrust dims at `in_action[i*2 + k]` —
/// the ACT_DIM > 1 indexing this env exists to exercise.
#[cube(launch)]
// π baked as an f32 literal: `#[cube]` compiles to WGSL and does not expand
// `f32::consts::PI` through the macro.
#[allow(
    clippy::too_many_arguments,
    clippy::approx_constant,
    clippy::excessive_precision
)]
fn point_mass_autoreset_step(
    in_state: &Array<f32>,
    in_action: &Array<f32>,
    in_done: &Array<u32>,
    seed: &Array<u32>,
    counters: &mut Array<u32>,
    params: &Array<f32>,
    out_state: &mut Array<f32>,
    out_terminated: &mut Array<u32>,
    out_reward: &mut Array<f32>,
    out_first: &mut Array<u32>,
) {
    // `in_state`/`out_state` are packed `[N, 4]` lane-major (lane `i`'s dims at
    // `state[i*4 + d]`, d = 0:x, 1:y, 2:vx, 3:vy). `in_action` is `[N, 2]` lane-major, so the
    // lane guard is `in_action.len() / 2 == N` (NOT `in_action.len()` — the 1-dim envs' guard).
    let n = in_action.len() / 2;
    if ABSOLUTE_POS < n {
        let idx = ABSOLUTE_POS;
        let lane = u32::cast_from(ABSOLUTE_POS);
        // Per-lane parameters, one flat row of POINT_MASS_PARAM_COUNT slots per lane. The
        // indices are the ones `point_mass_params` publishes; the host test pins them against
        // the schema.
        let p = idx * POINT_MASS_PARAM_COUNT;
        if in_done[idx] == 1u32 {
            // RESET PATH: draw a fresh init state on-device — radius in the outer ring, angle in
            // [-π, π), zero velocity.
            let ep = counters[idx * 2];
            let base = seed[0] ^ (lane * 2654435761u32) ^ (ep * 40503u32);
            let radius_low = params[p + param_layout::IDX_RESET_RADIUS_LOW];
            let radius = hash_draw(
                base ^ 1u32,
                radius_low,
                params[p + param_layout::IDX_RESET_RADIUS_HIGH] - radius_low,
            );
            let angle = hash_draw(base ^ 2u32, -3.14159265f32, 6.2831853f32);
            out_state[idx * 4] = radius * angle.cos();
            out_state[idx * 4 + 1] = radius * angle.sin();
            out_state[idx * 4 + 2] = 0.0f32;
            out_state[idx * 4 + 3] = 0.0f32;
            out_terminated[idx] = 0u32;
            out_reward[idx] = 0.0f32;
            out_first[idx] = 1u32;
            counters[idx * 2] = ep + 1u32;
            counters[idx * 2 + 1] = 0u32;
        } else {
            let drag = params[p + param_layout::IDX_DRAG];
            let action_cost = params[p + param_layout::IDX_ACTION_COST];
            let arena = params[p + param_layout::IDX_ARENA_BOUND];
            let max_speed = params[p + param_layout::IDX_MAX_SPEED];
            let dt = params[p + param_layout::IDX_DT];
            // Per-dimension action bounds — DIFFERENT per dimension (the point of this env).
            let ax_low = params[p + param_layout::IDX_ACTION_LOW_X];
            let ay_low = params[p + param_layout::IDX_ACTION_LOW_Y];
            let ax_high = params[p + param_layout::IDX_ACTION_HIGH_X];
            let ay_high = params[p + param_layout::IDX_ACTION_HIGH_Y];

            let x = in_state[idx * 4];
            let y = in_state[idx * 4 + 1];
            let vx = in_state[idx * 4 + 2];
            let vy = in_state[idx * 4 + 3];
            // ACT_DIM = 2 indexing: lane `idx`'s thrust dims are adjacent.
            let a0 = in_action[idx * 2];
            let a1 = in_action[idx * 2 + 1];
            // Thrust clipped per dimension into ITS OWN bounds before the dynamics (the reward
            // penalty below deliberately uses the RAW a0/a1).
            let fx = select(a0 < ax_low, ax_low, select(a0 > ax_high, ax_high, a0));
            let fy = select(a1 < ay_low, ay_low, select(a1 > ay_high, ay_high, a1));

            // v' = clamp(v + a·dt - drag·v·dt, ±max_speed), per component.
            let nvx0 = vx + fx * dt - drag * vx * dt;
            let nvx1 = select(
                nvx0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(nvx0 > max_speed, max_speed, nvx0),
            );
            let nvy0 = vy + fy * dt - drag * vy * dt;
            let nvy1 = select(
                nvy0 < 0.0f32 - max_speed,
                0.0f32 - max_speed,
                select(nvy0 > max_speed, max_speed, nvy0),
            );

            // p' = clamp(p + v'·dt, ±arena); a wall contact zeroes THAT component's velocity if
            // it still points into the wall (nested selects — no boolean `&&` in the kernel).
            let nx0 = x + nvx1 * dt;
            let nx = select(
                nx0 < 0.0f32 - arena,
                0.0f32 - arena,
                select(nx0 > arena, arena, nx0),
            );
            let vx_low_wall = select(nvx1 < 0.0f32, 0.0f32, nvx1);
            let vx_walled = select(nx <= 0.0f32 - arena, vx_low_wall, nvx1);
            let vx_high_wall = select(vx_walled > 0.0f32, 0.0f32, vx_walled);
            let nvx = select(nx >= arena, vx_high_wall, vx_walled);

            let ny0 = y + nvy1 * dt;
            let ny = select(
                ny0 < 0.0f32 - arena,
                0.0f32 - arena,
                select(ny0 > arena, arena, ny0),
            );
            let vy_low_wall = select(nvy1 < 0.0f32, 0.0f32, nvy1);
            let vy_walled = select(ny <= 0.0f32 - arena, vy_low_wall, nvy1);
            let vy_high_wall = select(vy_walled > 0.0f32, 0.0f32, vy_walled);
            let nvy = select(ny >= arena, vy_high_wall, vy_walled);

            // Dense, always <= 0: `-(‖p'‖ + 0.05·‖a‖²)` on the POST-step position + RAW action.
            let reward = 0.0f32 - ((nx * nx + ny * ny).sqrt() + action_cost * (a0 * a0 + a1 * a1));

            let sc = counters[idx * 2 + 1] + 1u32;
            out_state[idx * 4] = nx;
            out_state[idx * 4 + 1] = ny;
            out_state[idx * 4 + 2] = nvx;
            out_state[idx * 4 + 3] = nvy;
            out_terminated[idx] = select(sc >= PM_STEP_CAP, 1u32, 0u32);
            out_reward[idx] = reward;
            out_first[idx] = 0u32;
            counters[idx * 2 + 1] = sc;
        }
    }
}

/// Pack the resident state into one row-major `[N, 4]` obs buffer `[x, y, vx, vy]` (the
/// PointMass observation IS the state), entirely on-device.
#[cube(launch)]
fn pack_obs_point_mass(state: &Array<f32>, out: &mut Array<f32>) {
    // `state` is packed `[N, 4]` lane-major; a straight per-lane copy into the FRESH obs buffer.
    let n = state.len() / 4;
    if ABSOLUTE_POS < n {
        let i = ABSOLUTE_POS;
        let base = i * 4;
        out[base] = state[base];
        out[base + 1] = state[base + 1];
        out[base + 2] = state[base + 2];
        out[base + 3] = state[base + 3];
    }
}

/// A fully GPU-RESIDENT batched PointMass2D on the wgpu runtime — the first resident continuous
/// env with a MULTI-DIMENSIONAL action. State (`x`, `y`, `vx`, `vy`, and the per-lane counters)
/// lives as
/// device handles held across steps; [`Self::step_device`] runs one on-device step (physics +
/// dense reward + step-cap autoreset) driven by a CONTINUOUS `[N, 2]` `f32` thrust lease, and
/// [`ResidentContinuousEnv::obs_packed_buffer`] emits the `[N, 4]` `[x, y, vx, vy]` observation
/// without an observation host round-trip; the checked action door still reads reusable validity
/// flags. Implements [`ResidentContinuousEnv`] with `ACT_DIM = 2` and
/// per-dimension-DIFFERING bounds, so a generic actor-critic trainer must consume
/// `ACTION_LOW_PER_DIM`/`ACTION_HIGH_PER_DIM` (the scalar consts cannot express this env).
///
/// f32/wgpu → seed-stable + within-tolerance, not bit-exact. Constructors check lane extents
/// and the u32 index limit; provider memory limits still apply.
pub struct WgpuResidentPointMass {
    /// Shared resident plumbing: the packed `[N, 4]` lane-major state (lane `i`'s dims at
    /// `state[i*4 + d]`, d = 0:x, 1:y, 2:vx, 3:vy), the `done`/`episode` autoreset flags and the
    /// RNG seed.
    /// The per-lane step counter that drives the 200-step-cap autoreset lives in this core's
    /// merged counter buffer, in slot 1.
    core: ResidentCore,
}

impl WgpuResidentPointMass {
    /// Build on the default WGPU device selector, retaining the panic-on-invalid-config
    /// constructor the other resident envs offer.
    ///
    /// # Panics
    ///
    /// Panics when configuration validation or the underlying provider cannot construct the
    /// environment. Use [`Self::try_new`] when the caller needs a typed error.
    pub fn new(num_envs: usize, seed: u64) -> Self {
        Self::try_new(num_envs, seed)
            .unwrap_or_else(|error| panic!("invalid resident PointMass configuration: {error}"))
    }

    /// Fallible constructor using the default WGPU device selector.
    pub fn try_new(num_envs: usize, seed: u64) -> GymnasiumResult<Self> {
        Self::try_new_on(num_envs, seed, WgpuDevice::default())
    }

    /// Fallible constructor with an explicit WGPU device selector.
    pub fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        Self::try_new_with_params_on(num_envs, seed, PointMassParams::defaults(), device)
    }

    /// Fallible constructor that gives every lane an explicit parameter set.
    ///
    /// The parameters are the same [`PointMassParams`] the host environment takes, cast once to
    /// `f32` for the device, and every lane starts at the same level.
    pub fn try_new_with_params_on(
        num_envs: usize,
        seed: u64,
        params: PointMassParams,
        device: WgpuDevice,
    ) -> GymnasiumResult<Self> {
        check_resident_params(&params)?;
        let (low, high) = <Self as ResidentContinuousEnv>::action_bounds()?;
        let obs_elements =
            validate_launch_elements(num_envs, Self::OBS_DIM, "PointMass observation")?;
        validate_buffer_bytes(
            obs_elements,
            core::mem::size_of::<f32>(),
            "PointMass observation",
        )?;
        let action_elements = validate_launch_elements(
            num_envs,
            <Self as ResidentContinuousEnv>::ACT_DIM,
            "PointMass action",
        )?;
        validate_buffer_bytes(
            action_elements,
            core::mem::size_of::<f32>(),
            "PointMass action",
        )?;
        let core = ResidentCore::try_new_on(
            num_envs,
            4,
            2,
            &params.to_f32_values(),
            seed,
            device,
            ActionValidationSpec::Continuous { low, high },
        )?;
        Ok(Self { core })
    }

    /// WGPU device selector used by this environment.
    pub const fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    /// Give every lane the same parameters, taking effect on the next launch.
    ///
    /// A lane that autoresets on that launch draws its fresh state from the new bounds in the
    /// kernel, with no host synchronisation: the parameters never leave the device between the
    /// write and the draw.
    pub fn set_params(&mut self, params: PointMassParams) -> GymnasiumResult<()> {
        {
            check_resident_params(&params)?;
            self.core.set_all_params(&params.to_f32_values())
        }
    }

    /// Give one lane its own level, leaving every other lane untouched.
    ///
    /// CubeCL 0.10 exposes no sub-range device write through `ComputeClient`, so this uploads the
    /// whole `[N, P]` buffer from the host mirror. That is one allocation and no readback, which
    /// is why the mirror exists.
    pub fn set_lane_params(&mut self, lane: usize, params: PointMassParams) -> GymnasiumResult<()> {
        {
            check_resident_params(&params)?;
            self.core.set_lane_params(lane, &params.to_f32_values())
        }
    }

    /// Change selected lanes with one replacement parameter upload.
    ///
    /// All candidates and lane indices are validated before installation. Duplicate indices
    /// are rejected; an empty batch performs no upload. Previously retained leases remain valid.
    pub fn set_lanes_params(
        &mut self,
        updates: &[(usize, PointMassParams)],
    ) -> GymnasiumResult<()> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::SetParams)?;
        let rows = updates
            .iter()
            .map(|(lane, params)| {
                check_resident_params(params)?;
                Ok((*lane, params.to_f32_values()))
            })
            .collect::<GymnasiumResult<Vec<_>>>()?;
        self.core.set_lanes_params(&rows)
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

    /// Launch one on-device autoreset step from an already-on-device `f32` action handle
    /// (`[N, 2]` = `N·ACT_DIM` f32 values, lane-major), advance the resident state + `done` in
    /// place, and return this transition's reward/terminated/truncated/first device signals.
    fn launch_step_handle(&mut self, action_h: Handle) -> GymnasiumResult<DeviceStep> {
        // The shared plumbing (output-buffer alloc, grid dimensioning, state+done commit,
        // `DeviceStep` assembly) lives in [`ResidentCore::step`]; only this kernel call — with
        // the step-cap counter now shares the core's merged `[N, 2]` counter buffer, freeing a
        // storage-buffer slot for the per-lane parameter buffer.
        let n = self.core.num_envs;
        let step = self
            .core
            .step(PM_CUBE_BLOCK, move |client, cubes, dim, b| unsafe {
                point_mass_autoreset_step::launch::<WgpuRuntime>(
                    client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(b.in_state.clone(), n * 4),
                    // `[N, 2]` action extent: N·ACT_DIM elements, lane-major.
                    ArrayArg::from_raw_parts(action_h, n * 2),
                    ArrayArg::from_raw_parts(b.in_done.clone(), n),
                    ArrayArg::from_raw_parts(b.seed.clone(), 1),
                    ArrayArg::from_raw_parts(b.counters.clone(), n * 2),
                    ArrayArg::from_raw_parts(b.params.clone(), n * POINT_MASS_PARAM_COUNT),
                    ArrayArg::from_raw_parts(b.out_state.clone(), n * 4),
                    ArrayArg::from_raw_parts(b.out_terminated.clone(), n),
                    ArrayArg::from_raw_parts(b.out_reward.clone(), n),
                    ArrayArg::from_raw_parts(b.out_first.clone(), n),
                );
            })?;

        #[cfg(test)]
        let step = self
            .core
            .finish_family_step(step, "PointMass post-commit output boundary")?;
        // PointMass has no terminal state. The kernel's done signal is solely the 200-step
        // TimeLimit boundary retained by `ResidentCore` for NextStep autoreset.
        let truncated = step.terminated.clone();
        Ok(step.with_end_flags(self.core.zero_flags(), truncated))
    }

    /// The CURRENT resident state as one row-major `[N, 4]` device obs buffer `[x, y, vx, vy]`,
    /// packed on-device via `pack_obs_point_mass` — no host read. A fresh buffer independent of
    /// the resident state, so reading it never blocks a later step.
    ///
    /// Private producer detail: consumers take the typed
    /// [`ResidentContinuousEnv::obs_packed_buffer`] lease, which attaches the shape/dtype/device
    /// this bare handle cannot carry.
    fn obs_packed_handle(&self) -> GymnasiumResult<Handle> {
        catch_provider_panic("PointMass observation allocation and pack", || {
            let client = self.core.client();
            let n = self.core.num_envs;
            let obs_dim = <Self as ResidentContinuousEnv>::OBS_DIM;
            let out = client.empty(n * obs_dim * core::mem::size_of::<f32>());
            let (cubes, dim) = launch_dims(n as u32, PM_CUBE_BLOCK);
            unsafe {
                pack_obs_point_mass::launch::<WgpuRuntime>(
                    &client,
                    cubes,
                    dim,
                    ArrayArg::from_raw_parts(self.core.state.clone(), n * 4),
                    ArrayArg::from_raw_parts(out.clone(), n * obs_dim),
                );
            }
            Ok(out)
        })
    }

    /// Reset every lane to a fresh on-device init state WITHOUT any host read — the browser-safe
    /// counterpart of [`ResidentContinuousEnv::reset`] (mirrors the resident Pendulum's
    /// `reset_device`). Nothing crosses to the host; a wasm caller reads the fresh state later
    /// via [`ResidentContinuousEnv::obs_packed_buffer`].
    pub fn try_reset_device(&mut self) -> GymnasiumResult<()> {
        self.core.reset_flags()?;
        let result = catch_provider_panic("PointMass reset allocation and launch", || {
            let client = self.core.client();
            // The autoreset action buffer is [N, ACT_DIM] wide, matching the step kernel's read.
            let reset_actions =
                vec![0.0f32; self.core.num_envs * <Self as ResidentContinuousEnv>::ACT_DIM];
            self.launch_step_handle(client.create_from_slice(f32::as_bytes(&reset_actions)))
        });
        match result {
            Ok(_) => Ok(()),
            Err(source) => Err(self.core.reset_failure(source)),
        }
    }

    /// Compatibility reset convenience. Use [`Self::try_reset_device`] for a typed provider
    /// error; this method records a failure in the resident health owner and returns nothing.
    pub fn reset_device(&mut self) {
        let _ = self.try_reset_device();
    }
}

impl ResidentContinuousEnv for WgpuResidentPointMass {
    /// Observation dimensionality (`[x, y, vx, vy]`).
    const OBS_DIM: usize = 4;
    /// Continuous action dimensionality — the first resident env with `ACT_DIM > 1`.
    const ACT_DIM: usize = 2;
    /// Legacy scalar bounds: the per-dimension bounds DIFFER here (`[-1, 1]` × `[-2, 2]`), which
    /// a single scalar cannot express, so these carry the widest per-dimension ENVELOPE
    /// (`[-2, 2]`, still symmetric). [`Self::ACTION_LOW_PER_DIM`]/[`Self::ACTION_HIGH_PER_DIM`]
    /// are the authoritative bounds; [`ResidentContinuousEnv::action_bounds`] validates and
    /// serves them, and `step_device` validates actions against them per dimension.
    const ACTION_LOW: f32 = -2.0;
    const ACTION_HIGH: f32 = 2.0;
    /// Per-dimension action bounds: thrust `ax ∈ [-1, 1]`, `ay ∈ [-2, 2]`.
    const ACTION_LOW_PER_DIM: &'static [f32] = &[-1.0, -2.0];
    const ACTION_HIGH_PER_DIM: &'static [f32] = &[1.0, 2.0];
    /// PointMass never self-terminates; the resident kernel resets at this fixed step cap.
    /// Defined from the in-kernel `PM_STEP_CAP` so the two cannot drift.
    const MAX_EPISODE_STEPS: usize = PM_STEP_CAP as usize;

    /// Build a resident PointMass for `num_envs` lanes with RNG `seed`. All lanes start "done",
    /// so the first [`Self::reset`] draws a fresh on-device init state per lane.
    fn try_new_on(num_envs: usize, seed: u64, device: WgpuDevice) -> GymnasiumResult<Self> {
        WgpuResidentPointMass::try_new_on(num_envs, seed, device)
    }

    /// Number of parallel lanes.
    fn num_envs(&self) -> usize {
        self.core.num_envs
    }

    fn device(&self) -> &WgpuDevice {
        self.core.device()
    }

    /// Reset every lane to a fresh on-device init state (one all-lanes-done autoreset step). No
    /// host read — the next `obs_packed_buffer`/`step_device` sees the fresh states.
    fn reset(&mut self) {
        let _ = self.try_reset_device();
    }

    fn obs_packed_buffer(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Render)?;
        let handle = self.obs_packed_handle().map_err(|source| {
            ResidentCore::unchanged_failure(gymnasium_core::EnvironmentOperation::Render, source)
        })?;
        // SAFETY (`resident_lease`): `obs_packed_handle` allocates its output from THIS env's
        // own `self.core.client()`, whose selector is `self.core.device()` — the device passed
        // here.
        unsafe {
            resident_lease(
                handle,
                vec![self.core.num_envs, Self::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
                self.core.device(),
            )
        }
    }

    /// One checked resident step driven by a DEVICE `f32` action lease (`[N, 2]` thrust values,
    /// lane-major). The action payload stays on-device, but validation is synchronous: reusable
    /// validity flags cross to the host before physics launches. An invalid action therefore leaves
    /// resident state unchanged; a valid call still pays that validation readback. The differing
    /// per-dimension bounds remain immutable device data, and the transition signals/observation
    /// remain device leases.
    fn step_device(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        let validated = validate_device_continuous_action_buffer(
            &action,
            &[self.core.num_envs, Self::ACT_DIM],
            self.core.device(),
            self.core.action_validation(),
        )
        .map_err(|source| self.core.validation_failure(source))?;
        // SAFETY: the checked validator established all action metadata and values, and returned
        // a fresh copy of them, so a later write to the caller's buffer cannot reach the step.
        unsafe { self.step_device_unchecked(validated) }
    }

    async fn step_device_async(&mut self, action: CubeClWgpuBuffer) -> GymnasiumResult<DeviceStep> {
        self.core
            .ensure_ready(gymnasium_core::EnvironmentOperation::Step)?;
        let validated = validate_device_continuous_action_buffer_async(
            &action,
            &[self.core.num_envs, Self::ACT_DIM],
            self.core.device(),
            self.core.action_validation(),
        )
        .await
        .map_err(|source| self.core.validation_failure(source))?;
        // SAFETY: the checked validator established all action metadata and values, and returned
        // a fresh copy of them, so a later write to the caller's buffer cannot reach the step.
        unsafe { self.step_device_unchecked(validated) }
    }
}

#[cfg(feature = "cubecl-wgpu")]
impl WgpuResidentPointMass {
    /// Run one resident step without validation or flag readback.
    ///
    /// This is the genuinely resident/deferred-validation door. Physics, reward, autoreset, and
    /// packed observation stay on the selected WGPU device; this method performs no host
    /// validation or device-to-host readback. Transition outputs remain fresh so existing
    /// [`DeviceStep`] leases stay valid after later steps.
    ///
    /// # Safety
    ///
    /// The caller must prove that `action`'s raw handle came from the same
    /// `WgpuRuntime::client(self.device())` (CubeCL exposes no raw-handle origin/device identity),
    /// has the actual contiguous `[self.num_envs(), Self::ACT_DIM]` `f32` extent and dtype
    /// described by its typed lease, contains only finite values in each inclusive per-dimension
    /// action interval (`[-1, 1]` for x and `[-2, 2]` for y), does not alias any environment-owned
    /// state or scratch allocation, and remains alive and unmodified for the launch. The typed
    /// lease metadata can itself be forged through its unsafe constructor, so the caller owns
    /// these raw-handle, shape, dtype, and value proofs. Violating them can bind foreign memory or
    /// propagate invalid values through physics.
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
        action: CubeClWgpuBuffer,
    ) -> GymnasiumResult<DeviceStep> {
        let result = catch_provider_panic("PointMass unchecked resident step launch", || {
            let step = self.launch_step_handle(action.into_handle())?;
            let observation = self.obs_packed_handle().map_err(|source| {
                self.core
                    .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)
            })?;
            Ok(step.with_observation(
                observation,
                vec![self.core.num_envs, Self::OBS_DIM],
                gymnasium_core::DeviceDType::F32,
            ))
        });
        match result {
            Ok(step) => Ok(step),
            Err(source) => Err(self
                .core
                .poisoned_failure(gymnasium_core::EnvironmentOperation::Step, source)),
        }
    }
}
