//! Device-resident versions of the device-task rows (features `cubecl-wgpu` and `cubecl-cpu`).
//!
//! Each `Resident*` type keeps every lane's state row on the device in exactly the host row's
//! layout and runs one `#[cube(launch)]` autoreset step per decision: a lane whose previous step
//! ended draws its next episode from the key the resident rows share
//! (`seed ^ lane·2654435761 ^ episode·40503`, see [`super::resident_key`]); every other lane runs
//! the kernel transcription of the row's host step. A classification launch then splits the
//! step's end flag into `terminated` (the row's terminal slot) and `truncated` (the registered
//! episode limit) and writes the observation, and the observation lease packs it again on
//! demand. Discrete pixel rows implement [`ResidentPixelEnv`]; continuous rows implement
//! [`ResidentContinuousEnv`] with the observation flattened.
//!
//! One GPU thread steps one lane: the field rows loop over their grids inside the thread, so a
//! batch of lanes is what fills the device. The kernels are `f32` transcriptions of the host
//! steps, so a resident lane follows the host row to rounding (fused multiply-adds and
//! transcendental accuracy differ by device), not bit for bit.
//!
//! [`ResidentPixelEnv`]: crate::classic_control::resident::ResidentPixelEnv
//! [`ResidentContinuousEnv`]: crate::classic_control::resident::ResidentContinuousEnv

use cubecl::prelude::*;

mod cell_garden;
mod echo_locate;
mod fluid_herding;
mod hidden_lander;
mod maze;
mod pattern_sculpting;
mod shepherd;
mod wildfire;

pub use cell_garden::*;
pub use echo_locate::*;
pub use fluid_herding::*;
pub use hidden_lander::*;
pub use maze::*;
pub use pattern_sculpting::*;
pub use shepherd::*;
pub use wildfire::*;

/// The murmur3 finalizer: the host [`crate::device_tasks::mix`].
#[cube]
pub(crate) fn mix(counter: u32) -> u32 {
    let mut h = counter;
    h ^= h >> 16u32;
    h *= 0x85eb_ca6bu32;
    h ^= h >> 13u32;
    h *= 0xc2b2_ae35u32;
    h ^= h >> 16u32;
    h
}

/// The host [`crate::device_tasks::hash3()`].
#[cube]
pub(crate) fn hash3(key: u32, a: u32, b: u32) -> u32 {
    mix(key ^ mix((a * 0x9e37_79b9u32) ^ b))
}

/// The host [`crate::device_tasks::unit`].
#[cube]
pub(crate) fn unit(hash: u32) -> f32 {
    f32::cast_from(hash & 0x00ff_ffffu32) / 16_777_216.0f32
}

/// The host [`crate::device_tasks::clamp`]: `high` above it, `value` inside, `low` below or for NaN.
#[cube]
pub(crate) fn clampf(value: f32, low: f32, high: f32) -> f32 {
    select(value > high, high, select(value >= low, value, low))
}

/// The host [`crate::device_tasks::key_of`] of the row at `base`.
#[cube]
pub(crate) fn key_at(state: &[f32], base: usize) -> u32 {
    u32::cast_from(state[base + 1]) | (u32::cast_from(state[base + 2]) << 16u32)
}

/// The host [`crate::device_tasks::start_row`] for the `dim`-wide row at `base`.
#[cube]
pub(crate) fn start_row(key: u32, state: &mut [f32], base: usize, dim: usize) {
    for k in 0..dim {
        state[base + k] = 0.0f32;
    }
    state[base + 1] = f32::cast_from(key & 0xffffu32);
    state[base + 2] = f32::cast_from(key >> 16u32);
}

/// The flag slot of lane `lane` among `num_envs` lanes with two counters each.
#[cube]
pub(crate) fn flag_slot(lane: usize, num_envs: usize) -> usize {
    num_envs * 2 + lane
}

/// Declare one resident device-task row: its kernels (from the row's `spawn`, `advance` and
/// `observe` cube functions) and its public type over the shared resident family. The invoking
/// module defines `WIDTH` (the state row's width), `OBS` (the observation's length) and `CAP`
/// (the episode limit, `u32`), which the kernels name directly.
///
/// `discrete` rows read a `u32` action and implement `ResidentPixelEnv` (`[C, H, W]`);
/// `continuous` rows read `ACT` `f32` values per lane and implement `ResidentContinuousEnv`.
macro_rules! resident_task {
    (
        $(#[$meta:meta])*
        $name:ident, $wgpu:ident, $cpu:ident, $task:ty, $label:literal,
        kernels($step:ident, $classify:ident, $pack:ident),
        cube($spawn:path, $advance:path, $observe:path),
        $kind:ident $kind_args:tt
    ) => {
        $crate::device_tasks::resident::resident_task!(@kernels $kind $kind_args, $task, $step, $classify, $pack, $spawn, $advance, $observe);

        $(#[$meta])*
        #[derive(Debug)]
        pub struct $name<R: gymnasium_core::CubeClBackend> {
            core: $crate::classic_control::resident::ResidentCore<R>,
        }

        #[doc = concat!("[`", stringify!($name), "`] on CubeCL's WGPU runtime (feature `cubecl-wgpu`).")]
        #[cfg(feature = "cubecl-wgpu")]
        pub type $wgpu = $name<cubecl::wgpu::WgpuRuntime>;

        #[doc = concat!("[`", stringify!($name), "`] on CubeCL's CPU runtime (feature `cubecl-cpu`).")]
        #[cfg(feature = "cubecl-cpu")]
        pub type $cpu = $name<cubecl::cpu::CpuRuntime>;

        impl<R: gymnasium_core::CubeClBackend> $name<R> {
            /// Build `num_envs` lanes at the default parameters on the default device.
            ///
            /// # Errors
            ///
            /// Propagates the errors of [`Self::try_new_with_params_on`].
            pub fn try_new(num_envs: usize, seed: u64) -> gymnasium_core::GymnasiumResult<Self> {
                Self::try_new_with_params_on(
                    num_envs,
                    seed,
                    <<$task as $crate::device_tasks::DeviceTask>::Params as gymnasium_core::EnvParams>::defaults(),
                    R::Device::default(),
                )
            }

            /// Build `num_envs` lanes, every lane at `params`, on `device`. All lanes start
            /// done, so the first reset or step draws every lane's first episode.
            ///
            /// # Errors
            ///
            /// Returns a value error for a parameter outside its domain, zero lanes or a lane
            /// layout past the `u32` kernel-index limit, and a dependency error if CubeCL panics
            /// while acquiring the runtime or allocating the buffers.
            pub fn try_new_with_params_on(
                num_envs: usize,
                seed: u64,
                params: <$task as $crate::device_tasks::DeviceTask>::Params,
                device: R::Device,
            ) -> gymnasium_core::GymnasiumResult<Self> {
                $crate::classic_control::resident::family::try_new_with_params_on(
                    num_envs, seed, &params, device,
                )
            }

            /// Give every lane `params`, taking effect on the next launch.
            ///
            /// # Errors
            ///
            /// As the other resident rows' `set_params`: a parameter outside its domain, a
            /// terminally gated environment, or a provider failure during the upload.
            pub fn set_params(
                &mut self,
                params: <$task as $crate::device_tasks::DeviceTask>::Params,
            ) -> gymnasium_core::GymnasiumResult<()> {
                $crate::classic_control::resident::family::set_params(self, params)
            }

            /// Give lane `lane` its own parameters, leaving the others untouched.
            ///
            /// # Errors
            ///
            /// As [`Self::set_params`], and a value error for a lane out of range.
            pub fn set_lane_params(
                &mut self,
                lane: usize,
                params: <$task as $crate::device_tasks::DeviceTask>::Params,
            ) -> gymnasium_core::GymnasiumResult<()> {
                $crate::classic_control::resident::family::set_lane_params(self, lane, params)
            }

            /// Last known resident mutation disposition.
            #[must_use]
            pub fn disposition(&self) -> gymnasium_core::MutationDisposition {
                self.core.disposition()
            }

            /// Reset every lane on the device without a host read.
            ///
            /// # Errors
            ///
            /// As the other resident rows' `try_reset_device`.
            pub fn try_reset_device(&mut self) -> gymnasium_core::GymnasiumResult<()> {
                $crate::classic_control::resident::family::try_reset_device(self)
            }

            /// The lanes' state rows, read back to the host (`[num_envs][STATE_DIM]`), for
            /// inspection and parity checks.
            ///
            /// # Errors
            ///
            /// Returns a dependency error if the provider read fails.
            pub fn lane_states(&self) -> gymnasium_core::GymnasiumResult<Vec<Vec<f32>>> {
                let width = <$task as $crate::device_tasks::DeviceTask>::STATE_DIM;
                let values = $crate::classic_control::resident::family::state_values(
                    &self.core,
                    width,
                    concat!($label, " state read"),
                )?;
                Ok(values.chunks(width).map(<[f32]>::to_vec).collect())
            }

            /// Run one step without validation or flag readback.
            ///
            /// # Errors
            ///
            /// As the other resident rows' `step_device_unchecked`.
            ///
            /// # Safety
            ///
            /// The caller must prove what the other resident rows' `step_device_unchecked`
            /// requires: `action`'s handle comes from this environment's client, has the
            /// published `[num_envs, ..]` extent and dtype, holds only admissible values,
            /// aliases no environment allocation and stays alive until the step has run.
            pub unsafe fn step_device_unchecked(
                &mut self,
                action: gymnasium_core::CubeClBuffer<R>,
            ) -> gymnasium_core::GymnasiumResult<$crate::classic_control::resident::DeviceStep<R>> {
                // SAFETY: forwarded to this method's caller contract above.
                unsafe { $crate::classic_control::resident::family::step_device_unchecked(self, action) }
            }
        }

        $crate::device_tasks::resident::resident_task!(@family $kind $kind_args, $name, $task, $label, $step, $classify, $pack);
    };

    (@kernels discrete ($c:expr, $h:expr, $w:expr, $n:expr), $task:ty, $step:ident, $classify:ident, $pack:ident, $spawn:path, $advance:path, $observe:path) => {
        #[cube(launch)]
        #[allow(clippy::too_many_arguments, reason = "a CubeCL kernel binds each buffer as its own argument")]
        fn $step(
            in_state: &[f32],
            in_action: &[u32],
            seed: u32,
            counters: &mut [u32],
            params: &[f32],
            out_state: &mut [f32],
            out_terminated: &mut [u32],
            out_reward: &mut [f32],
        ) {
            let n = out_reward.len();
            if ABSOLUTE_POS < n {
                let lane = ABSOLUTE_POS;
                let width = WIDTH;
                let base = lane * width;
                let p = lane * (params.len() / n);
                let flag = $crate::device_tasks::resident::flag_slot(lane, n);
                if counters[flag] == 1u32 {
                    let episode = counters[lane * 2];
                    let key = seed ^ (u32::cast_from(lane) * 2_654_435_761u32) ^ (episode * 40_503u32);
                    $spawn(key, out_state, base);
                    out_terminated[lane] = 0u32;
                    out_reward[lane] = 0.0f32;
                    counters[flag] = 0u32;
                    counters[lane * 2] = episode + 1u32;
                    counters[lane * 2 + 1] = 0u32;
                } else {
                    for k in 0..width {
                        out_state[base + k] = in_state[base + k];
                    }
                    let reward = $advance(params, p, in_state, in_action[lane], out_state, base);
                    let steps = counters[lane * 2 + 1] + 1u32;
                    let cap = CAP;
                    let mut ended = 0u32;
                    if out_state[base] > 0.5f32 {
                        ended = 1u32;
                    }
                    if steps >= cap {
                        ended = 1u32;
                    }
                    out_terminated[lane] = ended;
                    out_reward[lane] = reward;
                    counters[flag] = ended;
                    counters[lane * 2 + 1] = steps;
                }
            }
        }

        $crate::device_tasks::resident::resident_task!(@outputs $task, $classify, $pack, $observe);
    };

    (@kernels continuous ($act:expr, $low:expr, $high:expr), $task:ty, $step:ident, $classify:ident, $pack:ident, $spawn:path, $advance:path, $observe:path) => {
        #[cube(launch)]
        #[allow(clippy::too_many_arguments, reason = "a CubeCL kernel binds each buffer as its own argument")]
        fn $step(
            in_state: &[f32],
            in_action: &[f32],
            seed: u32,
            counters: &mut [u32],
            params: &[f32],
            out_state: &mut [f32],
            out_terminated: &mut [u32],
            out_reward: &mut [f32],
        ) {
            let n = out_reward.len();
            if ABSOLUTE_POS < n {
                let lane = ABSOLUTE_POS;
                let width = WIDTH;
                let base = lane * width;
                let p = lane * (params.len() / n);
                let flag = $crate::device_tasks::resident::flag_slot(lane, n);
                if counters[flag] == 1u32 {
                    let episode = counters[lane * 2];
                    let key = seed ^ (u32::cast_from(lane) * 2_654_435_761u32) ^ (episode * 40_503u32);
                    $spawn(key, out_state, base);
                    out_terminated[lane] = 0u32;
                    out_reward[lane] = 0.0f32;
                    counters[flag] = 0u32;
                    counters[lane * 2] = episode + 1u32;
                    counters[lane * 2 + 1] = 0u32;
                } else {
                    for k in 0..width {
                        out_state[base + k] = in_state[base + k];
                    }
                    let reward = $advance(params, p, in_state, in_action, lane * $act, out_state, base);
                    let steps = counters[lane * 2 + 1] + 1u32;
                    let cap = CAP;
                    let mut ended = 0u32;
                    if out_state[base] > 0.5f32 {
                        ended = 1u32;
                    }
                    if steps >= cap {
                        ended = 1u32;
                    }
                    out_terminated[lane] = ended;
                    out_reward[lane] = reward;
                    counters[flag] = ended;
                    counters[lane * 2 + 1] = steps;
                }
            }
        }

        $crate::device_tasks::resident::resident_task!(@outputs $task, $classify, $pack, $observe);
    };

    (@outputs $task:ty, $classify:ident, $pack:ident, $observe:path) => {
        /// Split each lane's end flag into `terminated` (the row's terminal slot) and
        /// `truncated` (the episode limit; set with `terminated` when a terminal step is also
        /// the cap, as the host time limit does), and write its observation.
        #[cube(launch)]
        #[allow(clippy::too_many_arguments, reason = "a CubeCL kernel binds each buffer as its own argument")]
        fn $classify(
            state: &[f32],
            done: &[u32],
            counters: &[u32],
            out_terminated: &mut [u32],
            out_truncated: &mut [u32],
            out_obs: &mut [f32],
        ) {
            let n = done.len();
            if ABSOLUTE_POS < n {
                let lane = ABSOLUTE_POS;
                let base = lane * WIDTH;
                let mut terminated = 0u32;
                let mut truncated = 0u32;
                if done[lane] == 1u32 {
                    if state[base] > 0.5f32 {
                        terminated = 1u32;
                    }
                    if state[base] <= 0.5f32 || counters[lane * 2 + 1] >= CAP {
                        truncated = 1u32;
                    }
                }
                out_terminated[lane] = terminated;
                out_truncated[lane] = truncated;
                let len = OBS;
                $observe(state, base, out_obs, lane * len);
            }
        }

        /// Write every lane's observation.
        #[cube(launch)]
        fn $pack(state: &[f32], out: &mut [f32]) {
            let width = WIDTH;
            let n = state.len() / width;
            if ABSOLUTE_POS < n {
                let lane = ABSOLUTE_POS;
                let len = OBS;
                $observe(state, lane * width, out, lane * len);
            }
        }
    };

    (@family discrete ($c:expr, $h:expr, $w:expr, $n:expr), $name:ident, $task:ty, $label:literal, $step:ident, $classify:ident, $pack:ident) => {
        impl<R: gymnasium_core::CubeClBackend> $crate::classic_control::resident::ResidentPixelEnv<R> for $name<R> {
            const N_ACTIONS: usize = $n;
            const RENDER_C: usize = $c;
            const RENDER_H: usize = $h;
            const RENDER_W: usize = $w;

            fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> gymnasium_core::GymnasiumResult<Self> {
                Self::try_new_with_params_on(
                    num_envs,
                    seed,
                    <<$task as $crate::device_tasks::DeviceTask>::Params as gymnasium_core::EnvParams>::defaults(),
                    device,
                )
            }

            fn num_envs(&self) -> usize {
                self.core.num_envs
            }

            fn device(&self) -> &R::Device {
                self.core.device()
            }

            fn reset_env(&mut self) {
                let _ = self.try_reset_device();
            }

            fn try_reset_env(&mut self) -> gymnasium_core::GymnasiumResult<()> {
                self.try_reset_device()
            }

            fn render_packed_buffer(&self) -> gymnasium_core::GymnasiumResult<gymnasium_core::CubeClBuffer<R>> {
                $crate::classic_control::resident::family::observation_lease(self)
            }

            fn step_device(
                &mut self,
                action: gymnasium_core::CubeClBuffer<R>,
            ) -> gymnasium_core::GymnasiumResult<$crate::classic_control::resident::DeviceStep<R>> {
                $crate::classic_control::resident::family::step_device(self, action)
            }

            async fn step_device_async(
                &mut self,
                action: gymnasium_core::CubeClBuffer<R>,
            ) -> gymnasium_core::GymnasiumResult<$crate::classic_control::resident::DeviceStep<R>> {
                $crate::classic_control::resident::family::step_device_async(self, action).await
            }
        }

        $crate::device_tasks::resident::resident_task!(
            @core $name, $task, $label, $step, $classify, $pack,
            $crate::classic_control::resident::ActionValidationSpec::Discrete { n_actions: $n },
            &[$c, $h, $w]
        );
    };

    (@family continuous ($act:expr, $low:expr, $high:expr), $name:ident, $task:ty, $label:literal, $step:ident, $classify:ident, $pack:ident) => {
        impl<R: gymnasium_core::CubeClBackend> $crate::classic_control::resident::ResidentContinuousEnv<R> for $name<R> {
            const OBS_DIM: usize = <$task as $crate::device_tasks::DeviceTask>::OBSERVATION_LEN;
            const ACT_DIM: usize = $act;
            const ACTION_LOW: f32 = -1.0;
            const ACTION_HIGH: f32 = 1.0;
            const ACTION_LOW_PER_DIM: &'static [f32] = &$low;
            const ACTION_HIGH_PER_DIM: &'static [f32] = &$high;
            const MAX_EPISODE_STEPS: usize =
                <$task as $crate::device_tasks::DeviceTask>::MAX_EPISODE_STEPS as usize;

            fn try_new_on(num_envs: usize, seed: u64, device: R::Device) -> gymnasium_core::GymnasiumResult<Self> {
                Self::try_new_with_params_on(
                    num_envs,
                    seed,
                    <<$task as $crate::device_tasks::DeviceTask>::Params as gymnasium_core::EnvParams>::defaults(),
                    device,
                )
            }

            fn num_envs(&self) -> usize {
                self.core.num_envs
            }

            fn device(&self) -> &R::Device {
                self.core.device()
            }

            fn reset(&mut self) {
                let _ = self.try_reset_device();
            }

            fn try_reset(&mut self) -> gymnasium_core::GymnasiumResult<()> {
                self.try_reset_device()
            }

            fn obs_packed_buffer(&self) -> gymnasium_core::GymnasiumResult<gymnasium_core::CubeClBuffer<R>> {
                $crate::classic_control::resident::family::observation_lease(self)
            }

            fn step_device(
                &mut self,
                action: gymnasium_core::CubeClBuffer<R>,
            ) -> gymnasium_core::GymnasiumResult<$crate::classic_control::resident::DeviceStep<R>> {
                $crate::classic_control::resident::family::step_device(self, action)
            }

            async fn step_device_async(
                &mut self,
                action: gymnasium_core::CubeClBuffer<R>,
            ) -> gymnasium_core::GymnasiumResult<$crate::classic_control::resident::DeviceStep<R>> {
                $crate::classic_control::resident::family::step_device_async(self, action).await
            }
        }

        $crate::device_tasks::resident::resident_task!(
            @core $name, $task, $label, $step, $classify, $pack,
            $crate::classic_control::resident::family::continuous_action($act, &$low, &$high),
            &[<$task as $crate::device_tasks::DeviceTask>::OBSERVATION_LEN]
        );
    };

    (@core $name:ident, $task:ty, $label:literal, $step:ident, $classify:ident, $pack:ident, $action:expr, $row:expr) => {
        impl<R: gymnasium_core::CubeClBackend> $crate::classic_control::resident::family::ResidentFamily for $name<R> {
            type Runtime = R;
            type Params = <$task as $crate::device_tasks::DeviceTask>::Params;
            const STATE_DIM: usize = <$task as $crate::device_tasks::DeviceTask>::STATE_DIM;
            const COUNTER_SLOTS: usize = 2;
            const ACTION: $crate::classic_control::resident::ActionValidationSpec = $action;
            const OUTPUT_EXTENTS: &'static [(usize, &'static str)] = &[(
                <$task as $crate::device_tasks::DeviceTask>::OBSERVATION_LEN,
                concat!($label, " observation"),
            )];
            const STEP: $crate::classic_control::resident::family::StepKernel = $step::launch;
            const BOUNDARY: $crate::classic_control::resident::family::Boundary =
                $crate::classic_control::resident::family::Boundary::Classified {
                    label: concat!($label, " boundary classification and observation"),
                    kernel: $crate::classic_control::resident::family::Classifier::WithoutParams($classify::launch),
                };
            const OBSERVATION: $crate::classic_control::resident::family::OutputPass =
                $crate::classic_control::resident::family::OutputPass {
                    label: concat!($label, " observation pack"),
                    row: $row,
                    launch: $crate::classic_control::resident::family::OutputLaunch::Pack {
                        kernel: $pack::launch,
                        units_per_lane: 1,
                    },
                };
            const RESET_LABEL: &'static str = concat!($label, " reset allocation and launch");
            const UNCHECKED_STEP_LABEL: &'static str = concat!($label, " unchecked resident step launch");
            #[cfg(test)]
            const POST_COMMIT_LABEL: &'static str = concat!($label, " post-commit output boundary");

            fn from_core(core: $crate::classic_control::resident::ResidentCore<R>) -> Self {
                Self { core }
            }

            fn core(&self) -> &$crate::classic_control::resident::ResidentCore<R> {
                &self.core
            }

            fn core_mut(&mut self) -> &mut $crate::classic_control::resident::ResidentCore<R> {
                &mut self.core
            }
        }
    };
}
pub(crate) use resident_task;
