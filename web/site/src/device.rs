//! The resident simulator: each catalog row's resident (CubeCL) twin, run by CubeCL's WGPU runtime
//! on one of the page's WebGPU adapters. Browser builds only.
//!
//! CubeCL's native CPU runtime JIT-compiles its kernels through MLIR/LLVM, which cannot run inside
//! a browser. The page's "CubeCL CPU" therefore runs the same WGSL kernels on the browser's
//! fallback WebGPU adapter, which executes them on CPU threads (SwiftShader in Chromium), and
//! "CubeCL GPU" on the adapter the browser prefers for performance. Both are the resident
//! environments of `gymnasium_envs`; nothing here reimplements a kernel.
//!
//! A step checks the lanes' host actions against the row's action domain, uploads them as a
//! fresh buffer and launches the row's `step_device_unchecked`, then reads every lane's state and
//! the transition signals back in one batched read: one device round trip per step. The checked
//! [`step_device_async`](gymnasium::envs::ResidentDiscreteEnv::step_device_async) would validate
//! the same values on the device and read the verdict back first, a second round trip for a
//! proof the host already holds. Nothing here blocks: a synchronous device read would abort the
//! page.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::{Arc, Mutex, PoisonError};

use cubecl::wgpu::{RuntimeOptions, WgpuDevice, WgpuRuntime, WgpuSetup, init_device};
use cubecl_runtime::runtime::Runtime;
use gymnasium::envs::classic_control::acrobot_params::AcrobotParams;
use gymnasium::envs::classic_control::cart_pole_params::CartPoleParams;
use gymnasium::envs::classic_control::flappy_params::FlappyParams;
use gymnasium::envs::classic_control::mountain_car_params::MountainCarParams;
use gymnasium::envs::classic_control::pendulum_params::PendulumParams;
use gymnasium::envs::classic_control::point_mass_params::PointMassParams;
use gymnasium::envs::{
    ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, WgpuResidentAcrobot,
    WgpuResidentCartPole, WgpuResidentFlappy, WgpuResidentMountainCar, WgpuResidentPendulum,
    WgpuResidentPointMass,
};
use gymnasium::{CubeClWgpuBuffer, DeviceDType, EnvParams, GymnasiumError, GymnasiumResult};
use wasm_bindgen::prelude::*;

// wgpu's browser backend forwards only the power preference to `navigator.gpu.requestAdapter`
// (`force_fallback_adapter` is dropped). The next request is
// therefore steered here: forced to the fallback adapter when asked, and its answer's fallback
// flag and name recorded, so `software_adapter`'s test (the page's too) catches a software answer
// to a high-performance request. wasm-bindgen calls the method on the `GPU`
// object itself, so an own property shadows the prototype's for exactly that call.
#[wasm_bindgen(inline_js = r#"
export function steer_next_adapter_request(fallback) {
  const gpu = globalThis.navigator && globalThis.navigator.gpu;
  const seen = { label: "", fallback: false };
  if (!gpu) return seen;
  const request = gpu.requestAdapter;
  gpu.requestAdapter = function (options) {
    delete gpu.requestAdapter;
    const steered = Object.assign({}, options, fallback ? { forceFallbackAdapter: true } : {});
    return request.call(gpu, steered).then((adapter) => {
      const info = (adapter && adapter.info) || {};
      seen.label = [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ");
      seen.fallback = Boolean(adapter && (info.isFallbackAdapter ?? adapter.isFallbackAdapter));
      return adapter;
    });
  };
  return seen;
}
export function release_adapter_request() {
  const gpu = globalThis.navigator && globalThis.navigator.gpu;
  if (gpu && Object.prototype.hasOwnProperty.call(gpu, "requestAdapter")) delete gpu.requestAdapter;
}
export function seen_adapter_label(seen) {
  return seen.label;
}
export function seen_adapter_fallback(seen) {
  return seen.fallback;
}
"#)]
extern "C" {
    fn steer_next_adapter_request(fallback: bool) -> JsValue;
    fn release_adapter_request();
    fn seen_adapter_label(seen: &JsValue) -> String;
    fn seen_adapter_fallback(seen: &JsValue) -> bool;
}

/// Which WebGPU adapter runs the CubeCL kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Adapter {
    /// The adapter the browser prefers for performance, normally a GPU.
    Gpu,
    /// The browser's fallback adapter, a software implementation running on CPU threads.
    Cpu,
}

impl Adapter {
    const fn index(self) -> usize {
        match self {
            Self::Gpu => 0,
            Self::Cpu => 1,
        }
    }

    const fn describe(self) -> &'static str {
        match self {
            Self::Gpu => "high-performance",
            Self::Cpu => "fallback (CPU)",
        }
    }
}

/// One registered WebGPU device, shared by every resident batch built on its adapter.
pub(crate) struct Connection {
    pub device: WgpuDevice,
    /// The adapter's self-description; browsers may leave it empty.
    pub label: String,
    /// The first uncaptured device error or device loss, after which the device is unusable.
    failure: Arc<Mutex<Option<String>>>,
}

impl Connection {
    pub(crate) fn failure(&self) -> Option<String> {
        self.failure
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

thread_local! {
    /// One connection per adapter kind, made on first use and kept for the page's lifetime.
    static CONNECTIONS: RefCell<[Option<Rc<Connection>>; 2]> = const { RefCell::new([None, None]) };
}

fn record_failure(slot: &Mutex<Option<String>>, message: String) {
    let mut failure = slot.lock().unwrap_or_else(PoisonError::into_inner);
    if failure.is_none() {
        *failure = Some(message);
    }
}

/// One steered browser request for `adapter`, with the record of what the browser answered.
async fn request_adapter(
    instance: &wgpu::Instance,
    adapter: Adapter,
) -> (Result<wgpu::Adapter, wgpu::RequestAdapterError>, JsValue) {
    // The browser request is made inside `request_adapter`, before its future is first polled,
    // so the steering covers that request and no other.
    let seen = steer_next_adapter_request(adapter == Adapter::Cpu);
    let pending = instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: match adapter {
            Adapter::Gpu => wgpu::PowerPreference::HighPerformance,
            Adapter::Cpu => wgpu::PowerPreference::LowPower,
        },
        force_fallback_adapter: adapter == Adapter::Cpu,
        compatible_surface: None,
        apply_limit_buckets: false,
    });
    release_adapter_request();
    (pending.await, seen)
}

/// The connection for `adapter`, requesting the adapter and its device on first use, and again
/// once the cached device has failed (lost, or hit an uncaptured error). Every failure is an
/// error, never a panic: CubeCL's own adapter selection panics when none exists.
pub(crate) async fn connect(adapter: Adapter) -> Result<Rc<Connection>, String> {
    let healthy = |connection: &Connection| connection.failure().is_none();
    if let Some(connection) = CONNECTIONS.with(|slots| slots.borrow()[adapter.index()].clone())
        && healthy(&connection)
    {
        return Ok(connection);
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::BROWSER_WEBGPU,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    // Chromium can answer a request made while its GPU process is still starting with no adapter,
    // so a miss is asked again once before it is reported.
    let (mut found, mut seen) = request_adapter(&instance, adapter).await;
    if found.is_err() {
        (found, seen) = request_adapter(&instance, adapter).await;
    }
    let found = found.map_err(|error| {
        format!(
            "this browser offers no {} WebGPU adapter ({error})",
            adapter.describe()
        )
    })?;
    let software = crate::software_adapter::is_software_adapter(
        &seen_adapter_label(&seen),
        seen_adapter_fallback(&seen),
    );
    if adapter == Adapter::Gpu && software {
        return Err(
            "the browser's high-performance WebGPU adapter is its software fallback; \
                    choose CubeCL CPU"
                .to_owned(),
        );
    }
    let label = found.get_info().name;
    // CubeCL's WGSL backend requests the adapter's features (less mapped primary buffers) and
    // limits; this mirrors it, without the passthrough-shader token WGSL does not need.
    let (device, queue) = found
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("gymnasium_rs demo"),
            required_features: found
                .features()
                .difference(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS),
            required_limits: found.limits(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::MemoryUsage,
            trace: wgpu::Trace::Off,
        })
        .await
        .map_err(|error| {
            format!(
                "the {} adapter refused a device: {error}",
                adapter.describe()
            )
        })?;
    let failure = Arc::new(Mutex::new(None));
    let uncaptured = failure.clone();
    device.on_uncaptured_error(Arc::new(move |error| {
        record_failure(&uncaptured, format!("WebGPU device error: {error}"));
    }));
    let lost = failure.clone();
    device.set_device_lost_callback(move |reason, message| {
        record_failure(&lost, format!("WebGPU device lost ({reason:?}): {message}"));
    });
    let device = init_device(
        WgpuSetup {
            instance,
            adapter: found,
            device,
            queue,
            backend: wgpu::Backend::BrowserWebGpu,
        },
        RuntimeOptions::default(),
    );
    let connection = Rc::new(Connection {
        device,
        label,
        failure,
    });
    // A healthy connection made concurrently for the same adapter wins; this one's device stays
    // unused. A failed one is replaced.
    Ok(CONNECTIONS.with(|slots| {
        let slot = &mut slots.borrow_mut()[adapter.index()];
        match slot {
            Some(existing) if healthy(existing) => existing.clone(),
            _ => slot.insert(connection).clone(),
        }
    }))
}

/// One step's host copy: every lane's state row, then its transition signals.
pub(crate) struct Readback {
    pub observations: Vec<f32>,
    pub rewards: Vec<f32>,
    pub terminated: Vec<bool>,
    pub truncated: Vec<bool>,
    /// The step reset the lane instead of stepping it: the resident environments reset an ended
    /// lane on the step after its end (`NextStep`), ignoring its action.
    pub reset: Vec<bool>,
}

/// One catalog row's resident twin.
pub(crate) enum ResidentBatch {
    CartPole(WgpuResidentCartPole),
    MountainCar(WgpuResidentMountainCar),
    Acrobot(WgpuResidentAcrobot),
    Flappy(WgpuResidentFlappy),
    Pendulum(WgpuResidentPendulum),
    PointMass(WgpuResidentPointMass),
}

/// Expand `$body` once per variant with `$env` bound to the resident environment and `$params`
/// to its parameter type.
macro_rules! each {
    ($batch:expr, $env:ident, $params:ident => $body:expr) => {
        match $batch {
            ResidentBatch::CartPole($env) => {
                type $params = CartPoleParams;
                $body
            }
            ResidentBatch::MountainCar($env) => {
                type $params = MountainCarParams;
                $body
            }
            ResidentBatch::Acrobot($env) => {
                type $params = AcrobotParams;
                $body
            }
            ResidentBatch::Flappy($env) => {
                type $params = FlappyParams;
                $body
            }
            ResidentBatch::Pendulum($env) => {
                type $params = PendulumParams;
                $body
            }
            ResidentBatch::PointMass($env) => {
                type $params = PointMassParams;
                $body
            }
        }
    };
}

impl ResidentBatch {
    /// Build `lanes` lanes of the row `short_name` (a page short name) on `device` at the schema
    /// defaults, seeded with `seed`, and reset them.
    pub(crate) fn new(
        short_name: &str,
        lanes: usize,
        seed: u64,
        device: &WgpuDevice,
    ) -> GymnasiumResult<Self> {
        let device = device.clone();
        let mut batch = match short_name {
            "cartpole" => Self::CartPole(WgpuResidentCartPole::try_new_on(lanes, seed, device)?),
            "mountaincar" => {
                Self::MountainCar(WgpuResidentMountainCar::try_new_on(lanes, seed, device)?)
            }
            "acrobot" => Self::Acrobot(WgpuResidentAcrobot::try_new_on(lanes, seed, device)?),
            "flappy" => Self::Flappy(WgpuResidentFlappy::try_new_on(lanes, seed, device)?),
            "pendulum" => Self::Pendulum(WgpuResidentPendulum::try_new_on(lanes, seed, device)?),
            "pointmass" => Self::PointMass(WgpuResidentPointMass::try_new_on(lanes, seed, device)?),
            other => {
                return Err(GymnasiumError::ValueError(format!(
                    "no resident twin for {other:?}"
                )));
            }
        };
        // Every lane starts ended; this draws their first episodes' starts.
        batch.reset()?;
        Ok(batch)
    }

    /// Values in one lane's state row: the observation, or for Flappy its pixel frame.
    pub(crate) fn row_width(&self) -> usize {
        match self {
            Self::CartPole(_) => <WgpuResidentCartPole as ResidentDiscreteEnv>::OBS_DIM,
            Self::MountainCar(_) => <WgpuResidentMountainCar as ResidentDiscreteEnv>::OBS_DIM,
            Self::Acrobot(_) => <WgpuResidentAcrobot as ResidentDiscreteEnv>::OBS_DIM,
            Self::Flappy(_) => {
                <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_C
                    * <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_H
                    * <WgpuResidentFlappy as ResidentPixelEnv>::RENDER_W
            }
            Self::Pendulum(_) => <WgpuResidentPendulum as ResidentContinuousEnv>::OBS_DIM,
            Self::PointMass(_) => <WgpuResidentPointMass as ResidentContinuousEnv>::OBS_DIM,
        }
    }

    /// Reset every lane on the device. The draw replays the construction's first-episode starts
    /// (keyed by seed, lane and episode), under each lane's current parameters.
    pub(crate) fn reset(&mut self) -> GymnasiumResult<()> {
        each!(self, env, _P => env.try_reset_device())
    }

    /// Install each `(lane, values)` pair, values in schema order, with one upload. Every pair is
    /// checked first, so a refusal changes no lane.
    pub(crate) fn set_lanes_params(
        &mut self,
        updates: &[(usize, Vec<f64>)],
    ) -> GymnasiumResult<()> {
        each!(self, env, P => {
            let typed = updates
                .iter()
                .map(|(lane, values)| Ok((*lane, P::from_values_checked(values)?)))
                .collect::<GymnasiumResult<Vec<_>>>()?;
            env.set_lanes_params(&typed)
        })
    }

    fn device(&self) -> &WgpuDevice {
        each!(self, env, _P => env.device())
    }

    /// A fresh lease over every lane's current state row.
    fn state_lease(&self) -> GymnasiumResult<CubeClWgpuBuffer> {
        match self {
            Self::CartPole(env) => ResidentDiscreteEnv::obs_packed_buffer(env),
            Self::MountainCar(env) => ResidentDiscreteEnv::obs_packed_buffer(env),
            Self::Acrobot(env) => ResidentDiscreteEnv::obs_packed_buffer(env),
            Self::Flappy(env) => ResidentPixelEnv::render_packed_buffer(env),
            Self::Pendulum(env) => ResidentContinuousEnv::obs_packed_buffer(env),
            Self::PointMass(env) => ResidentContinuousEnv::obs_packed_buffer(env),
        }
    }

    /// Read every lane's state row back.
    pub(crate) async fn observe(&self) -> GymnasiumResult<Vec<f32>> {
        let state = self.state_lease()?;
        let mut bytes = read(self.device(), vec![state.clone_handle()]).await?;
        Ok(f32s(&bytes.remove(0)))
    }

    /// Step every lane with `actions`: discrete indices for a discrete row, else `[lanes, dims]`
    /// lane-major values inside the action bounds. A wrong length or an out-of-domain value is
    /// refused before any device work, so callers clip first.
    #[expect(
        unsafe_code,
        reason = "each arm discharges its row's unchecked-step contract below"
    )]
    pub(crate) async fn step(&mut self, actions: &[f32]) -> GymnasiumResult<Readback> {
        // Each arm discharges its row's `step_device_unchecked` contract: the action lease is a
        // fresh allocation (nothing else retains it, so it aliases no environment buffer) made by
        // the environment's own device client, and `discrete_action`/`continuous_action` checked
        // its exact length and every value against the row's domain. `retained` keeps it alive
        // until the read below has submitted the step.
        macro_rules! unchecked {
            ($env:expr, $action:expr) => {{
                let action = $action;
                let retained = action.clone_handle();
                // SAFETY: the contract is discharged as described above.
                (unsafe { $env.step_device_unchecked(action) }?, retained)
            }};
        }
        let (step, _retained) = match self {
            Self::CartPole(env) => unchecked!(
                env,
                discrete_action(
                    actions,
                    ResidentDiscreteEnv::num_envs(&*env),
                    <WgpuResidentCartPole as ResidentDiscreteEnv>::N_ACTIONS,
                    ResidentDiscreteEnv::device(&*env),
                )?
            ),
            Self::MountainCar(env) => unchecked!(
                env,
                discrete_action(
                    actions,
                    ResidentDiscreteEnv::num_envs(&*env),
                    <WgpuResidentMountainCar as ResidentDiscreteEnv>::N_ACTIONS,
                    ResidentDiscreteEnv::device(&*env),
                )?
            ),
            Self::Acrobot(env) => unchecked!(
                env,
                discrete_action(
                    actions,
                    ResidentDiscreteEnv::num_envs(&*env),
                    <WgpuResidentAcrobot as ResidentDiscreteEnv>::N_ACTIONS,
                    ResidentDiscreteEnv::device(&*env),
                )?
            ),
            Self::Flappy(env) => unchecked!(
                env,
                discrete_action(
                    actions,
                    ResidentPixelEnv::num_envs(&*env),
                    <WgpuResidentFlappy as ResidentPixelEnv>::N_ACTIONS,
                    ResidentPixelEnv::device(&*env),
                )?
            ),
            Self::Pendulum(env) => unchecked!(env, continuous_action(actions, &*env)?),
            Self::PointMass(env) => unchecked!(env, continuous_action(actions, &*env)?),
        };
        let handles = vec![
            self.state_lease()?.clone_handle(),
            step.reward_buffer()?.clone_handle(),
            step.terminated_buffer()?.clone_handle(),
            step.truncated_buffer()?.clone_handle(),
            step.first_buffer()?.clone_handle(),
        ];
        let bytes = read(self.device(), handles).await?;
        let flags = |index: usize| -> Vec<bool> {
            bytes[index]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| *word != [0; 4])
                .collect()
        };
        Ok(Readback {
            observations: f32s(&bytes[0]),
            rewards: f32s(&bytes[1]),
            terminated: flags(2),
            truncated: flags(3),
            reset: flags(4),
        })
    }
}

/// Read `handles` back in one provider round trip.
async fn read(
    device: &WgpuDevice,
    handles: Vec<cubecl::server::Handle>,
) -> GymnasiumResult<Vec<Vec<u8>>> {
    let client = WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(device);
    let bytes = client.read_async(handles).await.map_err(|error| {
        GymnasiumError::EnvLifecycleError(format!("CubeCL readback failed: {error:?}"))
    })?;
    Ok(bytes
        .into_iter()
        .map(|bytes| {
            bytes
                .try_into_vec::<u8>()
                .unwrap_or_else(|bytes| bytes.to_vec())
        })
        .collect())
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// The `[lanes]` `u32` lease of a discrete action row, refused unless it holds exactly `lanes`
/// integers in `0..n_actions`.
fn discrete_action(
    actions: &[f32],
    lanes: usize,
    n_actions: usize,
    device: &WgpuDevice,
) -> GymnasiumResult<CubeClWgpuBuffer> {
    if actions.len() != lanes {
        return Err(GymnasiumError::ValueError(format!(
            "a resident action row must hold {lanes} actions, got {}",
            actions.len()
        )));
    }
    let mut bytes = Vec::with_capacity(lanes * 4);
    for &value in actions {
        if !(value >= 0.0 && value.fract() == 0.0 && (value as usize) < n_actions) {
            return Err(GymnasiumError::ValueError(format!(
                "discrete action must be an integer in 0..{n_actions}, got {value}"
            )));
        }
        bytes.extend_from_slice(&(value as u32).to_le_bytes());
    }
    lease(&bytes, vec![lanes], DeviceDType::U32, device)
}

/// The `[lanes, E::ACT_DIM]` `f32` lease of a box action row, refused unless it holds exactly
/// that many finite values, each inside its dimension's inclusive resident bounds.
fn continuous_action<E: ResidentContinuousEnv>(
    actions: &[f32],
    env: &E,
) -> GymnasiumResult<CubeClWgpuBuffer> {
    let lanes = ResidentContinuousEnv::num_envs(env);
    if actions.len() != lanes * E::ACT_DIM {
        return Err(GymnasiumError::ValueError(format!(
            "a resident action row must hold {lanes} x {} values, got {}",
            E::ACT_DIM,
            actions.len()
        )));
    }
    let bounds = E::ACTION_LOW_PER_DIM
        .iter()
        .zip(E::ACTION_HIGH_PER_DIM)
        .cycle();
    let mut bytes = Vec::with_capacity(actions.len() * 4);
    for (&value, (low, high)) in actions.iter().zip(bounds) {
        if !(value.is_finite() && *low <= value && value <= *high) {
            return Err(GymnasiumError::ValueError(format!(
                "box action must be finite and in [{low}, {high}], got {value}"
            )));
        }
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    lease(
        &bytes,
        vec![lanes, E::ACT_DIM],
        DeviceDType::F32,
        ResidentContinuousEnv::device(env),
    )
}

/// Upload `bytes` as a typed lease on `device`.
#[expect(
    unsafe_code,
    reason = "the lease constructor's provider-origin contract is discharged below"
)]
fn lease(
    bytes: &[u8],
    shape: Vec<usize>,
    dtype: DeviceDType,
    device: &WgpuDevice,
) -> GymnasiumResult<CubeClWgpuBuffer> {
    let handle = WgpuRuntime::<cubecl::wgpu::AutoCompiler>::client(device).create_from_slice(bytes);
    // SAFETY: `handle` was allocated just above by the CubeCL WGPU runtime's client for
    // `device`, the selector the lease records. The constructor checks the byte extent.
    unsafe { CubeClWgpuBuffer::try_from_handle(handle, shape, dtype, device.clone()) }
}
