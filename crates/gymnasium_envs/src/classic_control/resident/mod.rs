//! Shared surface for the device-resident "wedge" environments (features `cubecl-wgpu` and
//! `cubecl-cpu`): the
//! `ResidentPixelEnv`, `ResidentContinuousEnv` and `ResidentDiscreteEnv` traits the on-device envs
//! implement, the env-agnostic `DeviceStep` transition signals, and the private per-concern owners
//! the resident environments' kernels and constructors share.
//!
//! A resident env holds its whole state as device tensors and exposes an on-device observation
//! (a pixel render for `ResidentPixelEnv`, a packed state vector for `ResidentContinuousEnv`)
//! plus device-driven transitions (action lease in → reward/terminated/truncated/first leases
//! out). The checked `step_device` door synchronously reads reusable validation flags;
//! `step_device_async` awaits those flags without blocking the browser event loop. Both keep
//! the action payload on-device and validate before mutation. The unsafe `step_device_unchecked` doors
//! provide the no-validation/deferred-validation path for callers that can prove raw-handle and
//! value invariants. Generic trainers are written once over a trait and monomorphized per env:
//! pixel envs over `ResidentPixelEnv`
//! (`crate::classic_control::cart_pole_cubecl::ResidentCartPole`,
//! `crate::classic_control::flappy_cubecl::ResidentFlappy`),
//! continuous-action envs over `ResidentContinuousEnv`
//! (`crate::classic_control::pendulum_cubecl::ResidentPendulum`,
//! `crate::classic_control::mountain_car_continuous_cubecl::ResidentMountainCarContinuous`,
//! `crate::classic_control::point_mass_cubecl::ResidentPointMass`),
//! discrete-action state-observation envs over `ResidentDiscreteEnv`
//! (`crate::classic_control::cart_pole_cubecl::ResidentCartPole`,
//! `crate::classic_control::mountain_car_cubecl::ResidentMountainCar`,
//! `crate::classic_control::acrobot_cubecl::ResidentAcrobot`).
//!
//! Every resident family is generic over its CubeCL runtime `R` (a sealed
//! [`gymnasium_core::CubeClBackend`]): the same kernels run on WGPU (`Wgpu*` aliases, feature
//! `cubecl-wgpu`) and on CubeCL CPU (`Cpu*` aliases, feature `cubecl-cpu`), which JIT-compiles
//! them through MLIR/LLVM for host threads. The traits and [`DeviceStep`] take the runtime as a
//! parameter that defaults to WGPU when `cubecl-wgpu` is enabled; a build without it names the
//! runtime, so code written there keeps compiling when another crate enables `cubecl-wgpu`.
//!
//! The unchecked doors are inherent methods on the seven resident families on purpose: their
//! exact action domain, shape, and raw-handle provenance preconditions differ by environment.
//! The generic traits remain checked, so generic resident consumers cannot silently skip the
//! validation readback and no unsafe precondition is hidden behind trait dispatch.
//!
//! # Private seam map
//!
//! The resident area's cross-cutting concerns each have ONE private owner, generic over the CubeCL
//! runtime rather than published behind a runtime-service trait:
//!
//! - `runtime` — provider runtime acquisition (`runtime::runtime_client` is the one
//!   client-acquisition point; `runtime::stream_client` pins it to the stream an environment was
//!   built on), synchronous-panic containment, launch dimensioning, launch-extent/allocation
//!   preflight validation, the per-runtime launch shape, and `runtime::kernel_array`, the one
//!   checked raw-handle-to-kernel-argument conversion every production launch binds through.
//! - `lease` — typed device-lease minting (`runtime`-allocated handles → `CubeClBuffer<R>`)
//!   and host/device action validation, so invalid actions fail before resident mutation.
//! - `simulation` — the shared simulation policy: the resident state/autoreset buffer lifecycle
//!   (`ResidentCore`), the per-step buffer protocol (`StepBuffers`), and the in-kernel `hash_draw`
//!   reset/respawn PRNG.
//! - `host` — host summaries: the one checked device→host readback door (`read_device_values`,
//!   and `read_device_bytes_batch` for many handles in one provider read) behind rollout
//!   summaries and validation-flag reads.
//! - `family` — the resident lifecycle the seven resident types share, generic over the private
//!   `family::ResidentFamily` kernel description each type implements next to its kernels (lane
//!   layout, action domain, constructor preflight extents, the step kernel, the end-flag
//!   boundary or classification launch, the observation/render pass, and the published labels).
//!   It owns construction, the parameter setters, the all-lanes reset launch, the step launch,
//!   the output leases, the checked/unchecked step doors and the per-lane scene decode; its
//!   launches bind every kernel argument through `runtime::kernel_array`, so the family path
//!   holds no `unsafe` launch block. The public methods remain on the concrete types as one-line
//!   delegates, so no public trait gains a supertrait.
//! - Rendering stays a per-environment private kernel (e.g. CartPole's `render_pixels`, Flappy's
//!   `render_flappy`) named by the family's observation pass behind the public
//!   `ResidentPixelEnv::render_packed_buffer` lease door; there is no shared drawing policy
//!   because no two environments share one.
//!
//! `runtime`'s grid/extent helpers also serve `cart_pole_cubecl`'s host-state physics backends.

/// The failure-disposition witnesses, compiled once per enabled CubeCL runtime.
#[cfg(all(test, feature = "cubecl-cpu"))]
#[path = "."]
mod failure_disposition_cpu {
    use cpu::CpuRuntime;
    use cubecl::cpu;
    type Rt = CpuRuntime;
    #[path = "failure_disposition.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one witness set per enabled CubeCL runtime"
    )]
    mod witnesses;
}
#[cfg(all(test, feature = "cubecl-wgpu"))]
#[path = "."]
mod failure_disposition_wgpu {
    use cubecl::wgpu;
    type Rt = wgpu::WgpuRuntime;
    #[path = "failure_disposition.rs"]
    #[allow(
        clippy::duplicate_mod,
        reason = "one witness set per enabled CubeCL runtime"
    )]
    mod witnesses;
}

use gymnasium_core::{
    CubeClBuffer, DeviceDType, GymnasiumError, GymnasiumResult, VectorAutoResetMode,
};
#[cfg(test)]
pub(super) use host::provider_read_count;
use host::read_lease_f32;
pub(super) use host::{DeviceRead, read_device_bytes_batch, read_device_values};
pub(crate) use lease::{ActionValidationSpec, validate_host_discrete_action_rows};
pub(crate) use runtime::{
    catch_provider_panic, kernel_array, launch_dims, runtime_client, validate_launch_elements,
};
#[cfg(test)]
pub(crate) use simulation::ResidentFailureStage;
pub(crate) use simulation::{ResidentCore, autoreset_flag_index, check_resident_params, hash_draw};

/// Declares a public resident trait or struct generic over its CubeCL runtime `R`. With
/// `cubecl-wgpu` enabled, `R` defaults to WGPU (the only resident runtime before CubeCL CPU), so
/// the existing spellings `ResidentPixelEnv`, `DeviceStep` and so on keep their meaning. A build
/// without `cubecl-wgpu` has no default: code written there names its runtime and therefore keeps
/// compiling when another crate in the graph enables `cubecl-wgpu`.
macro_rules! runtime_generic {
    ($(#[$meta:meta])* pub trait $name:ident $body:tt) => {
        #[cfg(feature = "cubecl-wgpu")]
        $(#[$meta])*
        pub trait $name<R: ::gymnasium_core::CubeClBackend = cubecl::wgpu::WgpuRuntime> $body
        #[cfg(not(feature = "cubecl-wgpu"))]
        $(#[$meta])*
        pub trait $name<R: ::gymnasium_core::CubeClBackend> $body
    };
    ($(#[$meta:meta])* pub struct $name:ident $body:tt) => {
        #[cfg(feature = "cubecl-wgpu")]
        $(#[$meta])*
        pub struct $name<R: ::gymnasium_core::CubeClBackend = cubecl::wgpu::WgpuRuntime> $body
        #[cfg(not(feature = "cubecl-wgpu"))]
        $(#[$meta])*
        pub struct $name<R: ::gymnasium_core::CubeClBackend> $body
    };
}

mod continuous;
mod device_step;
mod discrete;
pub(crate) mod family;
mod host;
mod lease;
mod pixel;
mod runtime;
mod scene;
mod simulation;

pub use continuous::ResidentContinuousEnv;
pub use device_step::DeviceStep;
pub use discrete::ResidentDiscreteEnv;
pub use pixel::ResidentPixelEnv;
pub use scene::ResidentSceneEnv;
