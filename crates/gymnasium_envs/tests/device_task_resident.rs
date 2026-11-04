//! The resident device-task rows against their host twins, on every enabled CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/device_tasks.rs`; this target mounts it once
//! per enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    type Rt = cubecl::cpu::CpuRuntime;
    #[path = "device_tasks.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    type Rt = cubecl::wgpu::WgpuRuntime;
    #[path = "device_tasks.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
