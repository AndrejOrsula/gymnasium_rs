//! `WgpuResidentPendulum` end-to-end (feature `cubecl-wgpu`): the CONTINUOUS resident env steps, on every enabled CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/pendulum.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    type Rt = cubecl::cpu::CpuRuntime;
    #[path = "pendulum.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    type Rt = cubecl::wgpu::WgpuRuntime;
    #[path = "pendulum.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
