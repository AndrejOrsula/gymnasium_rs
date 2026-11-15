//! `ResidentMountainCarContinuous` end-to-end: the second continuous resident env, on every enabled CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/mountain_car_continuous.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cubecl::cpu::CpuRuntime;
    type Rt = CpuRuntime;
    #[path = "mountain_car_continuous.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu::WgpuRuntime;
    type Rt = WgpuRuntime;
    #[path = "mountain_car_continuous.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
