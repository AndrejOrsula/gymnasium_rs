//! mountain_car resident suite, mounted once per enabled runtime.
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    type Rt = cubecl::cpu::CpuRuntime;
    #[path = "mountain_car.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    type Rt = cubecl::wgpu::WgpuRuntime;
    #[path = "mountain_car.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
