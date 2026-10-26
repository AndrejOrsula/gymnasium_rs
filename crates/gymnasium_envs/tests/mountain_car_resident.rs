//! mountain_car resident suite, mounted once per enabled runtime.
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cubecl::cpu::CpuRuntime;

    type Rt = CpuRuntime;
    #[path = "mountain_car.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu::WgpuRuntime;

    type Rt = WgpuRuntime;
    #[path = "mountain_car.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
