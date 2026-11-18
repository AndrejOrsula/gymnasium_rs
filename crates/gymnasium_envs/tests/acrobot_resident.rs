//! acrobot resident suite, mounted once per enabled runtime.
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cpu::CpuRuntime;
    use cubecl::cpu;
    type Rt = CpuRuntime;
    #[path = "acrobot.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu;
    use wgpu::WgpuRuntime;
    type Rt = WgpuRuntime;
    #[path = "acrobot.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
