//! The `ResidentCartPole` multi-step wedge API end-to-end (`reset` + `step_k`), on every enabled CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/cart_pole.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cpu::CpuRuntime;
    use cubecl::cpu;
    type Rt = CpuRuntime;
    #[path = "cart_pole.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu;
    use wgpu::WgpuRuntime;
    type Rt = WgpuRuntime;
    #[path = "cart_pole.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
