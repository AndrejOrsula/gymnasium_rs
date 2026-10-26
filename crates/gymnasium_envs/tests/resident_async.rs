//! Native compatibility and admission tests for asynchronous resident stepping, on every enabled
//! CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/async_doors.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cubecl::cpu::{CpuDevice, CpuRuntime};

    type Rt = CpuRuntime;

    /// CubeCL CPU has exactly one device, the host, so no foreign-device lease exists and the
    /// device-mismatch case is not observable on this runtime.
    fn foreign_device() -> Option<CpuDevice> {
        None
    }
    #[path = "async_doors.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu::{self, WgpuDevice, WgpuRuntime};

    type Rt = WgpuRuntime;

    /// A second registered client on the selected physical setup. Every test initializes it
    /// before constructing environments; the two clients share one adapter, so mismatch coverage
    /// needs no second adapter or CPU ICD.
    #[expect(
        clippy::unnecessary_wraps,
        reason = "the suite's hook is optional because CubeCL CPU has no second device"
    )]
    fn foreign_device() -> Option<WgpuDevice> {
        use std::sync::OnceLock;
        use wgpu::{AutoGraphicsApi, RuntimeOptions};

        static FOREIGN_DEVICE: OnceLock<WgpuDevice> = OnceLock::new();
        Some(
            FOREIGN_DEVICE
                .get_or_init(|| {
                    let setup = wgpu::init_setup::<AutoGraphicsApi>(
                        &WgpuDevice::default(),
                        RuntimeOptions::default(),
                    );
                    wgpu::init_device(setup, RuntimeOptions::default())
                })
                .clone(),
        )
    }
    #[path = "async_doors.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}
