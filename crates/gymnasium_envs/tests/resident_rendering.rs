//! Resident environments reach a terminal: per-lane scenes and per-lane RGB frames, on every enabled CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/rendering.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cubecl::cpu::CpuRuntime;
    use gymnasium_envs::CpuHostCartPoleVectorEnv;

    type Rt = CpuRuntime;
    type HostCartPole = CpuHostCartPoleVectorEnv;
    #[path = "rendering.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu::WgpuRuntime;
    use gymnasium_envs::WgpuHostCartPoleVectorEnv;

    type Rt = WgpuRuntime;
    type HostCartPole = WgpuHostCartPoleVectorEnv;
    #[path = "rendering.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;

    /// Host-helper device admission against a second device selector. CubeCL CPU has exactly one
    /// device, so these cases are not observable there.
    mod external_host_helpers_device {
        use cubecl::wgpu::{WgpuDevice, WgpuDeviceKind};
        use gymnasium_core::DeviceDType;
        use gymnasium_envs::{ResidentContinuousEnv, ResidentPixelEnv};

        use super::suite::external_host_helpers::{self, Continuous, Pixel};

        #[test]
        fn continuous_host_readback_rejects_other_device() {
            let mut env = Continuous::<2, 1>::try_new_on(
                2,
                0,
                WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(usize::MAX)),
            )
            .expect("construct continuous test environment");
            env.0.output = Some(external_host_helpers::lease(vec![2, 2], DeviceDType::F32));
            external_host_helpers::assert_metadata_error(env.lane_observations(), "device");
        }
        #[test]
        fn pixel_host_readback_rejects_other_device() {
            let mut env = Pixel::<1, 1, 2>::try_new_on(
                2,
                0,
                WgpuDevice::new(WgpuDeviceKind::DiscreteGpu(usize::MAX)),
            )
            .expect("construct pixel test environment");
            env.0.output = Some(external_host_helpers::lease(
                vec![2, 1, 1, 2],
                DeviceDType::F32,
            ));
            external_host_helpers::assert_metadata_error(env.render_frames(), "device");
        }
    }
}
