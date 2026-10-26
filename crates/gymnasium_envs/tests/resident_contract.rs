//! Contract witnesses for checked versus genuinely resident action doors, on every enabled
//! CubeCL runtime.
//!
//! The runtime-generic suite lives in `resident/contract.rs`; this target mounts it once per
//! enabled runtime, as `cpu::suite` (`cubecl-cpu`) and `wgpu::suite` (`cubecl-wgpu`).
#![cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]

#[cfg(feature = "cubecl-cpu")]
#[path = "resident"]
mod cpu {
    use cubecl::cpu::CpuRuntime;

    type Rt = CpuRuntime;
    #[path = "contract.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

#[cfg(feature = "cubecl-wgpu")]
#[path = "resident"]
mod wgpu {
    use cubecl::wgpu::WgpuRuntime;

    type Rt = WgpuRuntime;
    #[path = "contract.rs"]
    #[allow(clippy::duplicate_mod, reason = "one suite per enabled CubeCL runtime")]
    mod suite;
}

// WGPU-only witnesses: the host-state WGPU alias names and the container provider probe the
// Docker smoke runs by exact name.

#[cfg(feature = "cubecl-wgpu")]
#[test]
#[expect(deprecated, reason = "the test pins the deprecated host aliases")]
fn host_cartpole_aliases_compile_with_distinct_device_resident_name() {
    use gymnasium_core::VectorAutoResetMode;
    use gymnasium_envs::{CartPoleConfig, WgpuCartPoleVectorEnv, WgpuHostCartPoleVectorEnv};

    let cfg = CartPoleConfig::default();
    let _new_name = WgpuHostCartPoleVectorEnv::new(cfg.clone(), 1, VectorAutoResetMode::Disabled)
        .expect("host-state WGPU alias construction");
    let _old_name = WgpuCartPoleVectorEnv::new(cfg, 1, VectorAutoResetMode::Disabled)
        .expect("deprecated host-state alias construction");
}

#[cfg(feature = "cubecl-wgpu")]
#[test]
fn container_wgpu_runtime_is_operational_or_fails_closed() {
    use gymnasium_core::{GymnasiumError, MutationDisposition};
    use gymnasium_envs::WgpuResidentPointMass;

    match WgpuResidentPointMass::try_new(1, 97) {
        Ok(mut env) => match env.try_reset_device() {
            Ok(()) => {
                println!("container WGPU provider acquired and executed a resident reset");
            }
            Err(
                error @ GymnasiumError::EnvironmentOperationError {
                    disposition:
                        MutationDisposition::ProviderUnknown | MutationDisposition::Poisoned,
                    ..
                },
            ) => {
                println!("container WGPU provider failed closed during resident reset: {error}");
            }
            Err(error) => {
                panic!("container WGPU reset returned an unexpected error: {error}")
            }
        },
        Err(GymnasiumError::DependencyError(message)) => {
            assert!(
                message.contains("CubeCL provider"),
                "unexpected dependency failure: {message}"
            );
            println!("container WGPU provider unavailable through typed boundary: {message}");
        }
        Err(error) => panic!("container WGPU acquisition returned an unexpected error: {error}"),
    }
}
