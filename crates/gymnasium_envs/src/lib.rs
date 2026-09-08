//! Rust-native environments for `gymnasium_rs`.

#[cfg(feature = "ndarray")]
pub mod catalog;
#[cfg(feature = "ndarray")]
pub mod classic_control;
#[cfg(feature = "ndarray")]
pub mod preview;
#[cfg(all(feature = "ndarray", feature = "dataset"))]
pub mod rollout;

#[cfg(feature = "ndarray")]
pub use catalog::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeFamilyEnv,
    AnyNativeFamilyVectorEnv, AnyNativeVectorEnv, NativeActionKind, NativeBoxBounds,
    NativeCapability, NativeDiscreteDomain, NativeEnvCapabilities, NativeEnvCatalog,
    NativeEnvConfig, NativeEnvDescriptor, NativeEnvKind, NativeFamilyVectorReset,
    NativeFamilyVectorStep, NativeResidentEnvConfig, NativeSpaceSchema, NativeVectorEnvConfig,
};
#[cfg(feature = "cubecl-cpu")]
pub use classic_control::cart_pole_cubecl::CubeCartPoleVectorEnv;
#[cfg(feature = "cubecl-wgpu")]
#[allow(deprecated)]
pub use classic_control::cart_pole_cubecl::{
    DeviceStep, ResidentRollout, WgpuCartPoleVectorEnv, WgpuHostCartPoleVectorEnv,
    WgpuResidentCartPole,
};
#[cfg(feature = "ndarray")]
pub use classic_control::{
    acrobot::{AcrobotConfig, AcrobotEnv, AcrobotState, ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS},
    cart_pole::{
        CartPoleConfig, CartPoleEnv, CartPoleState, CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS,
    },
    mountain_car::{
        MountainCarConfig, MountainCarEnv, MountainCarState, MOUNTAIN_CAR_ID,
        MOUNTAIN_CAR_MAX_EPISODE_STEPS,
    },
    mountain_car_continuous::{
        MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
        MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS,
    },
    pendulum::{
        PendulumConfig, PendulumEnv, PendulumState, PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS,
    },
    point_mass::{
        PointMassConfig, PointMassEnv, PointMassState, POINT_MASS_ID, POINT_MASS_MAX_EPISODE_STEPS,
    },
    scene_from_obs, ContinuousAction, DiscreteAction, Observation,
};
#[cfg(feature = "cubecl-wgpu")]
pub use classic_control::{
    ResidentContinuousEnv, ResidentPixelEnv, ResidentSceneEnv, WgpuResidentFlappy,
    WgpuResidentMountainCarContinuous, WgpuResidentPendulum, WgpuResidentPointMass,
};
#[cfg(feature = "ndarray")]
pub use preview::{NativeTextFrame, NativeTextPreview, NativeTextPreviewConfig};
#[cfg(all(feature = "ndarray", feature = "dataset"))]
pub use rollout::{
    NativeRecordedRollout, NativeRecordedStep, NativeRecordedVectorRollout,
    NativeRecordedVectorStep, NativeRolloutChunking, NativeRolloutConfig, NativeRolloutRecorder,
    NativeStreamedRolloutReport, NativeVectorRolloutConfig,
};

#[cfg(feature = "ndarray")]
pub fn register_all(
    registry: &mut gymnasium_core::Registry,
) -> gymnasium_core::GymnasiumResult<()> {
    classic_control::register_all(registry)
}
