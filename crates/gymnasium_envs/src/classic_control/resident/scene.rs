use gymnasium_core::{GymnasiumResult, Scene};

/// A resident environment that can draw one UI-agnostic [`Scene`] per lane on the host.
///
/// Kept separate from [`super::ResidentPixelEnv`] and [`super::ResidentContinuousEnv`] on purpose: those two
/// traits describe what a TRAINER binds on-device, and a scene is neither an observation nor an
/// action. A viewer wants scenes; a trainer never asks for one. Implementations read their own
/// lease, decode each lane's state, and pass that lane's OWN parameters to the shared visual
/// owner, so a retargeted lane is drawn as the world it simulates.
pub trait ResidentSceneEnv {
    /// One scene per lane, in lane order.
    ///
    /// # Errors
    ///
    /// Returns an error if the lanes' states cannot be read back. The bundled implementations
    /// return [`gymnasium_core::GymnasiumError::EnvironmentOperationError`] for [`gymnasium_core::EnvironmentOperation::Render`]
    /// wrapping a [`gymnasium_core::GymnasiumError::EnvLifecycleError`] if an earlier provider failure left the
    /// environment terminally gated (with [`gymnasium_core::MutationDisposition::Unchanged`] if CubeCL panics while
    /// packing the observation), and [`gymnasium_core::GymnasiumError::DependencyError`] if the readback fails or
    /// CubeCL panics during it.
    ///
    /// [`gymnasium_core::EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`gymnasium_core::MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>>;
}
