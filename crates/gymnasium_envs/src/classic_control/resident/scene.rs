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
    /// Bundled environments return
    /// [`gymnasium_core::GymnasiumError::EnvironmentOperationError`] for
    /// [`gymnasium_core::EnvironmentOperation::Render`]. An earlier provider failure gives
    /// [`gymnasium_core::GymnasiumError::EnvLifecycleError`]. A panic while packing the
    /// observation leaves state [`gymnasium_core::MutationDisposition::Unchanged`]. A failed or
    /// panicking readback returns [`gymnasium_core::GymnasiumError::DependencyError`].
    ///
    /// [`gymnasium_core::EnvironmentOperation::Render`]: gymnasium_core::EnvironmentOperation::Render
    /// [`gymnasium_core::MutationDisposition::Unchanged`]: gymnasium_core::MutationDisposition::Unchanged
    fn lane_scenes(&self) -> GymnasiumResult<Vec<Scene>>;
}
