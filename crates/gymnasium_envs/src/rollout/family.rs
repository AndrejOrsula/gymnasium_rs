//! The action-family abstraction one recording implementation drives.

use gymnasium_core::{Env, EnvSpec, GymnasiumResult, Info, VectorEnv};

use crate::catalog::{
    AnyNativeContinuousEnv, AnyNativeContinuousVectorEnv, AnyNativeEnv, AnyNativeVectorEnv,
    NativeEnvCatalog, NativeEnvConfig, NativeVectorEnvConfig,
};
use crate::classic_control::Observation;

/// A scalar catalog environment that the recorder can drive for either action family.
///
/// Both erased families already agree on observations, rewards, and info; they differ only in
/// action dtype and tensor type. Naming that agreement here lets one recording implementation
/// serve both, which is what removes the last "discrete-only" capability from the catalog.
pub trait RecordableScalarEnv:
    Env<DType = f32, TensorLike = Observation, RewardType = f32, InfoType = Info> + Sized
{
    /// Construct this family from the catalog, failing if the row is of the other family.
    fn make_from_catalog(catalog: &NativeEnvCatalog, cfg: NativeEnvConfig)
    -> GymnasiumResult<Self>;

    /// Render one frame as text, or an empty string when the mode produces none.
    fn render_text_frame(&mut self) -> GymnasiumResult<String>;
}

impl RecordableScalarEnv for AnyNativeEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_discrete(cfg)
    }

    fn render_text_frame(&mut self) -> GymnasiumResult<String> {
        self.render_text()
    }
}

impl RecordableScalarEnv for AnyNativeContinuousEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_continuous(cfg)
    }

    fn render_text_frame(&mut self) -> GymnasiumResult<String> {
        self.render_text()
    }
}

/// A vector catalog environment that the recorder can drive for either action family.
pub trait RecordableVectorEnv:
    VectorEnv<DType = f32, TensorLike = Observation, RewardType = f32> + Sized
{
    /// Construct this family from the catalog, failing if the row is of the other family.
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self>;

    /// Render one frame per lane as text.
    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>>;
}

impl RecordableVectorEnv for AnyNativeVectorEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_discrete_vector(cfg)
    }

    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render_texts()
    }
}

impl RecordableVectorEnv for AnyNativeContinuousVectorEnv {
    fn make_from_catalog(
        catalog: &NativeEnvCatalog,
        cfg: NativeVectorEnvConfig,
    ) -> GymnasiumResult<Self> {
        catalog.make_continuous_vector(cfg)
    }

    fn render_text_frames(&mut self) -> GymnasiumResult<Vec<String>> {
        self.render_texts()
    }
}

/// The instance spec a constructed recordable environment reports, for dataset metadata.
///
/// Private beside the public `Recordable*` traits so those keep their published shape.
pub(super) trait RecordableInstanceMetadata {
    fn instance_spec(&self) -> &EnvSpec;
}

macro_rules! instance_metadata_from_spec {
    ($($env:ty),+ $(,)?) => {
        $(
            impl RecordableInstanceMetadata for $env {
                fn instance_spec(&self) -> &EnvSpec {
                    <$env>::spec(self)
                }
            }
        )+
    };
}

instance_metadata_from_spec!(
    AnyNativeEnv,
    AnyNativeContinuousEnv,
    AnyNativeVectorEnv,
    AnyNativeContinuousVectorEnv,
);
