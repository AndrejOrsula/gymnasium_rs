//! Classic-control environments with Gymnasium-compatible physics, plus PointMass and Flappy,
//! and the host-only continuous-control rows (CartPoleSwingUp, DoubleCartPole, BallBeam,
//! FurutaPendulum and Quadrotor2D) that integrate their own fixed-step Runge-Kutta dynamics.

use gymnasium_core::{EnvConfig, EnvParams, RenderMode};
use ndarray::{Array, IxDyn};

pub mod acrobot;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod acrobot_cubecl;
pub mod acrobot_params;
pub mod ball_beam;
/// Host batch environments: many lanes of one classic-control family in contiguous buffers.
pub mod batch;
pub mod cart_pole;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod cart_pole_cubecl;
pub mod cart_pole_params;
pub mod cart_pole_swing_up;
pub(crate) mod contract;
pub mod double_cart_pole;
pub mod flappy;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod flappy_cubecl;
pub mod flappy_features;
pub mod flappy_params;
pub mod furuta_pendulum;
pub(crate) mod integration;
pub(crate) mod lanes;
pub mod mountain_car;
pub mod mountain_car_continuous;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod mountain_car_continuous_cubecl;
pub mod mountain_car_continuous_params;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod mountain_car_cubecl;
pub mod mountain_car_params;
/// The table-driven declaration every classic-control `*_params` owner is generated from.
pub(crate) mod params_spec;
pub mod pendulum;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod pendulum_cubecl;
pub mod pendulum_params;
/// Host-side conversion of a resident `[N, C, H, W]` pixel lease into per-lane RGB frames.
pub mod pixels;
pub mod point_mass;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod point_mass_cubecl;
pub mod point_mass_params;
pub mod quadrotor_2d;
/// Shared surface for the device-resident wedge envs: the [`resident::ResidentPixelEnv`],
/// [`resident::ResidentContinuousEnv`] and [`resident::ResidentDiscreteEnv`] traits plus
/// [`resident::DeviceStep`], with the resident area's cross-cutting concerns (runtime acquisition,
/// device-lease validation, simulation policy, host summaries) isolated as PRIVATE per-concern
/// submodules shared by `cart_pole_cubecl`/`mountain_car_cubecl`/`acrobot_cubecl`/
/// `pendulum_cubecl`/`mountain_car_continuous_cubecl`/`point_mass_cubecl`/`flappy_cubecl`
/// (see the seam map in `resident`'s module doc). Generic over the CubeCL runtime: WGPU under
/// `cubecl-wgpu`, CubeCL CPU under `cubecl-cpu`.
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod resident;
/// UI-agnostic drawable [`gymnasium_core::Scene`]s built from a live observation vector.
mod scene;
pub(crate) mod visual;

mod actions;
mod lifecycle;
mod numeric;
mod render;
mod validation;

pub(crate) use actions::{
    continuous_action, discrete_action, extract_continuous_action, extract_discrete_action,
};
pub(crate) use lifecycle::{needs_reset_text, scene_before_reset, step_before_reset};
pub(crate) use numeric::{observation, scalar_square, separate_sin_cos, write_f64_observation};
#[cfg(feature = "dataset")]
pub(crate) use render::render_mode_produces_text;
pub(crate) use render::{
    CLASSIC_CONTROL_RENDER_MODES, RenderSize, finish_spec, is_ansi_alias, render_frame,
};
pub(crate) use validation::{
    seeded_rng, validate_finite_config, validate_observable_config, validate_reset_range,
    validate_state_field,
};

#[cfg(feature = "cubecl-cpu")]
pub use acrobot_cubecl::CpuResidentAcrobot;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use acrobot_cubecl::ResidentAcrobot;
#[cfg(feature = "cubecl-wgpu")]
pub use acrobot_cubecl::WgpuResidentAcrobot;
#[cfg(feature = "cubecl-cpu")]
pub use flappy_cubecl::CpuResidentFlappy;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use flappy_cubecl::ResidentFlappy;
#[cfg(feature = "cubecl-wgpu")]
pub use flappy_cubecl::WgpuResidentFlappy;
#[cfg(feature = "cubecl-cpu")]
pub use mountain_car_continuous_cubecl::CpuResidentMountainCarContinuous;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use mountain_car_continuous_cubecl::ResidentMountainCarContinuous;
#[cfg(feature = "cubecl-wgpu")]
pub use mountain_car_continuous_cubecl::WgpuResidentMountainCarContinuous;
#[cfg(feature = "cubecl-cpu")]
pub use mountain_car_cubecl::CpuResidentMountainCar;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use mountain_car_cubecl::ResidentMountainCar;
#[cfg(feature = "cubecl-wgpu")]
pub use mountain_car_cubecl::WgpuResidentMountainCar;
#[cfg(feature = "cubecl-cpu")]
pub use pendulum_cubecl::CpuResidentPendulum;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use pendulum_cubecl::ResidentPendulum;
#[cfg(feature = "cubecl-wgpu")]
pub use pendulum_cubecl::WgpuResidentPendulum;
#[cfg(feature = "cubecl-cpu")]
pub use point_mass_cubecl::CpuResidentPointMass;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use point_mass_cubecl::ResidentPointMass;
#[cfg(feature = "cubecl-wgpu")]
pub use point_mass_cubecl::WgpuResidentPointMass;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub use resident::{
    DeviceStep, ResidentContinuousEnv, ResidentDiscreteEnv, ResidentPixelEnv, ResidentSceneEnv,
};

pub use acrobot::{
    ACROBOT_ID, ACROBOT_MAX_EPISODE_STEPS, AcrobotConfig, AcrobotEnv, AcrobotState,
    register as register_acrobot,
};
pub use ball_beam::{
    BALL_BEAM_ID, BALL_BEAM_MAX_EPISODE_STEPS, BallBeamConfig, BallBeamEnv, BallBeamParams,
    BallBeamState,
};
pub use cart_pole::{
    CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS, CartPoleConfig, CartPoleEnv, CartPoleState,
    register as register_cart_pole,
};
pub use cart_pole_swing_up::{
    CART_POLE_SWING_UP_ID, CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpParams,
    CartPoleSwingUpState,
};
pub use double_cart_pole::{
    DOUBLE_CART_POLE_ID, DOUBLE_CART_POLE_MAX_EPISODE_STEPS, DoubleCartPoleConfig,
    DoubleCartPoleEnv, DoubleCartPoleParams, DoubleCartPoleState,
};
pub use flappy::{
    FLAPPY_MAX_EPISODE_STEPS, FlappyConfig, FlappyEnv, FlappyState, register as register_flappy,
};
pub use furuta_pendulum::{
    FURUTA_PENDULUM_ID, FURUTA_PENDULUM_MAX_EPISODE_STEPS, FurutaPendulumConfig, FurutaPendulumEnv,
    FurutaPendulumParams, FurutaPendulumState,
};
pub use mountain_car::{
    MOUNTAIN_CAR_ID, MOUNTAIN_CAR_MAX_EPISODE_STEPS, MountainCarConfig, MountainCarEnv,
    MountainCarState, register as register_mountain_car,
};
pub use mountain_car_continuous::{
    MOUNTAIN_CAR_CONTINUOUS_ID, MOUNTAIN_CAR_CONTINUOUS_MAX_EPISODE_STEPS,
    MountainCarContinuousConfig, MountainCarContinuousEnv, MountainCarContinuousState,
    register as register_mountain_car_continuous,
};
pub use pendulum::{
    PENDULUM_ID, PENDULUM_MAX_EPISODE_STEPS, PendulumConfig, PendulumEnv, PendulumState,
    register as register_pendulum,
};
pub use point_mass::{
    POINT_MASS_ID, POINT_MASS_MAX_EPISODE_STEPS, PointMassConfig, PointMassEnv, PointMassState,
    register as register_point_mass,
};
pub use quadrotor_2d::{
    QUADROTOR_2D_ID, QUADROTOR_2D_MAX_EPISODE_STEPS, Quadrotor2DConfig, Quadrotor2DEnv,
    Quadrotor2DParams, Quadrotor2DState,
};
pub use scene::{scene_from_obs, scene_from_obs_with_params};

pub type Observation = Array<f32, IxDyn>;
pub type DiscreteAction = Array<usize, IxDyn>;
/// Action tensor for continuous-control envs (e.g. Pendulum's 1-dim torque).
pub type ContinuousAction = Array<f32, IxDyn>;

/// The seed + render-mode construction path every classic-control config shares.
/// Lets the catalog factory build any env's config generically instead of one
/// hand-written `*_config` helper per env. Implemented by [`impl_classic_config`].
pub(crate) trait ClassicConfig: EnvConfig + Default {
    /// Parameter set this configuration carries into [`gymnasium_core::Env::new`].
    type Params: EnvParams;

    #[must_use]
    fn from_seed_render(seed: Option<u64>, render_mode: RenderMode) -> Self;

    /// Mutable access to the carried parameters.
    ///
    /// Construction-time writes go through here rather than through the
    /// post-construction `set_params` door, because `Static` fields are only
    /// writable before the environment exists.
    #[must_use]
    fn params_mut(&mut self) -> &mut Self::Params;
}

/// Generate the boilerplate every classic-control config shares: the
/// `with_seed`/`with_render_mode`/`with_initial_state` builders, the `EnvConfig`
/// impl, and the [`ClassicConfig`] constructor. Each config still declares its
/// own struct, `Default`, and any env-specific builders. Requires the config to
/// have `seed: Option<u64>`, `render_mode: RenderMode`, and `initial_state:
/// Option<$state>` fields.
macro_rules! impl_classic_config {
    ($config:ty, $state:ty, $params:ty) => {
        impl $config {
            #[must_use]
            pub fn with_seed(mut self, seed: u64) -> Self {
                self.seed = Some(seed);
                self
            }

            #[must_use]
            pub fn with_render_mode(mut self, render_mode: gymnasium_core::RenderMode) -> Self {
                self.render_mode = render_mode;
                self
            }

            /// Pin every reset to this exact initial state instead of drawing one.
            ///
            /// The state is validated at construction ([`gymnasium_core::Env::new`]):
            /// every field must be finite and inside the per-field state domain the
            /// env's declared observation space bounds, so accepted configurations
            /// always reset in-space.
            #[must_use]
            pub fn with_initial_state(mut self, state: $state) -> Self {
                self.initial_state = Some(state);
                self
            }
        }

        impl gymnasium_core::EnvConfig for $config {
            fn seed(&self) -> Option<u64> {
                self.seed
            }

            fn render_mode(&self) -> gymnasium_core::RenderMode {
                self.render_mode.clone()
            }
        }

        impl $crate::classic_control::ClassicConfig for $config {
            type Params = $params;

            fn params_mut(&mut self) -> &mut $params {
                &mut self.params
            }

            fn from_seed_render(
                seed: Option<u64>,
                render_mode: gymnasium_core::RenderMode,
            ) -> Self {
                let cfg = Self::default().with_render_mode(render_mode);
                match seed {
                    Some(seed) => cfg.with_seed(seed),
                    None => cfg,
                }
            }
        }
    };
}
pub(crate) use impl_classic_config;

/// Generate the [`gymnasium_core::ParameterizedEnv`] impl the host envs share when their
/// parameters live in `cfg.params` and their state implements [`contract::ClassicState`]: both
/// `set_params` and `validate_reset_candidate` run the trait's `validate_params`, and a reset
/// candidate's `initial_state` is then decoded and validated by `$state`. Leading attributes
/// (such as the impl's doc comment) are forwarded to the generated impl.
macro_rules! impl_classic_parameterized {
    ($(#[$attr:meta])* $env:ty, $state:ty, $params:ty) => {
        $(#[$attr])*
        impl gymnasium_core::ParameterizedEnv for $env {
            type Params = $params;

            fn params(&self) -> &Self::Params {
                &self.cfg.params
            }

            fn validate_reset_candidate(
                &self,
                params: &Self::Params,
                initial_state: Option<&[f64]>,
            ) -> gymnasium_core::GymnasiumResult<()> {
                <Self as gymnasium_core::ParameterizedEnv>::validate_params(self, params)?;
                <$state as $crate::classic_control::contract::ClassicState>::validate_values(
                    initial_state,
                    params,
                )
            }

            fn set_params(&mut self, params: Self::Params) -> gymnasium_core::GymnasiumResult<()> {
                <Self as gymnasium_core::ParameterizedEnv>::validate_params(self, &params)?;
                self.cfg.params = params;
                Ok(())
            }
        }
    };
}
pub(crate) use impl_classic_parameterized;

// Historical registration path; the crate owns catalog-wide registration.
pub use crate::register_all;

/// Canonical catalog ID of the Flappy environment, host and resident.
///
/// Declared here rather than in `flappy`, beside the other IDs' modules, because the resident
/// module is feature-gated and discovery must name the row in every build.
pub const FLAPPY_ID: &str = "rs/classic_control/flappy";

#[cfg(test)]
mod tests {
    use super::{RenderSize, render};
    use gymnasium_core::{RenderMode, RenderOutput, Scene};

    #[test]
    fn render_mode_produces_text_matches_the_render_frame_dispatch() {
        for mode in [
            RenderMode::None,
            RenderMode::Text,
            RenderMode::Human,
            RenderMode::Image,
            RenderMode::Scene,
            RenderMode::Other("ansi".to_string()),
            RenderMode::Other("holographic".to_string()),
        ] {
            let produced_text = matches!(
                render::render_frame(
                    &mode,
                    "PredicateProbe",
                    RenderSize::Fixed {
                        width: 600,
                        height: 400,
                    },
                    || "frame".to_string(),
                    || {
                        Ok(Scene {
                            primitives: Vec::new(),
                            aspect_ratio: 1.0,
                        })
                    },
                ),
                Ok(RenderOutput::Text(_))
            );
            assert_eq!(
                render::render_mode_produces_text(&mode),
                produced_text,
                "predicate drifted from render_frame for mode '{mode}'",
            );
        }
    }
}
