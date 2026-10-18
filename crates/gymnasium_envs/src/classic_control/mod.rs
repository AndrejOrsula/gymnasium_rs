//! Classic-control environments with Gymnasium-compatible physics, plus PointMass and Flappy.

use rand::{SeedableRng, rngs::StdRng};

pub mod acrobot;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod acrobot_cubecl;
pub mod acrobot_params;
/// Host batch environments: many lanes of one classic-control family in contiguous buffers.
pub mod batch;
pub mod cart_pole;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod cart_pole_cubecl;
pub mod cart_pole_params;
pub mod cart_pole_swing_up;
pub(crate) mod contract;
pub mod flappy;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod flappy_cubecl;
pub mod flappy_features;
pub mod flappy_params;
pub(crate) mod lanes;
pub mod mountain_car;
pub mod mountain_car_continuous;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod mountain_car_continuous_cubecl;
pub mod mountain_car_continuous_params;
#[cfg(any(feature = "cubecl-cpu", feature = "cubecl-wgpu"))]
pub mod mountain_car_cubecl;
pub mod mountain_car_params;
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
pub use cart_pole::{
    CART_POLE_ID, CART_POLE_MAX_EPISODE_STEPS, CartPoleConfig, CartPoleEnv, CartPoleState,
    register as register_cart_pole,
};
pub use cart_pole_swing_up::{
    CART_POLE_SWING_UP_ID, CartPoleSwingUpConfig, CartPoleSwingUpEnv, CartPoleSwingUpParams,
    CartPoleSwingUpState,
};
pub use flappy::{
    FLAPPY_MAX_EPISODE_STEPS, FlappyConfig, FlappyEnv, FlappyState, register as register_flappy,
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
pub use scene::{scene_from_obs, scene_from_obs_with_params};

pub type Observation = ndarray::Array<f32, ndarray::IxDyn>;
pub type DiscreteAction = ndarray::Array<usize, ndarray::IxDyn>;
/// Action tensor for continuous-control envs (e.g. Pendulum's 1-dim torque).
pub type ContinuousAction = ndarray::Array<f32, ndarray::IxDyn>;

/// The seed + render-mode construction path every classic-control config shares.
/// Lets the catalog factory build any env's config generically instead of one
/// hand-written `*_config` helper per env. Implemented by [`impl_classic_config`].
pub(crate) trait ClassicConfig: gymnasium_core::EnvConfig + Default {
    /// Parameter set this configuration carries into [`gymnasium_core::Env::new`].
    type Params: gymnasium_core::EnvParams;

    #[must_use]
    fn from_seed_render(seed: Option<u64>, render_mode: gymnasium_core::RenderMode) -> Self;

    /// Mutable access to the carried parameters.
    ///
    /// Construction-time writes go through here rather than through the
    /// post-construction `set_params` door, because `Static` fields are only
    /// writable before the environment exists.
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

/// Generate `EnvParams::to_values` and `EnvParams::from_values` for an all-`f64` parameter
/// struct from one ordered `field => IDX_FIELD` list, invoked inside its `impl EnvParams` block:
/// `to_values` emits the fields in list order and `from_values` reads each field at its index
/// constant (unchecked, as the hand-written pairs did). The list order must match the indices.
macro_rules! f64_param_values {
    ($($field:ident => $index:ident),+ $(,)?) => {
        fn to_values(&self) -> Vec<f64> {
            vec![$(self.$field),+]
        }

        fn from_values(values: &[f64]) -> gymnasium_core::GymnasiumResult<Self> {
            Ok(Self {
                $($field: values[$index]),+
            })
        }
    };
}
pub(crate) use f64_param_values;

/// The lifecycle error `step` raises before the first reset.
pub(crate) fn step_before_reset(env_name: &str) -> gymnasium_core::GymnasiumError {
    gymnasium_core::GymnasiumError::EnvLifecycleError(format!(
        "{env_name} step called before reset"
    ))
}

/// The lifecycle error a scene or image render raises before the first reset.
pub(crate) fn scene_before_reset(env_name: &str) -> gymnasium_core::GymnasiumError {
    gymnasium_core::GymnasiumError::EnvLifecycleError(format!(
        "{env_name} scene render requires reset before render"
    ))
}

/// The text frame a text render produces before the first reset.
pub(crate) fn needs_reset_text(env_name: &str) -> String {
    format!("{env_name} <needs reset>")
}

/// Register every native catalog environment in `registry` and verify that the registry now
/// holds exactly the catalog's registration set.
///
/// # Errors
///
/// Returns [`gymnasium_core::GymnasiumError::RegistrationError`] if a catalog ID or alias is
/// already registered in `registry`, or if, after registration, `registry` holds any
/// environment outside the native catalog (so it must not already contain other environments)
/// or a catalog entry disagrees with its registered spec. Registration is not rolled back:
/// environments registered before the failing step stay in `registry`.
pub fn register_all(
    registry: &mut gymnasium_core::Registry,
) -> gymnasium_core::GymnasiumResult<()> {
    // Keep the historical public door, but let the catalog table own the
    // complete seven-entry registration set and its closure validation.
    crate::catalog::register_all(registry)
}

/// Validate one finite configuration scalar at the env's owning interface
/// ([`gymnasium_core::Env::new`]), so junk values fail before any state exists.
pub(crate) fn validate_finite_config(
    env_name: &str,
    field: &str,
    value: f64,
) -> gymnasium_core::GymnasiumResult<()> {
    if !value.is_finite() {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{env_name} {field} must be finite, got {value}",
        )));
    }
    Ok(())
}

/// Validate a configured state value that is published directly as an `f32` observation: it must
/// be finite AND inside the `f32` range, since a finite `f64` beyond it would reach the caller as
/// an infinity outside the observation space.
pub(crate) fn validate_observable_config(
    env_name: &str,
    field: &str,
    value: f64,
) -> gymnasium_core::GymnasiumResult<()> {
    if !value.is_finite() || !(value as f32).is_finite() {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{env_name} {field} must be finite and within the f32 observation range, got {value}",
        )));
    }
    Ok(())
}

/// Validate a `[low, high)` reset-draw range at the env's owning interface:
/// finite, non-empty, and inside the inclusive state `domain` that the env's
/// declared observation space bounds.
///
/// The domain check goes beyond upstream Python Gymnasium (which forwards any
/// ordered bounds to its RNG): every configuration this crate accepts must
/// reset to observations inside the declared observation space, so ranges that
/// could draw an out-of-space state are rejected here instead of producing
/// metadata-inconsistent episodes later.
pub(crate) fn validate_reset_range(
    env_name: &str,
    low: f64,
    high: f64,
    domain: std::ops::RangeInclusive<f64>,
) -> gymnasium_core::GymnasiumResult<()> {
    validate_finite_config(env_name, "reset_low", low)?;
    validate_finite_config(env_name, "reset_high", high)?;
    if low >= high {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{env_name} reset_low must be smaller than reset_high ({low} >= {high})",
        )));
    }
    if low < *domain.start() || high > *domain.end() {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{env_name} reset bounds [{low}, {high}) must stay within the state domain \
                [{}, {}] declared by the observation space",
            domain.start(),
            domain.end(),
        )));
    }
    Ok(())
}

/// Validate one initial-state field at the env's owning interface: finite and
/// inside its inclusive per-field state domain, so a configured initial state
/// always resets to an observation inside the declared observation space.
pub(crate) fn validate_state_field(
    env_name: &str,
    field: &str,
    value: f64,
    domain: std::ops::RangeInclusive<f64>,
) -> gymnasium_core::GymnasiumResult<()> {
    if !value.is_finite() || !domain.contains(&value) {
        return Err(gymnasium_core::GymnasiumError::InvalidConfigError(format!(
            "{env_name} initial_state {field} must be a finite value within [{}, {}], got {value}",
            domain.start(),
            domain.end(),
        )));
    }
    Ok(())
}

/// Construct the per-env RNG: a seeded `StdRng` when a seed is given, else one
/// seeded from OS entropy. Shared so the seeding policy lives in one place.
///
/// `StdRng` (not `SmallRng`) is used deliberately: `SmallRng` is documented by
/// `rand` as non-portable (it picks a different algorithm per target word
/// size), so the same seed would diverge between native and wasm32 builds.
/// `StdRng` is portable/reproducible across all targets.
pub(crate) fn seeded_rng(seed: Option<u64>) -> StdRng {
    seed.map_or_else(rand::make_rng::<StdRng>, StdRng::seed_from_u64)
}

/// Canonical catalog ID of the Flappy environment, host and resident.
///
/// Declared here rather than in `flappy`, beside the other IDs' modules, because the resident
/// module is feature-gated and discovery must name the row in every build.
pub const FLAPPY_ID: &str = "rs/classic_control/flappy";

/// The headless render modes every host classic-control implementation dispatches, in the
/// order each spec advertises them.
///
/// The one owner of this list: [`finish_spec`] registers it on every spec and the native catalog
/// publishes the same slice as each row's render capability, so the two cannot drift (the
/// catalog's registration-closure check still compares them at construction).
pub(crate) const CLASSIC_CONTROL_RENDER_MODES: &[gymnasium_core::RenderMode] = &[
    gymnasium_core::RenderMode::None,
    gymnasium_core::RenderMode::Text,
    gymnasium_core::RenderMode::Human,
    gymnasium_core::RenderMode::Scene,
    gymnasium_core::RenderMode::Image,
];

/// Whether `render_mode` is `Other("ansi")`, the Python-parity name of the text mode.
///
/// The one owner of the alias rule: [`render_frame`] renders it as text, and the catalog accepts
/// it wherever an environment declares [`gymnasium_core::RenderMode::Text`].
pub(crate) fn is_ansi_alias(render_mode: &gymnasium_core::RenderMode) -> bool {
    matches!(render_mode, gymnasium_core::RenderMode::Other(mode) if mode == "ansi")
}

/// Apply the provider tag and the standard headless render-mode set that every
/// classic-control spec advertises.
pub(crate) fn finish_spec(spec: gymnasium_core::EnvSpec) -> gymnasium_core::EnvSpec {
    spec.with_provider("gymnasium_rs")
        .with_action_repeat(std::num::NonZeroU32::MIN)
        .with_reward_semantics(gymnasium_core::RewardSemantics::Event)
        .with_render_modes(CLASSIC_CONTROL_RENDER_MODES.to_vec())
}

/// Whether [`render_frame`] produces a text frame under this requested render
/// mode. Kept adjacent to the dispatch so the two cannot drift (the unit test
/// below ties them together); consumers such as the rollout recorder use this
/// to decide whether requesting a text conversion is meaningful, instead of
/// coercing typed non-text output to empty strings.
#[cfg(any(feature = "dataset", test))]
pub(crate) fn render_mode_produces_text(render_mode: &gymnasium_core::RenderMode) -> bool {
    use gymnasium_core::RenderMode;
    match render_mode {
        RenderMode::Text | RenderMode::Human => true,
        other => is_ansi_alias(other),
    }
}

/// The RGB frame size an environment rasterizes its scene to for `RenderMode::Image`.
#[derive(Clone, Copy)]
pub(crate) enum RenderSize {
    Fixed { width: usize, height: usize },
    AspectAtHeight { height: usize },
}

impl RenderSize {
    fn resolve(self, scene: &gymnasium_core::Scene) -> (usize, usize) {
        match self {
            Self::Fixed { width, height } => (width, height),
            Self::AspectAtHeight { height } => {
                let aspect = if scene.aspect_ratio.is_finite() && scene.aspect_ratio > 0.0 {
                    f64::from(scene.aspect_ratio)
                } else {
                    1.0
                };
                (((height as f64 * aspect).round() as usize).max(1), height)
            }
        }
    }
}

/// Shared render dispatch for the classic-control envs: a textual frame for
/// `Text`/`Human`/`"ansi"`, a typed [`gymnasium_core::Scene`] for `Scene`, that
/// scene rasterized at `image_size` for `Image` (on black, the terminal scene
/// widget's default background, so both views agree), `RenderOutput::None` for
/// `None`, and typed errors for unknown modes. Closures are evaluated only for
/// the selected output.
/// Turn one render request into output.
///
/// The `scene` closure is the environment's own picture of itself, built by the single visual
/// owner from the environment's own parameters. That is why it is a closure over the environment
/// rather than an observation this function decodes: a retargeted environment must draw the
/// world it simulates, and only the environment knows its parameters. The stateless
/// name-and-observation door, [`scene_from_obs`], stays available for consumers that have no
/// environment to ask and draws the published defaults instead.
pub(crate) fn render_frame(
    render_mode: &gymnasium_core::RenderMode,
    env_name: &str,
    image_size: RenderSize,
    text: impl FnOnce() -> String,
    scene: impl FnOnce() -> gymnasium_core::GymnasiumResult<gymnasium_core::Scene>,
) -> gymnasium_core::GymnasiumResult<gymnasium_core::RenderOutput> {
    use gymnasium_core::{RenderMode, RenderOutput};
    match render_mode {
        RenderMode::None => Ok(RenderOutput::None),
        RenderMode::Human | RenderMode::Text => Ok(RenderOutput::text(text())),
        RenderMode::Scene => Ok(RenderOutput::scene(scene()?)),
        RenderMode::Image => {
            let scene = scene()?;
            let (width, height) = image_size.resolve(&scene);
            let frame = scene.rasterize(width, height, [0, 0, 0])?;
            Ok(frame.into())
        }
        RenderMode::Other(_) if is_ansi_alias(render_mode) => Ok(RenderOutput::text(text())),
        RenderMode::Other(mode) => Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} render mode '{mode}' is not supported",
        ))),
    }
}

/// `x**2` as numpy evaluates it on a float64 scalar: a libm `pow` call, which is not always
/// the correctly rounded `x * x` (numpy arrays square by multiplication; scalars do not).
/// The opaque exponent keeps LLVM from folding the call into a multiplication.
pub(crate) fn scalar_square(x: f64) -> f64 {
    x.powf(std::hint::black_box(2.0))
}

/// `(sin x, cos x)` as two separate libm calls, as the reference makes them. Optimized builds
/// otherwise fuse the pair into one `sincos` call, which glibc does not round identically.
pub(crate) fn separate_sin_cos(x: f64) -> (f64, f64) {
    (x.sin(), std::hint::black_box(x).cos())
}

/// Narrow `values` into `out` exactly as [`observation`] narrows them.
pub(crate) fn write_f64_observation<const N: usize>(out: &mut [f32], values: [f64; N]) {
    for (slot, value) in out.iter_mut().zip(values) {
        *slot = value as f32;
    }
}

pub(crate) fn observation(
    values: impl IntoIterator<Item = f64>,
) -> gymnasium_core::GymnasiumResult<Observation> {
    let values = values
        .into_iter()
        .map(|value| value as f32)
        .collect::<Vec<_>>();
    gymnasium_core::backend::TensorLike::from_shape_vec(&[values.len()], values)
}

/// Build a 1-element action tensor. Backs both the discrete and continuous
/// constructors, which differ only in element type.
fn scalar_action<T>(value: T) -> gymnasium_core::GymnasiumResult<ndarray::Array<T, ndarray::IxDyn>>
where
    T: gymnasium_core::backend::DType,
    ndarray::Array<T, ndarray::IxDyn>: gymnasium_core::backend::TensorLike<T>,
{
    gymnasium_core::backend::TensorLike::from_shape_vec(&[1], vec![value])
}

/// Read the single scalar out of a contiguous 1-element action tensor. Backs
/// both the discrete and continuous extractors.
fn scalar_from_action<T: Copy>(
    action: &ndarray::Array<T, ndarray::IxDyn>,
    env_name: &str,
) -> gymnasium_core::GymnasiumResult<T> {
    let Some(values) = action.as_slice_memory_order() else {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must be contiguous",
        )));
    };
    Ok(values[0])
}

pub(crate) fn discrete_action(action: usize) -> gymnasium_core::GymnasiumResult<DiscreteAction> {
    scalar_action(action)
}

pub(crate) fn extract_discrete_action(
    action_space: &gymnasium_core::space::DiscreteSpace,
    action: &DiscreteAction,
    env_name: &str,
) -> gymnasium_core::GymnasiumResult<usize> {
    use gymnasium_core::Space;

    if let Some(issue) = action_space.check(action).issue() {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action rejected by action_space: {issue}",
        )));
    }

    scalar_from_action(action, env_name)
}

pub(crate) fn continuous_action(value: f32) -> gymnasium_core::GymnasiumResult<ContinuousAction> {
    scalar_action(value)
}

/// Extract the scalar from a 1-dim continuous action. Unlike the discrete
/// counterpart this validates only shape and contiguity, NOT bounds: Gymnasium
/// continuous envs clip out-of-bounds actions instead of rejecting them, and
/// the env's `step` mirrors that.
pub(crate) fn extract_continuous_action(
    action: &ContinuousAction,
    env_name: &str,
) -> gymnasium_core::GymnasiumResult<f32> {
    if action.shape() != [1] {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must have shape [1], got {:?}",
            action.shape(),
        )));
    }

    let value = scalar_from_action(action, env_name)?;
    if !value.is_finite() {
        return Err(gymnasium_core::GymnasiumError::ValueError(format!(
            "{env_name} action must be finite, got {value}",
        )));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{RenderSize, render_frame, render_mode_produces_text};
    use gymnasium_core::{RenderMode, RenderOutput};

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
                render_frame(
                    &mode,
                    "PredicateProbe",
                    RenderSize::Fixed {
                        width: 600,
                        height: 400,
                    },
                    || "frame".to_string(),
                    || {
                        Ok(gymnasium_core::Scene {
                            primitives: Vec::new(),
                            aspect_ratio: 1.0,
                        })
                    },
                ),
                Ok(RenderOutput::Text(_))
            );
            assert_eq!(
                render_mode_produces_text(&mode),
                produced_text,
                "predicate drifted from render_frame for mode '{mode}'",
            );
        }
    }
}
