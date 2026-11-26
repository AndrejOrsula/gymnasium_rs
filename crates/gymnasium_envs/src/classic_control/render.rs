//! Shared classic-control spec metadata and render dispatch.

use std::num::NonZeroU32;

use gymnasium_core::{
    EnvSpec, GymnasiumError, GymnasiumResult, RenderMode, RenderOutput, RewardSemantics, Scene,
};

/// The headless render modes every host classic-control implementation dispatches, in the
/// order each spec advertises them.
///
/// The one owner of this list: [`finish_spec`] registers it on every spec and the native catalog
/// publishes the same slice as each row's render capability, so the two cannot drift (the
/// catalog's registration-closure check still compares them at construction).
pub(crate) const CLASSIC_CONTROL_RENDER_MODES: &[RenderMode] = &[
    RenderMode::None,
    RenderMode::Text,
    RenderMode::Human,
    RenderMode::Scene,
    RenderMode::Image,
];

/// Whether `render_mode` is `Other("ansi")`, the Python-parity name of the text mode.
///
/// The one owner of the alias rule: [`render_frame`] renders it as text, and the catalog accepts
/// it wherever an environment declares [`RenderMode::Text`].
#[must_use]
pub(crate) fn is_ansi_alias(render_mode: &RenderMode) -> bool {
    matches!(render_mode, RenderMode::Other(mode) if mode == "ansi")
}

/// Apply the provider tag and the standard headless render-mode set that every
/// classic-control spec advertises.
#[must_use]
pub(crate) fn finish_spec(spec: EnvSpec) -> EnvSpec {
    spec.with_provider("gymnasium_rs")
        .with_action_repeat(NonZeroU32::MIN)
        .with_reward_semantics(RewardSemantics::Event)
        .with_render_modes(CLASSIC_CONTROL_RENDER_MODES.to_vec())
}

/// Whether [`render_frame`] produces a text frame under this requested render
/// mode. Kept adjacent to the dispatch so the two cannot drift (the unit test
/// below ties them together); consumers such as the rollout recorder use this
/// to decide whether requesting a text conversion is meaningful, instead of
/// coercing typed non-text output to empty strings.
#[cfg(any(feature = "dataset", test))]
#[must_use]
pub(crate) fn render_mode_produces_text(render_mode: &RenderMode) -> bool {
    match render_mode {
        RenderMode::Text | RenderMode::Human => true,
        RenderMode::None | RenderMode::Image | RenderMode::Scene => false,
        other @ RenderMode::Other(_) => is_ansi_alias(other),
    }
}

/// The RGB frame size an environment rasterizes its scene to for `RenderMode::Image`.
#[derive(Clone, Copy)]
pub(crate) enum RenderSize {
    Fixed { width: usize, height: usize },
    AspectAtHeight { height: usize },
}

impl RenderSize {
    #[must_use]
    fn resolve(self, scene: &Scene) -> (usize, usize) {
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
/// `Text`/`Human`/`"ansi"`, a typed [`Scene`] for `Scene`, that
/// scene rasterized at `image_size` for `Image` (on black, the terminal scene
/// widget's default background, so both views agree), [`RenderOutput::None`] for
/// `None`, and typed errors for unknown modes. Closures are evaluated only for
/// the selected output.
///
/// The `scene` closure is the environment's own picture of itself, built by the single visual
/// owner from the environment's own parameters. That is why it is a closure over the environment
/// rather than an observation this function decodes: a retargeted environment must draw the
/// world it simulates, and only the environment knows its parameters. The stateless
/// name-and-observation function, [`crate::classic_control::scene_from_obs`], stays available for
/// consumers that have no environment to ask and draws the published defaults instead.
pub(crate) fn render_frame(
    render_mode: &RenderMode,
    env_name: &str,
    image_size: RenderSize,
    text: impl FnOnce() -> String,
    scene: impl FnOnce() -> GymnasiumResult<Scene>,
) -> GymnasiumResult<RenderOutput> {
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
        RenderMode::Other(mode) => Err(GymnasiumError::ValueError(format!(
            "{env_name} render mode '{mode}' is not supported",
        ))),
    }
}
