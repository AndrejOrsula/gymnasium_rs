use gymnasium_core::{EnvSpec, GymnasiumError, GymnasiumResult, InfoValue, RenderMode};
use rand::rngs::StdRng;
use std::collections::BTreeMap;

use crate::catalog::{AnyNativeFamilyEnv, NativeEnvCatalog, NativeEnvConfig};
use crate::cleanup;

/// Configuration for a deterministic text preview over Rust-native environments.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTextPreviewConfig {
    env_id: String,
    count: usize,
    seed: u64,
    focus: Option<usize>,
    params: BTreeMap<String, InfoValue>,
    options: BTreeMap<String, String>,
}

impl NativeTextPreviewConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            count: 1,
            seed: 0,
            focus: None,
            params: BTreeMap::new(),
            options: BTreeMap::new(),
        }
    }

    /// Construction-time parameter overrides applied to every previewed tile.
    #[must_use]
    pub fn with_params_map(mut self, params: BTreeMap<String, InfoValue>) -> Self {
        self.params = params;
        self
    }

    /// Construction-time parameter overrides carried by this config.
    #[must_use]
    pub const fn params(&self) -> &BTreeMap<String, InfoValue> {
        &self.params
    }

    crate::catalog::options::row_option_builders!();

    #[must_use]
    pub const fn with_count(mut self, count: usize) -> Self {
        self.count = count;
        self
    }

    #[must_use]
    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    #[must_use]
    pub const fn with_focus(mut self, focus: Option<usize>) -> Self {
        self.focus = focus;
        self
    }

    #[must_use]
    pub fn env_id(&self) -> &str {
        &self.env_id
    }

    #[must_use]
    pub const fn count(&self) -> usize {
        self.count
    }

    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    #[must_use]
    pub const fn focus(&self) -> Option<usize> {
        self.focus
    }

    fn validate(&self) -> GymnasiumResult<()> {
        if self.count == 0 {
            return Err(GymnasiumError::InvalidConfigError(
                "Native text preview requires count to be greater than zero".to_string(),
            ));
        }

        if let Some(focus) = self.focus
            && focus >= self.count
        {
            return Err(GymnasiumError::InvalidConfigError(format!(
                "Native text preview focus {focus} is outside the rendered grid of {} tile(s)",
                self.count,
            )));
        }

        Ok(())
    }
}

/// One rendered text frame plus terminal-grid presentation metadata.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeTextFrame {
    title: String,
    text: String,
    focused: bool,
}

impl NativeTextFrame {
    #[must_use]
    pub fn title(&self) -> &str {
        &self.title
    }

    #[must_use]
    pub fn text(&self) -> &str {
        &self.text
    }

    #[must_use]
    pub const fn focused(&self) -> bool {
        self.focused
    }
}

/// Deterministic text preview data for Rust-native terminal viewers.
#[derive(Clone, Debug, PartialEq)]
pub struct NativeTextPreview {
    spec: EnvSpec,
    frames: Vec<NativeTextFrame>,
}

impl NativeTextPreview {
    /// Renders `cfg.count()` tiles of `cfg.env_id()`. Tile `i` builds its own environment
    /// seeded `cfg.seed() + i` in text render mode, resets it, takes one sampled step, renders
    /// it, and closes it.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::InvalidConfigError`] if `cfg.count()` is zero, if
    /// `cfg.focus()` is not below `cfg.count()`, or if a tile seed overflows `u64`.
    /// Construction errors propagate from [`NativeEnvCatalog::make_family`] (including an
    /// unknown ID, a resident-only row, or a row that does not declare text rendering), and the
    /// reset, step, and text-render errors of each tile propagate. Each tile's environment is
    /// closed even on failure; a close failure is a
    /// [`GymnasiumError::EnvironmentOperationError`], or a
    /// [`GymnasiumError::PrimaryAndCleanupError`] if the tile had also failed.
    ///
    /// # Panics
    ///
    /// Panics if no tile was rendered. Validation rejects a zero `cfg.count()` first, so this
    /// does not happen.
    pub fn render(
        catalog: &NativeEnvCatalog,
        cfg: NativeTextPreviewConfig,
    ) -> GymnasiumResult<Self> {
        cfg.validate()?;

        let mut frames = Vec::with_capacity(cfg.count());
        let mut spec = None;

        for index in 0..cfg.count() {
            use rand::SeedableRng;

            let env_seed = cleanup::derive_seed(
                cfg.seed(),
                index,
                "Native text preview seed overflows u64 at tile",
            )?;
            let env = catalog.make_family(
                NativeEnvConfig::new(cfg.env_id())
                    .with_seed(env_seed)
                    .with_render_mode(RenderMode::Text)
                    .with_params_map(cfg.params().clone())
                    .with_options(cfg.options().clone()),
            )?;
            spec.get_or_insert_with(|| env.spec().clone());
            let frame = cleanup::run_with_cleanup(
                env,
                |env| {
                    let mut rng = StdRng::seed_from_u64(env_seed);
                    env.reset()?;
                    let step = env.step_sampled(&mut rng)?;
                    let mut text = env.render_text()?;
                    if step.terminated || step.truncated {
                        text.push_str("\n(done)");
                    }

                    Ok(NativeTextFrame {
                        title: format!("{} #{index}", env.spec().id()),
                        text,
                        focused: cfg.focus() == Some(index),
                    })
                },
                AnyNativeFamilyEnv::close,
            )?;
            frames.push(frame);
        }

        Ok(Self {
            spec: spec.expect("validated preview count constructs at least one environment"),
            frames,
        })
    }

    #[must_use]
    pub const fn spec(&self) -> &EnvSpec {
        &self.spec
    }

    #[must_use]
    pub fn frames(&self) -> &[NativeTextFrame] {
        &self.frames
    }

    #[must_use]
    pub fn into_text_frames(self) -> Vec<String> {
        self.frames.into_iter().map(|frame| frame.text).collect()
    }
}
