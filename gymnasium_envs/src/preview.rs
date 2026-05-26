use gymnasium_core::{
    space::SpaceSampleUniform, Env, EnvSpec, GymnasiumError, GymnasiumResult, RenderMode,
};
use rand::SeedableRng;

use crate::{
    catalog::{NativeEnvCatalog, NativeEnvConfig},
    classic_control::DiscreteAction,
};

/// Configuration for a deterministic text preview over Rust-native environments.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NativeTextPreviewConfig {
    env_id: String,
    count: usize,
    seed: u64,
    focus: Option<usize>,
}

impl NativeTextPreviewConfig {
    #[must_use]
    pub fn new(env_id: impl Into<String>) -> Self {
        Self {
            env_id: env_id.into(),
            count: 1,
            seed: 0,
            focus: None,
        }
    }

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

        if let Some(focus) = self.focus {
            if focus >= self.count {
                return Err(GymnasiumError::InvalidConfigError(format!(
                    "Native text preview focus {focus} is outside the rendered grid of {} tile(s)",
                    self.count,
                )));
            }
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
    pub fn render(
        catalog: &NativeEnvCatalog,
        cfg: NativeTextPreviewConfig,
    ) -> GymnasiumResult<Self> {
        cfg.validate()?;

        let spec = catalog.spec(cfg.env_id())?.clone();
        let mut frames = Vec::with_capacity(cfg.count());

        for index in 0..cfg.count() {
            let env_seed = cfg.seed().checked_add(index as u64).ok_or_else(|| {
                GymnasiumError::InvalidConfigError(format!(
                    "Native text preview seed overflows u64 at tile {index}",
                ))
            })?;
            let mut env = catalog.make(
                NativeEnvConfig::new(cfg.env_id())
                    .with_seed(env_seed)
                    .with_render_mode(RenderMode::Text),
            )?;
            let mut rng = rand::rngs::SmallRng::seed_from_u64(env_seed);
            env.reset()?;
            let action: DiscreteAction = env.action_space().sample(&mut rng)?;
            let step = env.step(action)?;
            let mut text = env.render_text()?;
            if step.terminated || step.truncated {
                text.push_str("\n(done)");
            }
            env.close()?;

            frames.push(NativeTextFrame {
                title: format!("{} #{index}", spec.id()),
                text,
                focused: cfg.focus() == Some(index),
            });
        }

        Ok(Self { spec, frames })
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
