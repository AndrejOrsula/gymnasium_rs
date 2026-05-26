use crate::{GymnasiumError, Result};
use std::{any::Any, fmt::Display, str::FromStr};

/// Enum that represents the possible rendering modes.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum RenderMode {
    /// No rendering. Nothing is expected to be rendered and the output is ignored.
    #[default]
    None,
    /// Render to a human viewer. The environment should generally be rendered in
    /// an interactive window and the output is ignored.
    Human,
    /// Render to image. The environment should render to an image and return it as
    /// the output.
    Image,
    /// Render to text. The environment should produce a string and return it as the
    /// output.
    Text,
    /// Render to any other custom environment-specific format.
    Other(String),
}

impl RenderMode {
    pub fn to_string_py(&self) -> String {
        match self {
            Self::None => "".to_owned(),
            Self::Text => "ansi".to_owned(),
            Self::Image => "rgb_array".to_owned(),
            _ => format!("{self}"),
        }
    }
}

impl FromStr for RenderMode {
    type Err = ();
    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "" | "none" => Self::None,
            "human" => Self::Human,
            "image" | "rgb_array" => Self::Image,
            "text" | "ansi" => Self::Text,
            _ => Self::Other(s.to_string()),
        })
    }
}

impl Display for RenderMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Image => write!(f, "rgb_array"),
            Self::Text => write!(f, "ansi"),
            Self::Other(s) => write!(f, "{}", s.to_lowercase()),
            _ => write!(f, "{}", format!("{:?}", self).to_lowercase()),
        }
    }
}

/// Rendered output formats supported by the core environment contract.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RenderFrame {
    /// No render output.
    None,
    /// Human-readable ANSI/text output.
    Text(String),
    /// Packed RGB array in row-major `height x width x 3` order.
    RgbArray {
        data: Vec<u8>,
        width: usize,
        height: usize,
    },
}

impl RenderFrame {
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Creates an RGB render frame from packed `height x width x 3` bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the byte count does not match `width * height * 3`.
    pub fn rgb_array(data: Vec<u8>, width: usize, height: usize) -> Result<Self> {
        let expected_len = width
            .checked_mul(height)
            .and_then(|pixels| pixels.checked_mul(3))
            .ok_or_else(|| {
                GymnasiumError::ValueError("RGB render dimensions overflow".to_string())
            })?;
        if data.len() != expected_len {
            return Err(GymnasiumError::ValueError(format!(
                "RGB render byte length mismatch: expected {expected_len}, got {}",
                data.len()
            )));
        }
        Ok(Self::RgbArray {
            data,
            width,
            height,
        })
    }

    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::None | Self::RgbArray { .. } => None,
        }
    }

    #[must_use]
    pub const fn rgb_shape(&self) -> Option<(usize, usize, usize)> {
        match self {
            Self::RgbArray { width, height, .. } => Some((*width, *height, 3)),
            Self::None | Self::Text(_) => None,
        }
    }
}

/// Trait that abstracts the rendering of the environment output.
pub trait RenderOutput: Any {
    /// Access the concrete render output for consumers that need a typed representation.
    fn as_any(&self) -> &dyn Any;
}

impl<T> RenderOutput for T
where
    T: Any,
{
    fn as_any(&self) -> &dyn Any {
        self
    }
}
