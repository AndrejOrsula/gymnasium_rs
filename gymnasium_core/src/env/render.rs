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

/// A normalized 2D drawing primitive for UI-agnostic environment rendering. All coordinates are in
/// a normalized space where x,y ∈ [-1, 1] (origin at center, +y up), so any frontend can map the
/// scene into its own pixel rect. Colors are straight RGBA bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum Primitive {
    Line {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        width: f32,
        color: [u8; 4],
    },
    Circle {
        x: f32,
        y: f32,
        radius: f32,
        color: [u8; 4],
    },
    Rect {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        color: [u8; 4],
    }, // (x,y)=center
    /// A filled polygon given as an ordered list of `(x, y)` vertices. **Point lists are not
    /// guaranteed convex** — for example, the classic-control MountainCar hill (see
    /// `gymnasium_envs::classic_control::scene::mountain_car_scene`) is a sine-shaped valley
    /// emitted as a single concave `Polygon`. Consumers must fill with a rule that supports
    /// concave polygons (e.g. even-odd or nonzero winding), which any standard 2D vector
    /// renderer (canvas, SVG, most GUI toolkits) supports out of the box; assuming convex-only
    /// fill (e.g. a naive triangle fan) will render these shapes incorrectly.
    Polygon {
        points: Vec<(f32, f32)>,
        color: [u8; 4],
    },
}

/// A drawable snapshot of an environment: primitives painted back-to-front, plus an aspect-ratio
/// hint (width/height) so the frontend can letterbox without distorting.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub primitives: Vec<Primitive>,
    pub aspect_ratio: f32,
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
