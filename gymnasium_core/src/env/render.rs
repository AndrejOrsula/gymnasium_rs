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
    fn from_str(s: &str) -> Result<Self, Self::Err> {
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
