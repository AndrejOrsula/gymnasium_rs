use super::raster;
use crate::{GymnasiumError, Result};
use std::any;
use std::any::Any;
use std::fmt::{self, Display};
use std::result;
use std::str::FromStr;

/// Enum that represents the possible rendering modes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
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
    /// Render to a UI-agnostic normalized vector scene.
    Scene,
    /// Render to any other custom environment-specific format.
    Other(String),
}

impl RenderMode {
    /// Converts this mode to the corresponding Gymnasium Python render-mode name.
    #[must_use]
    pub fn to_string_py(&self) -> String {
        match self {
            Self::None => String::new(),
            Self::Text => "ansi".to_owned(),
            Self::Image => "rgb_array".to_owned(),
            Self::Scene => "scene".to_owned(),
            Self::Human | Self::Other(_) => format!("{self}"),
        }
    }
}

impl FromStr for RenderMode {
    type Err = ();
    fn from_str(s: &str) -> result::Result<Self, Self::Err> {
        Ok(match s.to_lowercase().as_str() {
            "" | "none" => Self::None,
            "human" => Self::Human,
            "image" | "rgb_array" => Self::Image,
            "text" | "ansi" => Self::Text,
            "scene" => Self::Scene,
            _ => Self::Other(s.to_string()),
        })
    }
}

impl Display for RenderMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("none"),
            Self::Human => f.write_str("human"),
            Self::Image => write!(f, "rgb_array"),
            Self::Text => write!(f, "ansi"),
            Self::Scene => write!(f, "scene"),
            // Gymnasium matches mode names case-sensitively, so a custom name keeps its case.
            Self::Other(s) => write!(f, "{s}"),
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
        /// Packed red, green, and blue channel bytes.
        data: Vec<u8>,
        /// Frame width in pixels.
        width: usize,
        /// Frame height in pixels.
        height: usize,
    },
}

impl RenderFrame {
    /// Returns whether this frame contains no render output.
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Wraps human-readable text as a render frame.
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

    /// Returns the text when this frame contains text output.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::None | Self::RgbArray { .. } => None,
        }
    }

    /// `(width, height, 3)` for an RGB frame. This is not numpy's `(height, width, 3)` array
    /// order; the pixel buffer itself is row-major, `height` rows of `width` pixels.
    #[must_use]
    pub const fn rgb_shape(&self) -> Option<(usize, usize, usize)> {
        match self {
            Self::RgbArray { width, height, .. } => Some((*width, *height, 3)),
            Self::None | Self::Text(_) => None,
        }
    }
}

/// Explicit adapter around a provider-specific render value.
///
/// The normal environment contract uses the typed [`RenderOutput`] variants. Providers that
/// cannot normalize a value yet must opt into this wrapper, which preserves the concrete Rust
/// type for a provider adapter without making every consumer probe arbitrary `Any` values.
pub struct OpaqueRenderOutput {
    value: Box<dyn Any>,
    type_name: &'static str,
}

impl OpaqueRenderOutput {
    /// Wrap one provider-specific render value.
    #[must_use]
    pub fn new<T: Any>(value: T) -> Self {
        Self {
            value: Box::new(value),
            type_name: any::type_name::<T>(),
        }
    }

    /// Concrete Rust type name recorded when the value was wrapped.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        self.type_name
    }

    /// Borrow the provider value when its concrete type is known.
    #[must_use]
    pub fn downcast_ref<T: Any>(&self) -> Option<&T> {
        self.value.downcast_ref()
    }

    /// Consume and downcast the provider value.
    ///
    /// Returns the original wrapper when the requested type does not match.
    ///
    /// # Errors
    ///
    /// Returns `Err(self)`, unchanged, when the wrapped value is not a `T`.
    pub fn downcast<T: Any>(self) -> result::Result<T, Self> {
        match self.value.downcast::<T>() {
            Ok(value) => Ok(*value),
            Err(value) => Err(Self {
                value,
                type_name: self.type_name,
            }),
        }
    }
}

impl fmt::Debug for OpaqueRenderOutput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("OpaqueRenderOutput")
            .field("type_name", &self.type_name)
            .finish_non_exhaustive()
    }
}

/// Typed rendering result returned by [`crate::Env::render`].
///
/// Normalized none, text, RGB, and scene values are explicit. [`Self::Opaque`] is a deliberate
/// provider-adapter escape hatch rather than a universal downcast contract.
#[derive(Debug)]
#[non_exhaustive]
pub enum RenderOutput {
    /// No render output, including human-mode calls whose output is displayed externally.
    None,
    /// Human-readable ANSI/text output.
    Text(String),
    /// Packed RGB bytes in row-major `height x width x 3` order.
    RgbArray {
        /// Pixel bytes, exactly `height * width * 3` of them.
        data: Vec<u8>,
        /// Image width in pixels.
        width: usize,
        /// Image height in pixels.
        height: usize,
    },
    /// UI-agnostic vector scene.
    Scene(Scene),
    /// Explicit provider-specific adapter value.
    Opaque(OpaqueRenderOutput),
}

impl RenderOutput {
    /// Returns whether this output contains no render value.
    #[must_use]
    pub const fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// Wraps human-readable text as typed render output.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self::Text(text.into())
    }

    /// Creates a typed packed RGB result after validating its byte length.
    ///
    /// # Errors
    ///
    /// Propagates [`GymnasiumError::ValueError`] from [`RenderFrame::rgb_array`] when
    /// `width * height * 3` overflows or differs from `data.len()`.
    pub fn rgb_array(data: Vec<u8>, width: usize, height: usize) -> Result<Self> {
        RenderFrame::rgb_array(data, width, height).map(Into::into)
    }

    /// Wraps a UI-agnostic scene as typed render output.
    #[must_use]
    pub const fn scene(scene: Scene) -> Self {
        Self::Scene(scene)
    }

    /// Wraps a provider-specific value for an explicit typed adapter.
    #[must_use]
    pub fn opaque<T: Any>(value: T) -> Self {
        Self::Opaque(OpaqueRenderOutput::new(value))
    }

    /// Returns the text when this output contains text.
    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            Self::None | Self::RgbArray { .. } | Self::Scene(_) | Self::Opaque(_) => None,
        }
    }

    /// Returns the scene when this output contains a scene.
    #[must_use]
    pub const fn as_scene(&self) -> Option<&Scene> {
        match self {
            Self::Scene(scene) => Some(scene),
            Self::None | Self::Text(_) | Self::RgbArray { .. } | Self::Opaque(_) => None,
        }
    }

    /// `(width, height, 3)` for an RGB frame. This is not numpy's `(height, width, 3)` array
    /// order; the pixel buffer itself is row-major, `height` rows of `width` pixels.
    #[must_use]
    pub const fn rgb_shape(&self) -> Option<(usize, usize, usize)> {
        match self {
            Self::RgbArray { width, height, .. } => Some((*width, *height, 3)),
            Self::None | Self::Text(_) | Self::Scene(_) | Self::Opaque(_) => None,
        }
    }

    /// Borrows the provider-specific value when its concrete type is `T`.
    #[must_use]
    pub fn opaque_ref<T: Any>(&self) -> Option<&T> {
        match self {
            Self::Opaque(value) => value.downcast_ref(),
            Self::None | Self::Text(_) | Self::RgbArray { .. } | Self::Scene(_) => None,
        }
    }

    /// Returns the stable kind label, or the wrapped concrete type name for opaque output.
    #[must_use]
    pub const fn kind_name(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Text(_) => "text",
            Self::RgbArray { .. } => "rgb_array",
            Self::Scene(_) => "scene",
            Self::Opaque(value) => value.type_name(),
        }
    }
}

impl From<RenderFrame> for RenderOutput {
    fn from(frame: RenderFrame) -> Self {
        match frame {
            RenderFrame::None => Self::None,
            RenderFrame::Text(text) => Self::Text(text),
            RenderFrame::RgbArray {
                data,
                width,
                height,
            } => Self::RgbArray {
                data,
                width,
                height,
            },
        }
    }
}

impl From<Scene> for RenderOutput {
    fn from(scene: Scene) -> Self {
        Self::Scene(scene)
    }
}

/// A normalized 2D drawing primitive for UI-agnostic environment rendering. All coordinates are in
/// a normalized space where x,y ∈ [-1, 1] (origin at center, +y up), so any frontend can map the
/// scene into its own pixel rect. Colors are straight RGBA bytes.
#[derive(Clone, Debug, PartialEq)]
pub enum Primitive {
    /// A straight stroke between two points.
    Line {
        /// Starting x coordinate in normalized scene units.
        x1: f32,
        /// Starting y coordinate in normalized scene units.
        y1: f32,
        /// Ending x coordinate in normalized scene units.
        x2: f32,
        /// Ending y coordinate in normalized scene units.
        y2: f32,
        /// Stroke width in normalized scene units.
        width: f32,
        /// Straight RGBA stroke color.
        color: [u8; 4],
    },
    /// A filled circle.
    Circle {
        /// Center x coordinate in normalized scene units.
        x: f32,
        /// Center y coordinate in normalized scene units.
        y: f32,
        /// Radius in normalized scene units.
        radius: f32,
        /// Straight RGBA fill color.
        color: [u8; 4],
    },
    /// An axis-aligned filled rectangle given by its center and size.
    Rect {
        /// Center x coordinate in normalized scene units.
        x: f32,
        /// Center y coordinate in normalized scene units.
        y: f32,
        /// Width in normalized scene units.
        width: f32,
        /// Height in normalized scene units.
        height: f32,
        /// Straight RGBA fill color.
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
        /// Ordered vertices in normalized scene coordinates.
        points: Vec<(f32, f32)>,
        /// Straight RGBA fill color.
        color: [u8; 4],
    },
}

/// A drawable snapshot of an environment: primitives painted back-to-front, plus an aspect-ratio
/// hint (width/height) so the frontend can letterbox without distorting.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    /// Drawing primitives ordered from back to front.
    pub primitives: Vec<Primitive>,
    /// Width divided by height, used by frontends to preserve the scene's proportions.
    pub aspect_ratio: f32,
}

impl Scene {
    /// Rasterize this scene into packed RGB bytes, with row zero at the top.
    ///
    /// The normalized scene coordinates use `[-1, 1]` with +y up. The scene is
    /// mapped without distortion into the largest centered rectangle matching
    /// `aspect_ratio`; pixels outside it use `background`. Invalid aspect ratios
    /// fall back to 1.0. Primitive dimensions (line width, circle radius, and
    /// rectangle dimensions) use normalized scene units. Polygons fill by the
    /// even-odd rule and their outline is stroked half a pixel wide, as in the
    /// terminal scene widget. Primitives are drawn back-to-front with
    /// straight-alpha source-over compositing; transparent, non-finite or
    /// non-positive-size primitives are skipped. Sampling uses pixel centers
    /// and does not apply antialiasing.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::ValueError`] if either dimension is zero, the
    /// packed RGB buffer size overflows `usize`, or that buffer cannot be
    /// allocated.
    pub fn rasterize(
        &self,
        width: usize,
        height: usize,
        background: [u8; 3],
    ) -> Result<RenderFrame> {
        raster::rasterize(self, width, height, background)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_mode_scene_round_trips() {
        assert_eq!("scene".parse::<RenderMode>(), Ok(RenderMode::Scene));
        assert_eq!(RenderMode::Scene.to_string(), "scene");
        assert_eq!(RenderMode::Scene.to_string_py(), "scene");
    }

    #[test]
    fn typed_render_output_accessors_cover_normalized_variants() {
        let text = RenderOutput::text("frame");
        assert_eq!(text.as_text(), Some("frame"));
        assert_eq!(text.kind_name(), "text");

        let rgb =
            RenderOutput::rgb_array(vec![0; 2 * 3 * 3], 3, 2).expect("RGB test frame is valid");
        assert_eq!(rgb.rgb_shape(), Some((3, 2, 3)));
        assert_eq!(rgb.kind_name(), "rgb_array");

        let scene = RenderOutput::scene(Scene {
            primitives: Vec::new(),
            aspect_ratio: 1.5,
        });
        assert_eq!(scene.as_scene().map(|scene| scene.aspect_ratio), Some(1.5));
        assert_eq!(scene.kind_name(), "scene");

        assert!(RenderOutput::rgb_array(vec![0; 5], 1, 2).is_err());
        assert!(RenderOutput::None.is_none());
    }

    #[test]
    fn opaque_render_output_requires_explicit_adapter_downcast() {
        let output = RenderOutput::opaque(vec![1_u8, 2, 3]);
        assert_eq!(output.opaque_ref::<Vec<u8>>(), Some(&vec![1, 2, 3]));
        assert!(output.opaque_ref::<String>().is_none());

        let RenderOutput::Opaque(output) = output else {
            panic!("opaque constructor must produce the opaque variant");
        };
        let output = output
            .downcast::<String>()
            .expect_err("render output rejects the requested String downcast");
        assert_eq!(
            output
                .downcast::<Vec<u8>>()
                .expect("render output carries the requested pixel type"),
            vec![1, 2, 3]
        );
    }
}
