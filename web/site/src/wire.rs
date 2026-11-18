//! Flat encodings the page reads: packed scenes and the parameter schema as JSON.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use gymnasium::{ParamSchema, Primitive, Scene};

/// Packed primitive tags; see [`pack_scene`].
/// Tag used for line primitives in the packed scene format.
pub const TAG_LINE: f32 = 0.0;
/// Tag used for circle primitives in the packed scene format.
pub const TAG_CIRCLE: f32 = 1.0;
/// Tag used for rectangle primitives in the packed scene format.
pub const TAG_RECT: f32 = 2.0;
/// Tag used for polygon primitives in the packed scene format.
pub const TAG_POLYGON: f32 = 3.0;

/// Append `scene` to `out` as `[count, primitive...]`, where each primitive is its tag followed by
/// its fields and then its RGBA colour as four `0..=255` values:
///
/// - line: `0, x1, y1, x2, y2, width, r, g, b, a`
/// - circle: `1, x, y, radius, r, g, b, a`
/// - rect: `2, x, y, width, height, r, g, b, a` (centre and full size)
/// - polygon: `3, n, x1, y1, ..., xn, yn, r, g, b, a` (possibly concave)
///
/// Coordinates stay in the Scene's normalized `[-1, 1]` space with +y up.
pub fn pack_scene(scene: &Scene, out: &mut Vec<f32>) {
    out.push(scene.primitives.len() as f32);
    for primitive in &scene.primitives {
        let color = match primitive {
            Primitive::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => {
                out.extend([TAG_LINE, *x1, *y1, *x2, *y2, *width]);
                color
            }
            Primitive::Circle {
                x,
                y,
                radius,
                color,
            } => {
                out.extend([TAG_CIRCLE, *x, *y, *radius]);
                color
            }
            Primitive::Rect {
                x,
                y,
                width,
                height,
                color,
            } => {
                out.extend([TAG_RECT, *x, *y, *width, *height]);
                color
            }
            Primitive::Polygon { points, color } => {
                out.extend([TAG_POLYGON, points.len() as f32]);
                out.extend(points.iter().flat_map(|(x, y)| [*x, *y]));
                color
            }
        };
        out.extend(color.map(f32::from));
    }
}

/// Append `value` as a JSON string literal, escaping quotes, backslashes and control characters.
pub(crate) fn json_string(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            ch if u32::from(ch) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(ch));
            }
            ch => out.push(ch),
        }
    }
    out.push('"');
}

pub(crate) fn options_json(options: &BTreeMap<String, String>) -> String {
    let mut out = String::from("{");
    for (index, (name, value)) in options.iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        json_string(&mut out, name);
        out.push(':');
        json_string(&mut out, value);
    }
    out.push('}');
    out
}

fn json_number(out: &mut String, value: f64) {
    if value.is_finite() {
        let _ = write!(out, "{value}");
    } else {
        out.push_str("null");
    }
}

/// The published parameter schema as JSON for the page's controls.
#[must_use]
pub fn schema_json(schema: ParamSchema) -> String {
    let mut out = String::from("[");
    for (index, field) in schema.fields().iter().enumerate() {
        if index > 0 {
            out.push(',');
        }
        out.push_str("{\"name\":");
        json_string(&mut out, field.name);
        out.push_str(",\"kind\":");
        json_string(&mut out, field.kind.as_str());
        out.push_str(",\"mutability\":");
        json_string(&mut out, field.mutability.as_str());
        out.push_str(",\"scale\":");
        json_string(&mut out, field.scale.as_str());
        out.push_str(",\"doc\":");
        json_string(&mut out, field.doc);
        for (key, value) in [
            ("default", field.default),
            ("domain_low", field.domain.0),
            ("domain_high", field.domain.1),
            ("range_low", field.default_range.0),
            ("range_high", field.default_range.1),
        ] {
            let _ = write!(out, ",\"{key}\":");
            json_number(&mut out, value);
        }
        out.push('}');
    }
    out.push(']');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DemoEnvironment, ENVIRONMENTS, Swarm};

    #[test]
    fn schema_json_is_well_formed_for_every_environment() {
        for &DemoEnvironment { short, .. } in ENVIRONMENTS {
            let swarm = Swarm::try_new(short, 1, 0)
                .expect("listed environment should construct for schema serialization");
            let json = schema_json(swarm.schema());
            assert!(json.starts_with('[') && json.ends_with(']'), "{json}");
            assert_eq!(
                json.matches("\"name\":").count(),
                swarm.schema().len(),
                "{short}"
            );
        }
    }
}
