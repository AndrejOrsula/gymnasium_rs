//! Private render-output conversion owner (see the seam map in [`super`]):
//! `RenderOutput` variants to Python objects — text, RGB `uint8` NumPy
//! arrays, scene/primitive dicts, opaque passthrough — and the per-worker
//! vector render tuple.

use gymnasium::{Primitive, RenderOutput, Scene};
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyDict, PyDictMethods, PyList, PyTuple};

use super::numpy::numpy_array_u8;

#[cfg(feature = "envs")]
pub(crate) fn render_to_py(py: Python<'_>, output: RenderOutput) -> PyResult<Py<PyAny>> {
    match output {
        RenderOutput::None => Ok(py.None()),
        RenderOutput::Text(text) => Ok(text.into_pyobject(py)?.into_any().unbind()),
        RenderOutput::RgbArray {
            data,
            width,
            height,
        } => numpy_array_u8(py, &[height, width, 3], data),
        RenderOutput::Scene(scene) => scene_to_py(py, scene),
        RenderOutput::Opaque(value) => match value.downcast::<Py<PyAny>>() {
            Ok(value) => Ok(value),
            Err(value) => Err(PyNotImplementedError::new_err(format!(
                "Unsupported opaque Rust render output type '{}'",
                value.type_name()
            ))),
        },
        _ => Err(PyNotImplementedError::new_err(
            "Unsupported future Rust render output variant",
        )),
    }
}

#[cfg(feature = "envs")]
fn scene_to_py(py: Python<'_>, scene: Scene) -> PyResult<Py<PyAny>> {
    let output = PyDict::new(py);
    output.set_item("aspect_ratio", scene.aspect_ratio)?;
    let primitives = scene
        .primitives
        .into_iter()
        .map(|primitive| primitive_to_py(py, primitive))
        .collect::<PyResult<Vec<_>>>()?;
    output.set_item("primitives", PyList::new(py, primitives)?)?;
    Ok(output.into_any().unbind())
}

#[cfg(feature = "envs")]
fn primitive_to_py(py: Python<'_>, primitive: Primitive) -> PyResult<Py<PyAny>> {
    let output = PyDict::new(py);
    match primitive {
        Primitive::Line {
            x1,
            y1,
            x2,
            y2,
            width,
            color,
        } => {
            output.set_item("type", "line")?;
            output.set_item("x1", x1)?;
            output.set_item("y1", y1)?;
            output.set_item("x2", x2)?;
            output.set_item("y2", y2)?;
            output.set_item("width", width)?;
            output.set_item("color", color.to_vec())?;
        }
        Primitive::Circle {
            x,
            y,
            radius,
            color,
        } => {
            output.set_item("type", "circle")?;
            output.set_item("x", x)?;
            output.set_item("y", y)?;
            output.set_item("radius", radius)?;
            output.set_item("color", color.to_vec())?;
        }
        Primitive::Rect {
            x,
            y,
            width,
            height,
            color,
        } => {
            output.set_item("type", "rect")?;
            output.set_item("x", x)?;
            output.set_item("y", y)?;
            output.set_item("width", width)?;
            output.set_item("height", height)?;
            output.set_item("color", color.to_vec())?;
        }
        Primitive::Polygon { points, color } => {
            output.set_item("type", "polygon")?;
            output.set_item("points", points)?;
            output.set_item("color", color.to_vec())?;
        }
    }
    Ok(output.into_any().unbind())
}

#[cfg(feature = "envs")]
pub(crate) fn vector_render_to_py(
    py: Python<'_>,
    outputs: Vec<RenderOutput>,
) -> PyResult<Py<PyAny>> {
    let rendered = outputs
        .into_iter()
        .map(|output| render_to_py(py, output))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, rendered)?.into_any().unbind())
}
