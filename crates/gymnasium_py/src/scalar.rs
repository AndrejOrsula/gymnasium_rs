//! Private scalar native-environment adapter owner: the [`NativeEnv`]
//! discrete/continuous dispatch state machine behind the Python-facing
//! `NativeEnv` extension class ([`PyNativeEnv`]), plus its `make_native_env`
//! construction seam (both the `envs` catalog-backed variant and the
//! non-`envs` unavailable stub).

#[cfg(feature = "envs")]
use gymnasium::Env;
use gymnasium::{EnvSpec, RenderMode};
#[cfg(feature = "envs")]
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::PyAny;

#[cfg(feature = "envs")]
use crate::convert::{
    box_space_f32_to_py, continuous_action_from_py, discrete_action_from_py, discrete_space_to_py,
    gymnasium_error_to_py, render_to_py, reset_to_py, step_to_py,
};
#[cfg(not(feature = "envs"))]
use crate::envs_unavailable_error;
use crate::modes::{metadata_to_py, parse_render_mode, render_mode_to_python};

#[cfg_attr(not(feature = "envs"), allow(dead_code))]
pub(crate) enum NativeEnv {
    #[cfg(feature = "envs")]
    Discrete(gymnasium::envs::AnyNativeEnv),
    #[cfg(feature = "envs")]
    Continuous(gymnasium::envs::AnyNativeContinuousEnv),
    #[cfg(not(feature = "envs"))]
    Unavailable,
}

#[pyclass(name = "NativeEnv", unsendable)]
pub(crate) struct PyNativeEnv {
    env_id: String,
    render_mode: RenderMode,
    spec: EnvSpec,
    inner: NativeEnv,
}

#[pymethods]
impl PyNativeEnv {
    #[new]
    #[pyo3(signature = (env_id, *, seed=None, render_mode=None))]
    fn new(env_id: &str, seed: Option<u64>, render_mode: Option<String>) -> PyResult<Self> {
        let render_mode = parse_render_mode(render_mode.as_deref())?;
        let (inner, spec) = make_native_env(env_id, seed, render_mode.clone())?;
        Ok(Self {
            env_id: spec.id().to_string(),
            render_mode,
            spec,
            inner,
        })
    }

    #[getter]
    fn env_id(&self) -> &str {
        &self.env_id
    }

    #[getter]
    fn render_mode(&self) -> Option<String> {
        render_mode_to_python(&self.render_mode)
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        metadata_to_py(py, &self.spec)
    }

    #[getter]
    fn action_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.action_space_py(py)
    }

    #[getter]
    fn observation_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.observation_space_py(py)
    }

    #[pyo3(signature = (*, seed=None))]
    fn reset(&mut self, py: Python<'_>, seed: Option<u64>) -> PyResult<Py<PyAny>> {
        if seed.is_some() {
            let (inner, spec) = make_native_env(&self.env_id, seed, self.render_mode.clone())?;
            self.spec = spec;
            self.inner = inner;
        }
        self.inner.reset_py(py)
    }

    fn step(&mut self, py: Python<'_>, action: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.inner.step_py(py, action)
    }

    fn render(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.render_py(py)
    }

    fn close(&mut self) -> PyResult<()> {
        self.inner.close_py()
    }
}

impl NativeEnv {
    fn action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => discrete_space_to_py(py, env.action_space()),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => box_space_f32_to_py(py, env.action_space()),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => box_space_f32_to_py(py, env.observation_space()),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => box_space_f32_to_py(py, env.observation_space()),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn reset_py(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                let reset = env.reset().map_err(gymnasium_error_to_py)?;
                reset_to_py(py, reset.observation, reset.info)
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                let reset = env.reset().map_err(gymnasium_error_to_py)?;
                reset_to_py(py, reset.observation, reset.info)
            }
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn step_py(&mut self, py: Python<'_>, action: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        {
            let _ = py;
            let _ = action;
        }
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                let action = discrete_action_from_py(action)?;
                let action = env.discrete_action(action).map_err(gymnasium_error_to_py)?;
                let step = env.step(action).map_err(gymnasium_error_to_py)?;
                step_to_py(
                    py,
                    step.observation,
                    step.reward,
                    step.terminated,
                    step.truncated,
                    step.info,
                )
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                let action = continuous_action_from_py(action)?;
                let action = env
                    .continuous_action(action)
                    .map_err(gymnasium_error_to_py)?;
                let step = env.step(action).map_err(gymnasium_error_to_py)?;
                step_to_py(
                    py,
                    step.observation,
                    step.reward,
                    step.terminated,
                    step.truncated,
                    step.info,
                )
            }
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn render_py(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => render_to_py(py, env.render().map_err(gymnasium_error_to_py)?),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => render_to_py(py, env.render().map_err(gymnasium_error_to_py)?),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn close_py(&mut self) -> PyResult<()> {
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => env.close().map_err(gymnasium_error_to_py),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => env.close().map_err(gymnasium_error_to_py),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }
}

#[cfg(feature = "envs")]
pub(crate) fn make_native_env(
    env_id: &str,
    seed: Option<u64>,
    render_mode: RenderMode,
) -> PyResult<(NativeEnv, EnvSpec)> {
    let catalog = gymnasium::envs::NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
    let spec = catalog.spec(env_id).map_err(gymnasium_error_to_py)?.clone();

    // Render-mode support is validated by the catalog's construction owner
    // against the registered spec; unsupported modes fail before construction
    // and surface as Python ValueError.
    let descriptor = catalog.descriptor(env_id).map_err(gymnasium_error_to_py)?;
    let cfg = gymnasium::envs::NativeEnvConfig::new(env_id)
        .with_optional_seed(seed)
        .with_render_mode(render_mode);
    let env = match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => {
            NativeEnv::Discrete(catalog.make_discrete(cfg).map_err(gymnasium_error_to_py)?)
        }
        gymnasium::envs::NativeActionKind::Continuous => NativeEnv::Continuous(
            catalog
                .make_continuous(cfg)
                .map_err(gymnasium_error_to_py)?,
        ),
        _ => {
            return Err(PyNotImplementedError::new_err(format!(
                "Native action family '{}' is not supported",
                descriptor.action_kind().as_str()
            )));
        }
    };
    Ok((env, spec))
}

#[cfg(not(feature = "envs"))]
pub(crate) fn make_native_env(
    _env_id: &str,
    _seed: Option<u64>,
    _render_mode: RenderMode,
) -> PyResult<(NativeEnv, EnvSpec)> {
    Err(envs_unavailable_error())
}
