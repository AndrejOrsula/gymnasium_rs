//! Python extension for exposing Rust `gymnasium_rs` environments.
#![cfg(feature = "python")]

#[cfg(feature = "envs")]
use gymnasium::{
    space::{BoxBounds, BoxSpace, DiscreteSpace},
    Env, GymnasiumError, Info, InfoValue, Primitive, RenderOutput, Scene,
    VectorEnv as RustVectorEnv, VectorInfo, VectorStepReturn, VectorWorkerStepKind,
};
use gymnasium::{EnvSpec, RenderMode, VectorAutoResetMode, VectorResetOptions};
#[cfg(feature = "envs")]
use pyo3::exceptions::{PyImportError, PyNotImplementedError, PyTypeError};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::{
        PyAny, PyAnyMethods, PyBool, PyDict, PyDictMethods, PyList, PyListMethods, PyModule,
        PyModuleMethods, PyTuple, PyTupleMethods,
    },
};
use std::str::FromStr;

#[cfg(feature = "envs")]
type ClassicObservation = gymnasium::envs::classic_control::Observation;

#[cfg_attr(not(feature = "envs"), allow(dead_code))]
enum NativeEnv {
    #[cfg(feature = "envs")]
    Discrete(gymnasium::envs::AnyNativeEnv),
    #[cfg(feature = "envs")]
    Continuous(gymnasium::envs::AnyNativeContinuousEnv),
    #[cfg(not(feature = "envs"))]
    Unavailable,
}

#[cfg_attr(not(feature = "envs"), allow(dead_code))]
enum NativeVecEnv {
    #[cfg(feature = "envs")]
    Discrete(gymnasium::envs::AnyNativeVectorEnv),
    #[cfg(feature = "envs")]
    Continuous(gymnasium::envs::AnyNativeContinuousVectorEnv),
    #[cfg(not(feature = "envs"))]
    Unavailable,
}

#[pyclass(name = "NativeEnv", unsendable)]
struct PyNativeEnv {
    env_id: String,
    render_mode: RenderMode,
    spec: EnvSpec,
    inner: NativeEnv,
}

#[pyclass(name = "NativeVectorEnv", unsendable)]
struct PyNativeVectorEnv {
    env_id: String,
    num_envs: usize,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    spec: EnvSpec,
    inner: NativeVecEnv,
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

#[pymethods]
impl PyNativeVectorEnv {
    #[new]
    #[pyo3(signature = (env_id, num_envs, *, seed=None, render_mode=None, auto_reset_mode="next_step"))]
    fn new(
        env_id: &str,
        num_envs: usize,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<String>,
        auto_reset_mode: &str,
    ) -> PyResult<Self> {
        let render_mode = parse_render_mode(render_mode.as_deref())?;
        let auto_reset_mode = parse_auto_reset_mode(auto_reset_mode)?;
        let seeds = parse_vector_seed(seed, num_envs)?;
        let (inner, spec) = make_native_vector_env(
            env_id,
            num_envs,
            seeds,
            render_mode.clone(),
            auto_reset_mode,
        )?;
        Ok(Self {
            env_id: spec.id().to_string(),
            num_envs,
            render_mode,
            auto_reset_mode,
            spec,
            inner,
        })
    }

    #[getter]
    fn env_id(&self) -> &str {
        &self.env_id
    }

    #[getter]
    const fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn render_mode(&self) -> Option<String> {
        render_mode_to_python(&self.render_mode)
    }

    #[getter]
    fn auto_reset_mode(&self) -> &'static str {
        self.auto_reset_mode.as_str()
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        metadata_to_py(py, &self.spec)
    }

    #[getter]
    fn single_action_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.single_action_space_py(py)
    }

    #[getter]
    fn single_observation_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.single_observation_space_py(py)
    }

    #[getter]
    fn action_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.action_space_py(py)
    }

    #[getter]
    fn observation_space(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.observation_space_py(py)
    }

    #[pyo3(signature = (*, seed=None, reset_mask=None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        seed: Option<&Bound<'_, PyAny>>,
        reset_mask: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let seeds = parse_vector_seed(seed, self.num_envs)?;
        let reset_mask = parse_reset_mask(reset_mask, self.num_envs)?;
        let mut options = VectorResetOptions::new();
        if let Some(reset_mask) = reset_mask {
            options = options.with_reset_mask(reset_mask);
        }
        if let Some(seeds) = seeds {
            options = options.with_worker_seeds(seeds);
        }
        self.inner.reset_py(py, options)
    }

    fn step(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.inner.step_py(py, actions)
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

impl NativeVecEnv {
    fn single_action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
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

    fn single_observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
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

    fn action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                multi_discrete_space_to_py(py, env.action_space(), env.num_envs())
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                batched_box_space_f32_to_py(py, env.action_space(), env.num_envs())
            }
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        let _ = py;
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                batched_box_space_f32_to_py(py, env.observation_space(), env.num_envs())
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                batched_box_space_f32_to_py(py, env.observation_space(), env.num_envs())
            }
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn reset_py(&mut self, py: Python<'_>, options: VectorResetOptions) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        {
            let _ = py;
            let _ = options;
        }

        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                let reset = env.reset(options).map_err(gymnasium_error_to_py)?;
                vector_reset_to_py(py, reset.observations, reset.infos)
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                let reset = env.reset(options).map_err(gymnasium_error_to_py)?;
                vector_reset_to_py(py, reset.observations, reset.infos)
            }
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => Err(envs_unavailable_error()),
        }
    }

    fn step_py(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        {
            let _ = py;
            let _ = actions;
        }
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => {
                let actions = discrete_actions_from_py(actions, env.num_envs())?;
                let actions = batched_discrete_actions(actions, env.num_envs())?;
                let step = env.step(actions).map_err(gymnasium_error_to_py)?;
                vector_step_to_py(py, step, env.num_envs())
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                let actions = continuous_actions_from_py(actions, env.num_envs())?;
                let actions = batched_continuous_actions(actions, env.num_envs())?;
                let step = env.step(actions).map_err(gymnasium_error_to_py)?;
                vector_step_to_py(py, step, env.num_envs())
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
            Self::Discrete(env) => {
                vector_render_to_py(py, env.render().map_err(gymnasium_error_to_py)?)
            }
            #[cfg(feature = "envs")]
            Self::Continuous(env) => {
                vector_render_to_py(py, env.render().map_err(gymnasium_error_to_py)?)
            }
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

#[pyfunction]
fn available_env_ids() -> PyResult<Vec<String>> {
    #[cfg(feature = "envs")]
    {
        let catalog = gymnasium::envs::NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
        Ok(catalog.ids().into_iter().map(str::to_string).collect())
    }

    #[cfg(not(feature = "envs"))]
    Ok(Vec::new())
}

#[pyfunction]
fn has_envs() -> bool {
    cfg!(feature = "envs")
}

#[pymodule]
fn gymnasium_rs(_py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNativeEnv>()?;
    module.add_class::<PyNativeVectorEnv>()?;
    module.add_function(wrap_pyfunction!(available_env_ids, module)?)?;
    module.add_function(wrap_pyfunction!(has_envs, module)?)?;
    module.add("HAS_ENVS", cfg!(feature = "envs"))?;
    module.add(
        "__all__",
        [
            "NativeEnv",
            "NativeVectorEnv",
            "available_env_ids",
            "has_envs",
            "HAS_ENVS",
        ],
    )?;
    Ok(())
}

#[cfg(feature = "envs")]
fn make_native_env(
    env_id: &str,
    seed: Option<u64>,
    render_mode: RenderMode,
) -> PyResult<(NativeEnv, EnvSpec)> {
    let catalog = gymnasium::envs::NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
    let spec = catalog.spec(env_id).map_err(gymnasium_error_to_py)?.clone();
    ensure_render_mode_supported(&spec, &render_mode)?;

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
fn make_native_env(
    _env_id: &str,
    _seed: Option<u64>,
    _render_mode: RenderMode,
) -> PyResult<(NativeEnv, EnvSpec)> {
    Err(envs_unavailable_error())
}

#[cfg(feature = "envs")]
fn make_native_vector_env(
    env_id: &str,
    num_envs: usize,
    seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
) -> PyResult<(NativeVecEnv, EnvSpec)> {
    if num_envs == 0 {
        return Err(PyValueError::new_err(
            "NativeVectorEnv requires num_envs to be greater than zero",
        ));
    }

    let catalog = gymnasium::envs::NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
    let spec = catalog.spec(env_id).map_err(gymnasium_error_to_py)?.clone();
    ensure_render_mode_supported(&spec, &render_mode)?;

    let seeds = seeds.unwrap_or_else(|| vec![None; num_envs]);
    if seeds.len() != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector seed list must contain exactly {num_envs} entries, got {}",
            seeds.len()
        )));
    }

    let descriptor = catalog.descriptor(env_id).map_err(gymnasium_error_to_py)?;
    let cfg = gymnasium::envs::NativeVectorEnvConfig::new(env_id, num_envs)
        .with_worker_seeds(seeds)
        .with_render_mode(render_mode)
        .with_auto_reset_mode(auto_reset_mode);
    let env = match descriptor.action_kind() {
        gymnasium::envs::NativeActionKind::Discrete => NativeVecEnv::Discrete(
            catalog
                .make_discrete_vector(cfg)
                .map_err(gymnasium_error_to_py)?,
        ),
        gymnasium::envs::NativeActionKind::Continuous => NativeVecEnv::Continuous(
            catalog
                .make_continuous_vector(cfg)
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
fn make_native_vector_env(
    _env_id: &str,
    _num_envs: usize,
    _seeds: Option<Vec<Option<u64>>>,
    _render_mode: RenderMode,
    _auto_reset_mode: VectorAutoResetMode,
) -> PyResult<(NativeVecEnv, EnvSpec)> {
    Err(envs_unavailable_error())
}

#[cfg(not(feature = "envs"))]
fn envs_unavailable_error() -> PyErr {
    PyRuntimeError::new_err(
        "Rust-native environments are unavailable because gymnasium_rs was built without the 'envs' feature",
    )
}

#[cfg(feature = "envs")]
fn ensure_render_mode_supported(spec: &EnvSpec, render_mode: &RenderMode) -> PyResult<()> {
    if matches!(render_mode, RenderMode::None) || spec.render_modes().contains(render_mode) {
        return Ok(());
    }

    let requested = render_mode_to_python(render_mode).unwrap_or_else(|| "None".to_string());
    let supported = spec
        .render_modes()
        .iter()
        .filter_map(render_mode_to_python)
        .collect::<Vec<_>>();
    Err(PyValueError::new_err(format!(
        "Render mode '{requested}' is not supported by '{}'; supported modes: {supported:?}",
        spec.id()
    )))
}

fn parse_render_mode(render_mode: Option<&str>) -> PyResult<RenderMode> {
    render_mode
        .map_or(Ok(RenderMode::None), RenderMode::from_str)
        .map_err(|()| PyValueError::new_err("Invalid render mode"))
}

fn parse_auto_reset_mode(mode: &str) -> PyResult<VectorAutoResetMode> {
    match mode {
        "next_step" | "next-step" | "NextStep" | "NEXT_STEP" => Ok(VectorAutoResetMode::NextStep),
        "same_step" | "same-step" | "SameStep" | "SAME_STEP" => Ok(VectorAutoResetMode::SameStep),
        "disabled" | "Disabled" | "DISABLED" => Ok(VectorAutoResetMode::Disabled),
        other => Err(PyValueError::new_err(format!(
            "Invalid vector auto_reset_mode '{other}'; expected next_step, same_step, or disabled"
        ))),
    }
}

fn render_mode_to_python(render_mode: &RenderMode) -> Option<String> {
    match render_mode {
        RenderMode::None => None,
        RenderMode::Human => Some("human".to_string()),
        RenderMode::Image => Some("rgb_array".to_string()),
        RenderMode::Text => Some("ansi".to_string()),
        RenderMode::Scene => Some("scene".to_string()),
        RenderMode::Other(mode) => Some(mode.clone()),
    }
}

fn metadata_to_py(py: Python<'_>, spec: &EnvSpec) -> PyResult<Py<PyAny>> {
    let metadata = PyDict::new(py);
    let render_modes = spec
        .render_modes()
        .iter()
        .filter_map(render_mode_to_python)
        .collect::<Vec<_>>();
    metadata.set_item("render_modes", render_modes)?;
    metadata.set_item("gymnasium_rs_id", spec.id())?;
    metadata.set_item("entry_point", spec.entry_point())?;
    if let Some(provider) = spec.provider() {
        metadata.set_item("provider", provider)?;
    }
    Ok(metadata.into_any().unbind())
}

fn parse_vector_seed(
    seed: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
) -> PyResult<Option<Vec<Option<u64>>>> {
    let Some(seed) = seed else {
        return Ok(None);
    };
    if seed.is_none() {
        return Ok(None);
    }

    if seed.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(
            "Vector seed must be an int, list of ints/None, or None; booleans are not seeds",
        ));
    }

    if let Ok(base_seed) = seed.extract::<u64>() {
        let seeds = (0..num_envs)
            .map(|worker_index| {
                base_seed.checked_add(worker_index as u64).ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "Vector seed overflows u64 when adding worker index {worker_index}"
                    ))
                })
            })
            .map(|seed| seed.map(Some))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Some(seeds));
    }

    if let Ok(list) = seed.cast::<PyList>() {
        return parse_seed_sequence(list.len(), num_envs, |index| list.get_item(index)).map(Some);
    }

    if let Ok(tuple) = seed.cast::<PyTuple>() {
        return parse_seed_sequence(tuple.len(), num_envs, |index| tuple.get_item(index)).map(Some);
    }

    Err(PyValueError::new_err(format!(
        "Vector seed must be an int, list of ints/None, or None, got {}",
        seed.get_type().name()?
    )))
}

fn parse_seed_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<Option<u64>>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector seed list must contain exactly {num_envs} entries, got {len}",
        )));
    }

    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            if item.is_none() {
                return Ok(None);
            }
            if item.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Vector seed at index {index} must be an int or None, got bool",
                )));
            }
            item.extract::<u64>().map(Some).map_err(|_| {
                PyValueError::new_err(format!(
                    "Vector seed at index {index} must be an int or None, got {}",
                    item.get_type()
                        .name()
                        .map(|name| name.to_string())
                        .unwrap_or_else(|_| "<unknown>".to_string())
                ))
            })
        })
        .collect()
}

fn parse_reset_mask(
    reset_mask: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
) -> PyResult<Option<Vec<bool>>> {
    let Some(reset_mask) = reset_mask else {
        return Ok(None);
    };
    if reset_mask.is_none() {
        return Ok(None);
    }

    if let Ok(list) = reset_mask.cast::<PyList>() {
        return parse_bool_sequence(list.len(), num_envs, |index| list.get_item(index)).map(Some);
    }

    if let Ok(tuple) = reset_mask.cast::<PyTuple>() {
        return parse_bool_sequence(tuple.len(), num_envs, |index| tuple.get_item(index)).map(Some);
    }

    if reset_mask.hasattr("tolist")? {
        let value = reset_mask.call_method0("tolist")?;
        return parse_reset_mask(Some(&value), num_envs);
    }

    Err(PyValueError::new_err(format!(
        "reset_mask must be a boolean sequence with length {num_envs}, got {}",
        reset_mask.get_type().name()?
    )))
}

fn parse_bool_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<bool>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "reset_mask must contain exactly {num_envs} entries, got {len}",
        )));
    }

    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            item.extract::<bool>().map_err(|_| {
                PyValueError::new_err(format!(
                    "reset_mask entry {index} must be bool, got {}",
                    item.get_type()
                        .name()
                        .map(|name| name.to_string())
                        .unwrap_or_else(|_| "<unknown>".to_string())
                ))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn reset_to_py(
    py: Python<'_>,
    observation: gymnasium::envs::classic_control::Observation,
    info: Info,
) -> PyResult<Py<PyAny>> {
    let observation = observation_to_py(py, observation)?;
    let info = info_to_py(py, info)?;
    Ok(PyTuple::new(py, [observation, info])?.into_any().unbind())
}

#[cfg(feature = "envs")]
fn step_to_py(
    py: Python<'_>,
    observation: gymnasium::envs::classic_control::Observation,
    reward: f32,
    terminated: bool,
    truncated: bool,
    info: Info,
) -> PyResult<Py<PyAny>> {
    let observation = observation_to_py(py, observation)?;
    let reward = reward.into_pyobject(py)?.into_any().unbind();
    let terminated = terminated.into_pyobject(py)?.to_owned().into_any().unbind();
    let truncated = truncated.into_pyobject(py)?.to_owned().into_any().unbind();
    let info = info_to_py(py, info)?;
    Ok(
        PyTuple::new(py, [observation, reward, terminated, truncated, info])?
            .into_any()
            .unbind(),
    )
}

#[cfg(feature = "envs")]
fn vector_reset_to_py(
    py: Python<'_>,
    observations: gymnasium::envs::classic_control::Observation,
    infos: VectorInfo,
) -> PyResult<Py<PyAny>> {
    let observations = observation_to_py(py, observations)?;
    let infos = vector_info_to_py(py, &infos)?;
    Ok(PyTuple::new(py, [observations, infos])?.into_any().unbind())
}

#[cfg(feature = "envs")]
fn vector_step_to_py<V>(
    py: Python<'_>,
    step: VectorStepReturn<V>,
    expected_num_envs: usize,
) -> PyResult<Py<PyAny>>
where
    V: RustVectorEnv<DType = f32, BatchedTensorLike = ClassicObservation, RewardType = f32>,
{
    let infos = vector_step_info_to_py(py, &step, expected_num_envs)?;
    let observations = observation_to_py(py, step.observations)?;
    let rewards = numpy_array_f32(py, &[step.rewards.len()], step.rewards)?;
    let terminations = numpy_array_bool(py, &[step.terminations.len()], step.terminations)?;
    let truncations = numpy_array_bool(py, &[step.truncations.len()], step.truncations)?;

    Ok(PyTuple::new(
        py,
        [observations, rewards, terminations, truncations, infos],
    )?
    .into_any()
    .unbind())
}

#[cfg(feature = "envs")]
fn observation_to_py(
    py: Python<'_>,
    observation: gymnasium::envs::classic_control::Observation,
) -> PyResult<Py<PyAny>> {
    use gymnasium::TensorLike;

    let shape = observation.shape().to_vec();
    let data = observation.to_vec().map_err(gymnasium_error_to_py)?;
    numpy_array_f32(py, &shape, data)
}

#[cfg(feature = "envs")]
fn discrete_space_to_py(py: Python<'_>, space: &DiscreteSpace) -> PyResult<Py<PyAny>> {
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let discrete = spaces.getattr("Discrete")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("start", space.start())?;
    Ok(discrete
        .call((space.end() - space.start(),), Some(&kwargs))?
        .unbind())
}

#[cfg(feature = "envs")]
fn multi_discrete_space_to_py(
    py: Python<'_>,
    space: &DiscreteSpace,
    num_envs: usize,
) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let multi_discrete = spaces.getattr("MultiDiscrete")?;
    let n = space.end() - space.start();
    let nvec = vec![n; num_envs];
    let start = vec![space.start(); num_envs];
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("int64")?)?;
    kwargs.set_item("start", start)?;
    Ok(multi_discrete.call((nvec,), Some(&kwargs))?.unbind())
}

#[cfg(feature = "envs")]
fn box_space_f32_to_py(py: Python<'_>, space: &BoxSpace<f32>) -> PyResult<Py<PyAny>> {
    let shape = space.shape();
    let num_elements = shape.iter().try_fold(1_usize, |total, dim| {
        total.checked_mul(*dim).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Box space shape element count overflows usize: {shape:?}"
            ))
        })
    })?;
    let (low, high) = match space.bounds() {
        BoxBounds::Identical((low, high)) => (vec![*low; num_elements], vec![*high; num_elements]),
        BoxBounds::Independent(bounds) => {
            let low = bounds.iter().map(|(low, _)| *low).collect::<Vec<_>>();
            let high = bounds.iter().map(|(_, high)| *high).collect::<Vec<_>>();
            (low, high)
        }
    };

    let low = numpy_array_f32(py, shape, low)?;
    let high = numpy_array_f32(py, shape, high)?;
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let box_space = spaces.getattr("Box")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    Ok(box_space.call((low, high), Some(&kwargs))?.unbind())
}

#[cfg(feature = "envs")]
fn batched_box_space_f32_to_py(
    py: Python<'_>,
    space: &BoxSpace<f32>,
    num_envs: usize,
) -> PyResult<Py<PyAny>> {
    let single_shape = space.shape();
    let single_elements = single_shape.iter().try_fold(1_usize, |total, dim| {
        total.checked_mul(*dim).ok_or_else(|| {
            PyValueError::new_err(format!(
                "Box space shape element count overflows usize: {single_shape:?}"
            ))
        })
    })?;
    let num_elements = single_elements.checked_mul(num_envs).ok_or_else(|| {
        PyValueError::new_err(format!(
            "Batched Box space element count overflows usize: num_envs={num_envs}, shape={single_shape:?}"
        ))
    })?;
    let (single_low, single_high) = match space.bounds() {
        BoxBounds::Identical((low, high)) => {
            (vec![*low; single_elements], vec![*high; single_elements])
        }
        BoxBounds::Independent(bounds) => {
            let low = bounds.iter().map(|(low, _)| *low).collect::<Vec<_>>();
            let high = bounds.iter().map(|(_, high)| *high).collect::<Vec<_>>();
            (low, high)
        }
    };

    let mut low = Vec::with_capacity(num_elements);
    let mut high = Vec::with_capacity(num_elements);
    for _ in 0..num_envs {
        low.extend_from_slice(&single_low);
        high.extend_from_slice(&single_high);
    }

    let mut batched_shape = Vec::with_capacity(single_shape.len() + 1);
    batched_shape.push(num_envs);
    batched_shape.extend_from_slice(single_shape);
    let low = numpy_array_f32(py, &batched_shape, low)?;
    let high = numpy_array_f32(py, &batched_shape, high)?;
    let numpy = PyModule::import(py, "numpy")?;
    let gymnasium = PyModule::import(py, "gymnasium")?;
    let spaces = gymnasium.getattr("spaces")?;
    let box_space = spaces.getattr("Box")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    Ok(box_space.call((low, high), Some(&kwargs))?.unbind())
}

#[cfg(feature = "envs")]
fn numpy_array_f32(py: Python<'_>, shape: &[usize], data: Vec<f32>) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("float32")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
fn numpy_array_bool(py: Python<'_>, shape: &[usize], data: Vec<bool>) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("bool_")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
fn numpy_array_u8(py: Python<'_>, shape: &[usize], data: Vec<u8>) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("uint8")?)?;
    let list = PyList::new(py, data)?;
    let array = numpy.getattr("array")?.call((list,), Some(&kwargs))?;
    let shape = PyTuple::new(py, shape.iter().copied())?;
    Ok(array.call_method1("reshape", (shape,))?.unbind())
}

#[cfg(feature = "envs")]
fn numpy_array_object(py: Python<'_>, values: Vec<Py<PyAny>>) -> PyResult<Py<PyAny>> {
    let numpy = PyModule::import(py, "numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", numpy.getattr("object_")?)?;
    let list = PyList::new(py, values)?;
    Ok(numpy
        .getattr("array")?
        .call((list,), Some(&kwargs))?
        .unbind())
}

#[cfg(feature = "envs")]
fn info_to_py(py: Python<'_>, info: Info) -> PyResult<Py<PyAny>> {
    let dict = PyDict::new(py);
    for (key, value) in info {
        dict.set_item(key, info_value_to_py(py, value)?)?;
    }
    Ok(dict.into_any().unbind())
}

#[cfg(feature = "envs")]
fn vector_info_to_py(py: Python<'_>, infos: &VectorInfo) -> PyResult<Py<PyAny>> {
    Ok(vector_info_dict(py, infos, "vector reset info", false)?
        .into_any()
        .unbind())
}

#[cfg(feature = "envs")]
fn vector_info_dict<'py>(
    py: Python<'py>,
    infos: &VectorInfo,
    context: &str,
    reserve_terminal_keys: bool,
) -> PyResult<Bound<'py, PyDict>> {
    validate_vector_info_namespace(infos, context, reserve_terminal_keys)?;
    let dict = PyDict::new(py);
    for (key, values) in infos.values() {
        let mut column = Vec::with_capacity(infos.num_envs());
        let mut mask = Vec::with_capacity(infos.num_envs());
        for value in values {
            if let Some(value) = value.clone() {
                column.push(info_value_to_py(py, value)?);
                mask.push(true);
            } else {
                column.push(py.None());
                mask.push(false);
            }
        }
        dict.set_item(key, numpy_array_object(py, column)?)?;
        dict.set_item(
            format!("_{key}"),
            numpy_array_bool(py, &[infos.num_envs()], mask)?,
        )?;
    }
    Ok(dict)
}

#[cfg(feature = "envs")]
fn validate_vector_info_namespace(
    infos: &VectorInfo,
    context: &str,
    reserve_terminal_keys: bool,
) -> PyResult<()> {
    const TERMINAL_KEYS: [&str; 4] = ["final_obs", "_final_obs", "final_info", "_final_info"];

    if reserve_terminal_keys {
        for key in TERMINAL_KEYS {
            if infos.values().contains_key(key) {
                return Err(PyValueError::new_err(format!(
                    "{context} key '{key}' is reserved for generated vector terminal info"
                )));
            }
        }
    }

    for key in infos.values().keys() {
        let mask_key = format!("_{key}");
        if infos.values().contains_key(&mask_key) {
            return Err(PyValueError::new_err(format!(
                "{context} key '{mask_key}' collides with the generated presence mask for '{key}'"
            )));
        }
    }

    Ok(())
}

#[cfg(feature = "envs")]
fn vector_step_info_to_py<V>(
    py: Python<'_>,
    step: &VectorStepReturn<V>,
    expected_num_envs: usize,
) -> PyResult<Py<PyAny>>
where
    V: RustVectorEnv<DType = f32, BatchedTensorLike = ClassicObservation>,
{
    let worker_steps = step
        .worker_steps(expected_num_envs)
        .map_err(gymnasium_error_to_py)?;

    let dict = vector_info_dict(py, &step.infos, "vector step info", true)?;
    let mut same_step_final_mask = Vec::with_capacity(expected_num_envs);
    for worker_step in worker_steps {
        same_step_final_mask.push(worker_step.kind() == VectorWorkerStepKind::SameStepAutoReset);
    }

    if same_step_final_mask.iter().any(|value| *value) {
        let final_observations = step.final_observations.as_ref().ok_or_else(|| {
            PyValueError::new_err(
                "same-step autoreset produced final observations mask without final observations",
            )
        })?;
        let worker_observations = split_batched_observations(final_observations)?;
        let mut values = Vec::with_capacity(expected_num_envs);
        for (worker_index, is_final) in same_step_final_mask.iter().copied().enumerate() {
            if is_final {
                values.push(observation_to_py(
                    py,
                    worker_observations[worker_index].clone(),
                )?);
            } else {
                values.push(py.None());
            }
        }
        dict.set_item("final_obs", numpy_array_object(py, values)?)?;
        dict.set_item(
            "_final_obs",
            numpy_array_bool(py, &[expected_num_envs], same_step_final_mask.clone())?,
        )?;

        let final_worker_infos = (0..expected_num_envs)
            .map(|worker_index| {
                same_step_final_mask[worker_index]
                    .then(|| step.final_infos.worker_info(worker_index))
                    .transpose()
            })
            .collect::<gymnasium::GymnasiumResult<Vec<_>>>()
            .map_err(gymnasium_error_to_py)?;
        let final_infos = VectorInfo::from_optional_infos(expected_num_envs, final_worker_infos)
            .map_err(gymnasium_error_to_py)?;
        dict.set_item(
            "final_info",
            vector_info_dict(py, &final_infos, "vector final info", false)?,
        )?;
        dict.set_item(
            "_final_info",
            numpy_array_bool(py, &[expected_num_envs], same_step_final_mask)?,
        )?;
    }

    Ok(dict.into_any().unbind())
}

#[cfg(feature = "envs")]
fn split_batched_observations(
    observations: &gymnasium::envs::classic_control::Observation,
) -> PyResult<Vec<gymnasium::envs::classic_control::Observation>> {
    let shape = observations.shape().to_vec();
    let Some((&num_envs, single_shape)) = shape.split_first() else {
        return Err(PyValueError::new_err(
            "Batched observations must have a leading num_envs dimension",
        ));
    };
    gymnasium::split_batched_tensor::<f32, gymnasium::envs::classic_control::Observation>(
        observations,
        num_envs,
        single_shape,
    )
    .map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
fn info_value_to_py(py: Python<'_>, value: InfoValue) -> PyResult<Py<PyAny>> {
    match value {
        InfoValue::Null => Ok(py.None()),
        InfoValue::Bool(value) => Ok(value.into_pyobject(py)?.to_owned().into_any().unbind()),
        InfoValue::I64(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        InfoValue::U64(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        InfoValue::F64(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        InfoValue::String(value) => Ok(value.into_pyobject(py)?.into_any().unbind()),
        InfoValue::List(values) => {
            let values = values
                .into_iter()
                .map(|value| info_value_to_py(py, value))
                .collect::<PyResult<Vec<_>>>()?;
            Ok(PyList::new(py, values)?.into_any().unbind())
        }
        InfoValue::Map(values) => {
            let dict = PyDict::new(py);
            for (key, value) in values {
                dict.set_item(key, info_value_to_py(py, value)?)?;
            }
            Ok(dict.into_any().unbind())
        }
    }
}

#[cfg(feature = "envs")]
fn render_to_py(py: Python<'_>, output: RenderOutput) -> PyResult<Py<PyAny>> {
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
fn vector_render_to_py(py: Python<'_>, outputs: Vec<RenderOutput>) -> PyResult<Py<PyAny>> {
    let rendered = outputs
        .into_iter()
        .map(|output| render_to_py(py, output))
        .collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, rendered)?.into_any().unbind())
}

#[cfg(feature = "envs")]
fn discrete_action_from_py(action: &Bound<'_, PyAny>) -> PyResult<usize> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Discrete actions must be integer values, not booleans",
        ));
    }

    if let Ok(action) = action.extract::<usize>() {
        return Ok(action);
    }

    if let Ok(list) = action.cast::<PyList>() {
        return single_usize_from_sequence(list.len(), |index| list.get_item(index));
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return single_usize_from_sequence(tuple.len(), |index| tuple.get_item(index));
    }

    if action.hasattr("tolist")? {
        let value = action.call_method0("tolist")?;
        return discrete_action_from_py(&value);
    }

    if action.hasattr("item")? {
        let value = action.call_method0("item")?;
        return discrete_action_from_py(&value);
    }

    Err(PyTypeError::new_err(format!(
        "Discrete action must be an integer scalar or single-element array, got {}",
        action.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn batched_discrete_actions(
    actions: Vec<usize>,
    num_envs: usize,
) -> PyResult<gymnasium::envs::classic_control::DiscreteAction> {
    gymnasium::TensorLike::from_shape_vec(&[num_envs, 1], actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
fn discrete_actions_from_py(actions: &Bound<'_, PyAny>, num_envs: usize) -> PyResult<Vec<usize>> {
    if num_envs == 1 {
        if let Ok(action) = discrete_action_from_py(actions) {
            return Ok(vec![action]);
        }
    }

    if let Ok(list) = actions.cast::<PyList>() {
        return discrete_actions_from_sequence(list.len(), num_envs, |index| list.get_item(index));
    }

    if let Ok(tuple) = actions.cast::<PyTuple>() {
        return discrete_actions_from_sequence(tuple.len(), num_envs, |index| {
            tuple.get_item(index)
        });
    }

    if actions.hasattr("tolist")? {
        let value = actions.call_method0("tolist")?;
        return discrete_actions_from_py(&value, num_envs);
    }

    Err(PyValueError::new_err(format!(
        "Vector discrete actions must be a sequence with length {num_envs}, got {}",
        actions.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn discrete_actions_from_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<usize>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector discrete actions must contain exactly {num_envs} actions, got {len}",
        )));
    }
    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            discrete_action_from_py(&item).map_err(|err| {
                PyValueError::new_err(format!("Invalid vector action at index {index}: {err}"))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn single_usize_from_sequence<'py>(
    len: usize,
    get_item: impl FnOnce(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<usize> {
    if len != 1 {
        return Err(PyValueError::new_err(format!(
            "Discrete action sequence must contain exactly one element, got {len}",
        )));
    }
    let item = get_item(0)?;
    discrete_action_from_py(&item)
}

#[cfg(feature = "envs")]
fn continuous_action_from_py(action: &Bound<'_, PyAny>) -> PyResult<f32> {
    if action.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err(
            "Continuous actions must be numeric values, not booleans",
        ));
    }

    if let Ok(action) = action.extract::<f32>() {
        return Ok(action);
    }

    if let Ok(list) = action.cast::<PyList>() {
        return single_f32_from_sequence(list.len(), |index| list.get_item(index));
    }

    if let Ok(tuple) = action.cast::<PyTuple>() {
        return single_f32_from_sequence(tuple.len(), |index| tuple.get_item(index));
    }

    if action.hasattr("tolist")? {
        let value = action.call_method0("tolist")?;
        return continuous_action_from_py(&value);
    }

    if action.hasattr("item")? {
        let value = action.call_method0("item")?;
        return continuous_action_from_py(&value);
    }

    Err(PyTypeError::new_err(format!(
        "Continuous action must be a numeric scalar or single-element array, got {}",
        action.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn batched_continuous_actions(
    actions: Vec<f32>,
    num_envs: usize,
) -> PyResult<gymnasium::envs::classic_control::ContinuousAction> {
    gymnasium::TensorLike::from_shape_vec(&[num_envs, 1], actions).map_err(gymnasium_error_to_py)
}

#[cfg(feature = "envs")]
fn continuous_actions_from_py(actions: &Bound<'_, PyAny>, num_envs: usize) -> PyResult<Vec<f32>> {
    if num_envs == 1 {
        if let Ok(action) = continuous_action_from_py(actions) {
            return Ok(vec![action]);
        }
    }

    if let Ok(list) = actions.cast::<PyList>() {
        return continuous_actions_from_sequence(list.len(), num_envs, |index| {
            list.get_item(index)
        });
    }

    if let Ok(tuple) = actions.cast::<PyTuple>() {
        return continuous_actions_from_sequence(tuple.len(), num_envs, |index| {
            tuple.get_item(index)
        });
    }

    if actions.hasattr("tolist")? {
        let value = actions.call_method0("tolist")?;
        return continuous_actions_from_py(&value, num_envs);
    }

    Err(PyValueError::new_err(format!(
        "Vector continuous actions must be a sequence with length {num_envs}, got {}",
        actions.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn continuous_actions_from_sequence<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Vec<f32>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector continuous actions must contain exactly {num_envs} actions, got {len}",
        )));
    }
    (0..num_envs)
        .map(|index| {
            let item = get_item(index)?;
            continuous_action_from_py(&item).map_err(|err| {
                PyValueError::new_err(format!(
                    "Invalid vector continuous action at index {index}: {err}"
                ))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
fn single_f32_from_sequence<'py>(
    len: usize,
    get_item: impl FnOnce(usize) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<f32> {
    if len != 1 {
        return Err(PyValueError::new_err(format!(
            "Continuous action sequence must contain exactly one element, got {len}",
        )));
    }
    let item = get_item(0)?;
    continuous_action_from_py(&item)
}

#[cfg(feature = "envs")]
#[derive(Clone, Copy)]
enum PythonExceptionKind {
    Type,
    Value,
    Import,
    Runtime,
}

#[cfg(feature = "envs")]
fn python_exception_kind(error: &GymnasiumError) -> PythonExceptionKind {
    match error {
        GymnasiumError::TypeError(_) => PythonExceptionKind::Type,
        GymnasiumError::ValueError(_)
        | GymnasiumError::SpaceError(_)
        | GymnasiumError::InvalidConfigError(_)
        | GymnasiumError::RegistrationError(_)
        | GymnasiumError::UnsupportedResetOptions { .. }
        | GymnasiumError::UnsupportedPythonSpace { .. }
        | GymnasiumError::UnsupportedEnvironmentCapability { .. } => PythonExceptionKind::Value,
        GymnasiumError::VectorWorkerError { source, .. }
        | GymnasiumError::VectorOperationError { source, .. }
        | GymnasiumError::EnvironmentOperationError { source, .. } => python_exception_kind(source),
        GymnasiumError::DependencyError(_) => PythonExceptionKind::Import,
        #[cfg(feature = "ndarray")]
        GymnasiumError::NdarrayShapeError(_) => PythonExceptionKind::Value,
        _ => PythonExceptionKind::Runtime,
    }
}

#[cfg(feature = "envs")]
fn structured_gymnasium_error_to_py(error: &GymnasiumError, source: &GymnasiumError) -> PyErr {
    let message = error.to_string();
    match python_exception_kind(source) {
        PythonExceptionKind::Type => PyTypeError::new_err(message),
        PythonExceptionKind::Value => PyValueError::new_err(message),
        PythonExceptionKind::Import => PyImportError::new_err(message),
        PythonExceptionKind::Runtime => PyRuntimeError::new_err(message),
    }
}

#[cfg(feature = "envs")]
fn gymnasium_error_to_py(err: GymnasiumError) -> PyErr {
    match err {
        GymnasiumError::TypeError(message) => PyTypeError::new_err(message),
        GymnasiumError::ValueError(message)
        | GymnasiumError::SpaceError(message)
        | GymnasiumError::InvalidConfigError(message)
        | GymnasiumError::RegistrationError(message) => PyValueError::new_err(message),
        error @ GymnasiumError::UnsupportedResetOptions { .. } => {
            PyValueError::new_err(error.to_string())
        }
        error @ GymnasiumError::UnsupportedPythonSpace { .. } => {
            PyValueError::new_err(error.to_string())
        }
        error @ GymnasiumError::UnsupportedEnvironmentCapability { .. } => {
            PyValueError::new_err(error.to_string())
        }
        ref error @ GymnasiumError::VectorWorkerError { ref source, .. }
        | ref error @ GymnasiumError::VectorOperationError { ref source, .. }
        | ref error @ GymnasiumError::EnvironmentOperationError { ref source, .. } => {
            structured_gymnasium_error_to_py(error, source)
        }
        GymnasiumError::DependencyError(message) => PyImportError::new_err(message),
        GymnasiumError::EnvLifecycleError(message)
        | GymnasiumError::EnvCheckError(message)
        | GymnasiumError::VersionMismatchError(message) => PyRuntimeError::new_err(message),
        GymnasiumError::IoError(err) => PyRuntimeError::new_err(err.to_string()),
        #[cfg(feature = "python")]
        GymnasiumError::PyError(err) => err,
        #[cfg(feature = "ndarray")]
        GymnasiumError::NdarrayShapeError(err) => PyValueError::new_err(err.to_string()),
        error => PyRuntimeError::new_err(error.to_string()),
    }
}

#[cfg(all(test, feature = "envs"))]
mod tests {
    use super::*;

    fn vector_info_with_keys(keys: &[&str]) -> VectorInfo {
        let mut infos = VectorInfo::new(1);
        for key in keys {
            infos
                .insert_column((*key).to_owned(), vec![Some(InfoValue::U64(1))])
                .unwrap();
        }
        infos
    }

    #[test]
    fn generated_vector_info_namespace_rejects_mask_and_terminal_collisions() {
        Python::initialize();
        let mask_collision = vector_info_with_keys(&["score", "_score"]);
        let error =
            validate_vector_info_namespace(&mask_collision, "vector step info", true).unwrap_err();
        assert!(error.to_string().contains("generated presence mask"));
        assert!(error.to_string().contains("_score"));

        for reserved in ["final_obs", "_final_obs", "final_info", "_final_info"] {
            let infos = vector_info_with_keys(&[reserved]);
            let error =
                validate_vector_info_namespace(&infos, "vector step info", true).unwrap_err();
            assert!(error.to_string().contains(reserved));
            assert!(error.to_string().contains("reserved"));
        }

        let final_collision = vector_info_with_keys(&["nested", "_nested"]);
        let error = validate_vector_info_namespace(&final_collision, "vector final info", false)
            .unwrap_err();
        assert!(error.to_string().contains("vector final info"));
    }

    #[test]
    fn generated_vector_info_namespace_accepts_nested_values_without_key_rewriting() {
        Python::initialize();
        let mut infos = VectorInfo::new(1);
        infos
            .insert_column(
                "details",
                vec![Some(InfoValue::Map(std::collections::BTreeMap::from([(
                    "final_info".to_owned(),
                    InfoValue::List(vec![InfoValue::String("kept".to_owned())]),
                )])))],
            )
            .unwrap();

        validate_vector_info_namespace(&infos, "vector step info", true).unwrap();
        assert!(matches!(
            infos.get("details").unwrap()[0],
            Some(InfoValue::Map(_))
        ));
    }

    #[test]
    fn version_mismatch_maps_to_python_runtime_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::VersionMismatchError(
                "generated bindings are stale".to_owned(),
            ));
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert!(error.to_string().contains("generated bindings are stale"));
        });
    }

    #[test]
    fn unsupported_reset_options_map_to_python_value_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::UnsupportedResetOptions {
                seed_requested: true,
                info_keys: vec!["difficulty".to_owned()],
            });
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("difficulty"));
        });
    }

    #[test]
    fn unsupported_python_space_maps_to_python_value_error() {
        Python::initialize();
        Python::attach(|py| {
            let error = gymnasium_error_to_py(GymnasiumError::UnsupportedPythonSpace {
                space_label: "action_space".to_owned(),
                space_kind: gymnasium::PythonSpaceKind::Discrete,
                adapter: "PythonEnv<T>",
            });
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("Discrete Python spaces"));
        });
    }

    #[test]
    fn structured_capability_and_worker_validation_map_to_python_value_errors() {
        Python::initialize();
        Python::attach(|py| {
            let capability =
                gymnasium_error_to_py(GymnasiumError::UnsupportedEnvironmentCapability {
                    environment_id: "rs/classic_control/pendulum".to_owned(),
                    capability: "discrete-action trajectory recording",
                });
            assert!(capability.is_instance_of::<PyValueError>(py));
            assert!(capability.to_string().contains("pendulum"));

            let worker = gymnasium_error_to_py(GymnasiumError::VectorWorkerError {
                operation: "reset option validation",
                worker_index: 1,
                source: Box::new(GymnasiumError::ValueError(
                    "inactive worker options".to_owned(),
                )),
            });
            assert!(worker.is_instance_of::<PyValueError>(py));
            assert!(worker.to_string().contains("Vector worker 1"));
        });
    }

    #[test]
    fn operation_state_wrappers_preserve_python_input_error_classes() {
        Python::initialize();
        Python::attach(|py| {
            let scalar = gymnasium_error_to_py(GymnasiumError::EnvironmentOperationError {
                operation: gymnasium::EnvironmentOperation::Step,
                disposition: gymnasium::MutationDisposition::ProviderUnknown,
                source: Box::new(GymnasiumError::ValueError("invalid action".to_owned())),
            });
            assert!(scalar.is_instance_of::<PyValueError>(py));
            assert!(scalar.to_string().contains("provider state unknown"));

            let vector = gymnasium_error_to_py(GymnasiumError::VectorOperationError {
                operation: gymnasium::VectorOperation::Reset,
                failed_worker: None,
                committed_workers: Vec::new(),
                disposition: gymnasium::MutationDisposition::Unchanged,
                source: Box::new(GymnasiumError::VectorWorkerError {
                    operation: "reset option validation",
                    worker_index: 1,
                    source: Box::new(GymnasiumError::ValueError(
                        "inactive worker options".to_owned(),
                    )),
                }),
            });
            assert!(vector.is_instance_of::<PyValueError>(py));
            assert!(vector.to_string().contains("Vector worker 1"));
        });
    }
}
