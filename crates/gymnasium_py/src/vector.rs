//! Private vector native-environment adapter owner: the [`NativeVecEnv`]
//! wrapper around the family-erased catalog vector behind the Python-facing
//! `NativeVectorEnv` extension class ([`PyNativeVectorEnv`]), its
//! `make_native_vector_env` construction seam, and the vector reset-argument
//! parsing policy (per-worker seed lists and reset masks). Without `envs` the
//! wrapper comes from the `unavailable` stand-in.

#[cfg(feature = "envs")]
use gymnasium::InfoValue;
#[cfg(feature = "envs")]
use gymnasium::envs::{
    AnyNativeFamilyVectorEnv, NativeEnvCatalog, NativeVectorEnvConfig, VectorizationMode,
};
use gymnasium::{EnvSpec, RenderMode, VectorAutoResetMode};
#[cfg(feature = "envs")]
use gymnasium::{VectorEnv as RustVectorEnv, VectorResetOptions};
#[cfg(feature = "envs")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
#[cfg(feature = "envs")]
use pyo3::types::{PyBool, PyList};
use std::collections::BTreeMap;
#[cfg(feature = "envs")]
use std::time::Duration;

#[cfg(feature = "envs")]
use crate::convert;
#[cfg(feature = "envs")]
use crate::convert::limits::{ListOrTuple, PythonConversionBudget};
#[cfg(feature = "envs")]
use crate::gil::GilRelease;
use crate::modes;
#[cfg(feature = "envs")]
use crate::params;
#[cfg(not(feature = "envs"))]
use crate::unavailable::{self, NativeVecEnv};

/// The family-erased catalog vector the `NativeVectorEnv` class delegates to.
///
/// Every operation goes through the handle except action and action-space
/// conversion, the places the families genuinely differ. Stepping matches the
/// typed family once, because the batched action tensor and the typed step
/// return it converts both depend on it.
///
/// Synchronous steps and resets release the GIL by [`GilRelease`]'s rule, each
/// kind on its own record; asynchronous dispatch stays attached and the
/// blocking waits and close always release.
#[cfg(feature = "envs")]
pub(crate) struct NativeVecEnv {
    env: AnyNativeFamilyVectorEnv,
    step_gil: GilRelease,
    reset_gil: GilRelease,
}

#[pyclass(name = "NativeVectorEnv", unsendable)]
pub(crate) struct PyNativeVectorEnv {
    env_id: String,
    num_envs: usize,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    spec: EnvSpec,
    inner: NativeVecEnv,
    closed: bool,
}

#[pymethods]
impl PyNativeVectorEnv {
    /// `options` selects one combination of the row's declared options (`name -> value`) for
    /// every lane; `env_id` then names the public row.
    #[new]
    #[pyo3(signature = (env_id, num_envs, *, seed=None, render_mode=None, auto_reset_mode="next_step", params=None, options=None, vectorization_mode="sync"))]
    #[cfg(feature = "envs")]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Python constructor's keyword arguments"
    )]
    fn new(
        env_id: &str,
        num_envs: usize,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<String>,
        auto_reset_mode: &str,
        params: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
        vectorization_mode: &str,
    ) -> PyResult<Self> {
        let render_mode = modes::parse_render_mode(render_mode.as_deref())?;
        let auto_reset_mode = modes::parse_auto_reset_mode(auto_reset_mode)?;
        let seeds = parse_vector_seed(seed, num_envs)?;
        let overrides = match params {
            Some(params) => params::params_from_py(params)?,
            None => BTreeMap::new(),
        };
        let options = match options {
            Some(options) => params::options_from_py(options)?,
            None => BTreeMap::new(),
        };
        let (inner, spec) = make_native_vector_env(
            env_id,
            options,
            num_envs,
            seeds,
            render_mode.clone(),
            auto_reset_mode,
            overrides,
            vectorization_mode,
        )?;
        Ok(Self {
            env_id: spec.id().to_string(),
            num_envs,
            render_mode,
            auto_reset_mode,
            spec,
            inner,
            closed: false,
        })
    }

    #[new]
    #[pyo3(signature = (env_id, num_envs, *, seed=None, render_mode=None, auto_reset_mode=None, params=None, options=None, vectorization_mode=None))]
    #[cfg(not(feature = "envs"))]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Python constructor's keyword arguments"
    )]
    fn new(
        env_id: &Bound<'_, PyAny>,
        num_envs: &Bound<'_, PyAny>,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<&Bound<'_, PyAny>>,
        auto_reset_mode: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
        options: Option<&Bound<'_, PyAny>>,
        vectorization_mode: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let _ = (
            env_id,
            num_envs,
            seed,
            render_mode,
            auto_reset_mode,
            params,
            options,
            vectorization_mode,
        );
        Err(unavailable::envs_unavailable_error())
    }

    #[getter]
    fn options(&self) -> BTreeMap<String, String> {
        self.spec.options().clone()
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
    fn render_mode(&self) -> Option<&str> {
        modes::render_mode_to_python(&self.render_mode)
    }

    #[getter]
    fn auto_reset_mode(&self) -> &'static str {
        self.auto_reset_mode.as_str()
    }

    #[getter]
    fn metadata(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        modes::metadata_to_py(py, &self.spec, self.inner.render_fps())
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

    /// Per-lane parameter values, in lane order.
    #[getter]
    fn params(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.params_py(py)
    }

    /// The environment's published parameter schema, in schema order.
    fn params_schema(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.inner.params_schema_py(py)
    }

    /// Write `Dynamic` parameters to one lane, or to every lane when `index` is omitted.
    ///
    /// A per-lane write is all-or-nothing at the lane it names: a refused value
    /// leaves every lane, including that one, exactly as it was.
    #[pyo3(signature = (params, *, index=None))]
    fn set_params(&mut self, params: &Bound<'_, PyAny>, index: Option<usize>) -> PyResult<()> {
        self.inner.set_params_py(params, index)
    }

    #[pyo3(signature = (*, seed=None, reset_mask=None, params=None))]
    fn reset(
        &mut self,
        py: Python<'_>,
        seed: Option<&Bound<'_, PyAny>>,
        reset_mask: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        self.ensure_open(py)?;
        self.inner.reset_py(py, seed, reset_mask, params)
    }

    fn step(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        self.ensure_open(py)?;
        self.inner.step_py(py, actions)
    }

    fn render(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        self.ensure_open(py)?;
        self.inner.render_py(py)
    }

    #[cfg(feature = "envs")]
    fn step_async(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<()> {
        self.ensure_open(py)?;
        match &mut self.inner.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                let actions = convert::batched_discrete_actions(
                    convert::discrete_actions_from_py(actions, env.num_envs())?,
                    env.num_envs(),
                )?;
                env.step_async(actions)
                    .map_err(convert::gymnasium_error_to_py)
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                let shape = env.action_space().shape();
                let actions = convert::batched_continuous_actions(
                    convert::continuous_actions_from_py(actions, env.num_envs(), shape)?,
                    env.num_envs(),
                    shape,
                )?;
                env.step_async(actions)
                    .map_err(convert::gymnasium_error_to_py)
            }
        }
    }

    #[cfg(feature = "envs")]
    #[pyo3(signature = (timeout=None))]
    fn step_wait(&mut self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Py<PyAny>> {
        self.ensure_open(py)?;
        let timeout = wait_timeout(timeout)?;
        match &mut self.inner.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                let step = py
                    .detach(|| env.step_wait(timeout))
                    .map_err(convert::gymnasium_error_to_py)?;
                convert::vector_step_to_py(py, step, env.num_envs())
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                let step = py
                    .detach(|| env.step_wait(timeout))
                    .map_err(convert::gymnasium_error_to_py)?;
                convert::vector_step_to_py(py, step, env.num_envs())
            }
        }
    }

    #[cfg(feature = "envs")]
    #[pyo3(signature = (*, seed=None, reset_mask=None, params=None))]
    fn reset_async(
        &mut self,
        py: Python<'_>,
        seed: Option<&Bound<'_, PyAny>>,
        reset_mask: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        self.ensure_open(py)?;
        let options = self.inner.reset_options(seed, reset_mask, params)?;
        match &mut self.inner.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => env.reset_async(options),
            AnyNativeFamilyVectorEnv::Continuous(env) => env.reset_async(options),
        }
        .map_err(convert::gymnasium_error_to_py)
    }

    #[cfg(feature = "envs")]
    #[pyo3(signature = (timeout=None))]
    fn reset_wait(&mut self, py: Python<'_>, timeout: Option<f64>) -> PyResult<Py<PyAny>> {
        self.ensure_open(py)?;
        let timeout = wait_timeout(timeout)?;
        let (observations, infos, _) = match &mut self.inner.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                let r = py
                    .detach(|| env.reset_wait(timeout))
                    .map_err(convert::gymnasium_error_to_py)?;
                (r.observations, r.infos, r.reset_mask)
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                let r = py
                    .detach(|| env.reset_wait(timeout))
                    .map_err(convert::gymnasium_error_to_py)?;
                (r.observations, r.infos, r.reset_mask)
            }
        };
        convert::vector_reset_to_py(py, observations, infos)
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.closed = true;
        #[cfg(feature = "envs")]
        {
            self.inner.close_py(py)
        }
        #[cfg(not(feature = "envs"))]
        {
            let _ = py;
            self.inner.close_py()
        }
    }
}

impl PyNativeVectorEnv {
    fn ensure_open(&self, py: Python<'_>) -> PyResult<()> {
        if self.closed {
            let exception = py
                .import("gymnasium.error")?
                .getattr("ClosedEnvironmentError")?;
            return Err(PyErr::from_value(
                exception.call1(("vector environment is closed",))?,
            ));
        }
        Ok(())
    }
}

#[cfg(feature = "envs")]
fn wait_timeout(timeout: Option<f64>) -> PyResult<Option<Duration>> {
    timeout
        .map(|seconds| {
            Duration::try_from_secs_f64(seconds)
                .map_err(|_| PyValueError::new_err("timeout must be finite, nonnegative seconds"))
        })
        .transpose()
}

#[cfg(feature = "envs")]
impl NativeVecEnv {
    fn single_action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                convert::discrete_space_to_py(py, env.action_space())
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                convert::box_space_f32_to_py(py, env.action_space())
            }
        }
    }

    fn single_observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::box_space_f32_to_py(py, self.env.observation_space())
    }

    fn action_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match &self.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                convert::multi_discrete_space_to_py(py, env.action_space(), env.num_envs())
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                convert::batched_box_space_f32_to_py(py, env.action_space(), env.num_envs())
            }
        }
    }

    fn observation_space_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::batched_box_space_f32_to_py(py, self.env.observation_space(), self.env.num_envs())
    }

    fn params_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let lanes = PyList::empty(py);
        for lane in 0..self.env.num_envs() {
            let map = self
                .env
                .worker_params_map(lane)
                .map_err(convert::gymnasium_error_to_py)?;
            lanes.append(params::params_to_py(py, &map)?)?;
        }
        Ok(lanes.into_any().unbind())
    }

    fn params_schema_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        params::schema_to_py(py, &self.env.params_schema())
    }

    fn set_params_py(&mut self, params: &Bound<'_, PyAny>, index: Option<usize>) -> PyResult<()> {
        let map = params::params_from_py(params)?;
        match index {
            Some(lane) => self.env.set_worker_params_map(lane, &map),
            None => self.env.set_all_params_map(&map),
        }
        .map_err(convert::gymnasium_error_to_py)
    }

    fn reset_options(
        &self,
        seed: Option<&Bound<'_, PyAny>>,
        reset_mask: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<VectorResetOptions> {
        let num_envs = self.env.num_envs();
        let mut seeds = parse_vector_seed(seed, num_envs)?;
        let reset_mask = parse_reset_mask(reset_mask, num_envs)?;
        // An int seed expands to `seed + lane` for every lane, as in Gymnasium, which then
        // ignores the lanes a mask keeps. Only an explicit per-lane seed on a kept lane is
        // the caller's mistake worth refusing.
        let seed_is_int = seed.is_some_and(|seed| seed.extract::<u64>().is_ok());
        if seed_is_int && let (Some(seeds), Some(mask)) = (seeds.as_mut(), reset_mask.as_ref()) {
            for (seed, &selected) in seeds.iter_mut().zip(mask) {
                if !selected {
                    *seed = None;
                }
            }
        }
        let worker_params = parse_worker_params(params, num_envs)?;
        // Worker options carry both halves, so a per-lane seed and a per-lane parameter
        // write in the same call reach the same lane together instead of one silently
        // replacing the other.
        let worker_options = if let Some(worker_params) = worker_params {
            let mut worker_options = Vec::with_capacity(worker_params.len());
            for (lane, params) in worker_params.into_iter().enumerate() {
                let mut lane_options = gymnasium::ResetOptions::new();
                if let Some(seed) = seeds.as_ref().and_then(|seeds| seeds[lane]) {
                    lane_options = lane_options.with_seed(seed);
                }
                let lane_options = match params {
                    Some(params) if !params.is_empty() => {
                        let mut info = BTreeMap::new();
                        info.insert(gymnasium::PARAMS_KEY.to_string(), InfoValue::Map(params));
                        lane_options.with_info(info)
                    }
                    _ => lane_options,
                };
                worker_options.push(lane_options);
            }
            Some(worker_options)
        } else {
            None
        };
        let mut options = VectorResetOptions::new();
        if let Some(reset_mask) = reset_mask {
            options = options.with_reset_mask(reset_mask);
        }
        if let Some(seeds) = seeds {
            options = options.with_worker_seeds(seeds);
        }
        if let Some(worker_options) = worker_options {
            options = options.with_worker_options(worker_options);
        }
        Ok(options)
    }

    fn reset_py(
        &mut self,
        py: Python<'_>,
        seed: Option<&Bound<'_, PyAny>>,
        reset_mask: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let options = self.reset_options(seed, reset_mask, params)?;
        let env = &mut self.env;
        let reset = self
            .reset_gil
            .run(py, || env.reset(options))
            .map_err(convert::gymnasium_error_to_py)?
            .into_parts();
        convert::vector_reset_to_py(py, reset.observations, reset.infos)
    }

    fn step_py(&mut self, py: Python<'_>, actions: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let gil = &mut self.step_gil;
        match &mut self.env {
            AnyNativeFamilyVectorEnv::Discrete(env) => {
                let actions = convert::discrete_actions_from_py(actions, env.num_envs())?;
                let actions = convert::batched_discrete_actions(actions, env.num_envs())?;
                // The actions are owned Rust data by now; only the native step may run detached.
                let step = gil
                    .run(py, || env.step(actions))
                    .map_err(convert::gymnasium_error_to_py)?;
                convert::vector_step_to_py(py, step, env.num_envs())
            }
            AnyNativeFamilyVectorEnv::Continuous(env) => {
                let num_envs = env.num_envs();
                // Both conversions finish before `step` needs a mutable borrow,
                // so the declared shape is read in place instead of copied.
                let action_shape = env.action_space().shape();
                let actions = convert::continuous_actions_from_py(actions, num_envs, action_shape)?;
                let actions = convert::batched_continuous_actions(actions, num_envs, action_shape)?;
                let step = gil
                    .run(py, || env.step(actions))
                    .map_err(convert::gymnasium_error_to_py)?;
                convert::vector_step_to_py(py, step, num_envs)
            }
        }
    }

    fn render_py(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        convert::vector_render_to_py(
            py,
            self.env.render().map_err(convert::gymnasium_error_to_py)?,
        )
    }

    fn render_fps(&self) -> Option<u32> {
        self.env.render_fps()
    }

    fn close_py(&mut self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.env.close())
            .map_err(convert::gymnasium_error_to_py)
    }
}

#[cfg(feature = "envs")]
#[allow(
    clippy::too_many_arguments,
    reason = "one argument per Python constructor keyword"
)]
pub(crate) fn make_native_vector_env(
    env_id: &str,
    options: BTreeMap<String, String>,
    num_envs: usize,
    seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    params: BTreeMap<String, InfoValue>,
    vectorization_mode: &str,
) -> PyResult<(NativeVecEnv, EnvSpec)> {
    if num_envs == 0 {
        return Err(PyValueError::new_err(
            "NativeVectorEnv requires num_envs to be greater than zero",
        ));
    }
    PythonConversionBudget::default().charge_elements(num_envs, "vector environment")?;

    let catalog = NativeEnvCatalog::new().map_err(convert::gymnasium_error_to_py)?;
    // Render-mode support is validated by the catalog's construction owner
    // against the registered spec; unsupported modes fail before construction
    // and surface as Python ValueError.
    let seeds = seeds.unwrap_or_else(|| vec![None; num_envs]);
    if seeds.len() != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector seed list must contain exactly {num_envs} entries, got {}",
            seeds.len()
        )));
    }

    // The family door refuses an unknown or resident-only ID with the same
    // errors as the typed doors it selects.
    let mode = match vectorization_mode {
        "sync" => VectorizationMode::Sync,
        "async" => VectorizationMode::Async,
        _ => {
            return Err(PyValueError::new_err(
                "vectorization_mode must be 'sync' or 'async'",
            ));
        }
    };
    let cfg = NativeVectorEnvConfig::new(env_id, num_envs)
        .with_options(options)
        .with_vectorization_mode(mode)
        .with_worker_seeds(seeds)
        .with_render_mode(render_mode)
        .with_auto_reset_mode(auto_reset_mode)
        .with_params_map(params);
    let env = catalog
        .make_family_vector(cfg)
        .map_err(convert::gymnasium_error_to_py)?;
    let spec = env.spec().clone();
    // Construction is always called from Python, so this attach only reads the GIL token.
    let gil = Python::attach(GilRelease::new);
    Ok((
        NativeVecEnv {
            env,
            step_gil: gil,
            reset_gil: gil,
        },
        spec,
    ))
}

#[cfg(feature = "envs")]
fn parse_vector_seed(
    seed: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
) -> PyResult<Option<Vec<Option<u64>>>> {
    let mut budget = PythonConversionBudget::default();
    parse_vector_seed_bounded(seed, num_envs, &mut budget)
}

#[cfg(feature = "envs")]
fn parse_vector_seed_bounded(
    seed: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
    budget: &mut PythonConversionBudget,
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
        budget.charge_elements(num_envs, "vector seed")?;
        let seeds = (0..num_envs)
            .map(|worker_index| {
                base_seed
                    .checked_add(worker_index as u64)
                    .map(Some)
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "Vector seed overflows u64 when adding worker index {worker_index}"
                        ))
                    })
            })
            .collect::<PyResult<Vec<_>>>()?;
        return Ok(Some(seeds));
    }

    if let Some(sequence) = ListOrTuple::cast(seed) {
        return parse_seed_sequence_bounded(
            sequence.len(),
            num_envs,
            |index| sequence.get_item(index),
            budget,
        )
        .map(Some);
    }

    if seed.hasattr("tolist")? {
        return convert::limits::convert_tolist(seed, "vector seed", budget, |value, budget| {
            parse_vector_seed_bounded(Some(value), num_envs, budget)
        });
    }

    Err(PyValueError::new_err(format!(
        "Vector seed must be an int, list of ints/None, or None, got {}",
        seed.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn parse_seed_sequence_bounded<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
    budget: &mut PythonConversionBudget,
) -> PyResult<Vec<Option<u64>>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "Vector seed list must contain exactly {num_envs} entries, got {len}",
        )));
    }
    budget.charge_elements(len, "vector seed")?;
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
                        .map_or_else(|_| "<unknown>".to_string(), |name| name.to_string())
                ))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
type WorkerParams = Vec<Option<BTreeMap<String, InfoValue>>>;

/// Parse the `params` argument of a vector reset into one optional map per lane.
///
/// Two shapes are accepted, because both are natural for different callers: a
/// single dict, which is the same level for every lane, and a per-lane `list`
/// or `tuple` of dicts or `None`, which is what a level-design loop assigns when each lane
/// gets its own level. A sequence of the wrong length is refused rather than
/// padded, so a lane never silently keeps the previous level. One conversion
/// budget covers all lane slots and expanded maps, including broadcast copies.
#[cfg(feature = "envs")]
fn parse_worker_params(
    params: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
) -> PyResult<Option<WorkerParams>> {
    parse_worker_params_bounded(params, num_envs, &mut PythonConversionBudget::default())
}

#[cfg(feature = "envs")]
fn parse_worker_params_bounded(
    params: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
    budget: &mut PythonConversionBudget,
) -> PyResult<Option<WorkerParams>> {
    let Some(params) = params else {
        return Ok(None);
    };
    if params.is_none() {
        return Ok(None);
    }
    budget.charge_elements(num_envs, "vector reset parameters")?;

    if let Some(list) = ListOrTuple::cast(params) {
        if list.len() != num_envs {
            return Err(PyValueError::new_err(format!(
                "Vector reset parameter list must contain exactly {num_envs} entries, got {}",
                list.len()
            )));
        }
        let mut lanes = Vec::with_capacity(num_envs);
        for index in 0..num_envs {
            let item = list.get_item(index)?;
            if item.is_none() {
                lanes.push(None);
            } else {
                lanes.push(Some(params::params_from_py_bounded(&item, budget)?));
            }
        }
        return Ok(Some(lanes));
    }

    let shared = params::params_from_py_bounded(params, budget)?;
    // The first map is already admitted. Charge every additional owned copy
    // before `vec!` can allocate and clone the broadcast payload.
    let additional_copies = num_envs.saturating_sub(1);
    budget.charge_elements(
        shared
            .len()
            .saturating_mul(2)
            .saturating_mul(additional_copies),
        "vector reset parameters",
    )?;
    let key_bytes: usize = shared.keys().map(String::len).sum();
    budget.charge_string_bytes(
        key_bytes.saturating_mul(additional_copies),
        "vector reset parameters",
    )?;
    Ok(Some(vec![Some(shared); num_envs]))
}

#[cfg(feature = "envs")]
fn parse_reset_mask(
    reset_mask: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
) -> PyResult<Option<Vec<bool>>> {
    let mut budget = PythonConversionBudget::default();
    parse_reset_mask_bounded(reset_mask, num_envs, &mut budget)
}

#[cfg(feature = "envs")]
fn parse_reset_mask_bounded(
    reset_mask: Option<&Bound<'_, PyAny>>,
    num_envs: usize,
    budget: &mut PythonConversionBudget,
) -> PyResult<Option<Vec<bool>>> {
    let Some(reset_mask) = reset_mask else {
        return Ok(None);
    };
    if reset_mask.is_none() {
        return Ok(None);
    }

    if let Some(sequence) = ListOrTuple::cast(reset_mask) {
        return parse_bool_sequence_bounded(
            sequence.len(),
            num_envs,
            |index| sequence.get_item(index),
            budget,
        )
        .map(Some);
    }

    if reset_mask.hasattr("tolist")? {
        return convert::limits::convert_tolist(
            reset_mask,
            "reset mask",
            budget,
            |value, budget| parse_reset_mask_bounded(Some(value), num_envs, budget),
        );
    }

    Err(PyValueError::new_err(format!(
        "reset_mask must be a boolean sequence with length {num_envs}, got {}",
        reset_mask.get_type().name()?
    )))
}

#[cfg(feature = "envs")]
fn parse_bool_sequence_bounded<'py>(
    len: usize,
    num_envs: usize,
    mut get_item: impl FnMut(usize) -> PyResult<Bound<'py, PyAny>>,
    budget: &mut PythonConversionBudget,
) -> PyResult<Vec<bool>> {
    if len != num_envs {
        return Err(PyValueError::new_err(format!(
            "reset_mask must contain exactly {num_envs} entries, got {len}",
        )));
    }
    budget.charge_elements(len, "reset mask")?;
    let mut values = Vec::with_capacity(num_envs);
    for index in 0..num_envs {
        let item = get_item(index)?;
        let value = item.extract::<bool>().map_err(|_| {
            PyValueError::new_err(format!(
                "reset_mask entry {index} must be bool, got {}",
                item.get_type()
                    .name()
                    .map_or_else(|_| "<unknown>".to_string(), |name| name.to_string())
            ))
        })?;
        values.push(value);
    }
    Ok(values)
}

#[cfg(all(test, feature = "envs"))]
mod parameter_budget_tests {
    use super::*;
    use gymnasium::backend::python::{
        PYTHON_CONVERSION_MAX_ELEMENTS, PYTHON_CONVERSION_MAX_STRING_BYTES,
    };
    use pyo3::types::PyDict;

    #[test]
    fn worker_parameter_budget_applies_to_broadcast_string_copies() {
        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            map.set_item("x".repeat(PYTHON_CONVERSION_MAX_STRING_BYTES / 2 + 1), 1.0)
                .expect("over-budget parameter key should be inserted into the fixture");
            let Err(error) = parse_worker_params(Some(map.as_any()), 2) else {
                panic!("broadcast copies must share the string budget")
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("string byte budget exceeded"));
        });
    }

    #[test]
    fn worker_parameter_budget_applies_across_lane_maps() {
        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            map.set_item("x".repeat(PYTHON_CONVERSION_MAX_STRING_BYTES / 2 + 1), 1.0)
                .expect("over-budget parameter key should be inserted into the fixture");
            let lanes = PyList::new(py, [&map, &map])
                .expect("two-lane parameter fixture should be constructed");
            let Err(error) = parse_worker_params(Some(lanes.as_any()), 2) else {
                panic!("per-lane maps must share the string budget")
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("string byte budget exceeded"));
        });
    }

    #[test]
    fn worker_parameter_budget_rejects_lane_slots_before_broadcast_allocation() {
        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            let Err(error) =
                parse_worker_params(Some(map.as_any()), PYTHON_CONVERSION_MAX_ELEMENTS + 1)
            else {
                panic!("outer lane slots must fit the element budget")
            };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("element budget exceeded"));
        });
    }

    fn remaining_budget(elements: usize, string_bytes: usize) -> PythonConversionBudget {
        let mut budget = PythonConversionBudget::default();
        budget
            .charge_elements(PYTHON_CONVERSION_MAX_ELEMENTS - elements, "test prefix")
            .expect("test prefix should leave the requested element budget");
        budget
            .charge_string_bytes(
                PYTHON_CONVERSION_MAX_STRING_BYTES - string_bytes,
                "test prefix",
            )
            .expect("test prefix should leave the requested string-byte budget");
        budget
    }

    #[test]
    fn worker_parameter_budget_counts_slots_keys_values_and_utf8_exactly() {
        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            map.set_item("é", 5.0)
                .expect("insert the multibyte parameter key fixture");
            let lanes =
                PyList::new(py, [&map, &map]).expect("construct the two-lane parameter fixture");
            for input in [map.as_any(), lanes.as_any()] {
                // Two lane slots, two keys and two scalar values; two copies of a two-byte key.
                let decoded =
                    parse_worker_params_bounded(Some(input), 2, &mut remaining_budget(6, 4))
                        .expect("convert the parameter fixture within budget")
                        .expect("parameter conversion should return lane maps");
                assert_eq!(decoded.len(), 2);
                assert!(decoded.iter().all(|lane| {
                    lane.as_ref()
                        .expect("the fixture lane should have parameters")["é"]
                        == InfoValue::F64(5.0)
                }));
                for (elements, bytes, expected) in [
                    (5, 4, "element budget exceeded"),
                    (6, 3, "string byte budget exceeded"),
                ] {
                    let error = parse_worker_params_bounded(
                        Some(input),
                        2,
                        &mut remaining_budget(elements, bytes),
                    )
                    .expect_err("the fixture should exceed the selected budget");
                    assert!(error.to_string().contains(expected), "{error}");
                }
            }
        });
    }

    #[test]
    fn worker_parameters_accept_a_tuple_of_lanes() {
        use pyo3::types::PyTuple;

        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            map.set_item("g", 5.0)
                .expect("insert the parameter fixture");
            let none = py.None().into_bound(py);
            let lanes = PyTuple::new(py, [map.as_any(), none.as_any()])
                .expect("construct the two-lane tuple fixture");
            let decoded = parse_worker_params(Some(lanes.as_any()), 2)
                .expect("a tuple is a per-lane sequence, as a list is")
                .expect("tuple conversion should return lane maps");
            assert_eq!(
                decoded[0].as_ref().expect("first lane has parameters")["g"],
                InfoValue::F64(5.0)
            );
            assert!(decoded[1].is_none());
        });
    }

    #[test]
    fn worker_parameter_budget_preserves_none_empty_maps_and_lane_count_rejection() {
        Python::initialize();
        Python::attach(|py| {
            let empty = PyDict::new(py);
            let map = PyDict::new(py);
            map.set_item("g", 5.0)
                .expect("insert the single-byte parameter key fixture");
            let none = py.None().into_bound(py);
            let lanes = PyList::new(py, [none.as_any(), empty.as_any(), map.as_any()])
                .expect("construct the mixed three-lane parameter fixture");
            let decoded =
                parse_worker_params_bounded(Some(lanes.as_any()), 3, &mut remaining_budget(5, 1))
                    .expect("convert the mixed lane fixture within budget")
                    .expect("mixed lane conversion should return lane maps");
            assert!(decoded[0].is_none());
            assert!(
                decoded[1]
                    .as_ref()
                    .expect("empty fixture lane should have parameters")
                    .is_empty()
            );
            assert_eq!(
                decoded[2]
                    .as_ref()
                    .expect("populated fixture lane should have parameters")["g"],
                InfoValue::F64(5.0)
            );
            for input in [None, Some(none.as_any())] {
                assert!(
                    parse_worker_params_bounded(input, 3, &mut remaining_budget(0, 0))
                        .expect("None reset parameters should be accepted")
                        .is_none()
                );
            }
            let broadcast =
                parse_worker_params_bounded(Some(empty.as_any()), 3, &mut remaining_budget(3, 0))
                    .expect("empty broadcast fixture should convert within budget")
                    .expect("broadcast conversion should return lane maps");
            assert!(broadcast.iter().all(|lane| {
                lane.as_ref()
                    .expect("broadcast fixture lane should have parameters")
                    .is_empty()
            }));
            let error = parse_worker_params(Some(lanes.as_any()), 2)
                .expect_err("a lane-count mismatch should be rejected");
            assert!(error.to_string().contains("exactly 2 entries"), "{error}");
        });
    }
}

#[cfg(all(test, not(feature = "envs")))]
mod tests {
    use super::*;
    use pyo3::exceptions::PyRuntimeError;

    #[test]
    fn unavailable_reset_does_not_inspect_recursive_python_values() {
        let spec = EnvSpec::new_rs("rs/test_vector_env", "test::Env")
            .expect("construct the unavailable vector environment spec");
        let mut env = PyNativeVectorEnv {
            env_id: spec.id().to_owned(),
            num_envs: usize::MAX,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
            spec,
            inner: NativeVecEnv::Unavailable,
            closed: false,
        };

        Python::initialize();
        Python::attach(|py| {
            let object = py
                .eval(
                    pyo3::ffi::c_str!(
                        "type('SelfToList', (), {\
                            'calls': 0,\
                            '__index__': lambda self: (_ for _ in ()).throw(AssertionError()),\
                            'tolist': lambda self: (setattr(self, 'calls', self.calls + 1), self)[1]\
                        })()"
                    ),
                    None,
                    None,
                )
                .expect("evaluate the recursive Python fixture");
            let error = env
                .reset(py, Some(&object), Some(&object), Some(&object))
                .expect_err("unavailable vector reset must fail before parsing inputs");
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(
                object
                    .getattr("calls")
                    .expect("read the recursive fixture call count")
                    .extract::<usize>()
                    .expect("extract the recursive fixture call count"),
                0
            );
        });
    }
}
