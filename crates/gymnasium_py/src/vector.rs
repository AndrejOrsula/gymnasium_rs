//! Private vector native-environment adapter owner: the [`NativeVecEnv`]
//! discrete/continuous dispatch state machine behind the Python-facing
//! `NativeVectorEnv` extension class ([`PyNativeVectorEnv`]), its
//! `make_native_vector_env` construction seam (both the `envs` catalog-backed
//! variant and the non-`envs` unavailable stub), and the vector
//! reset-argument parsing policy (per-worker seed lists and reset masks).

#[cfg(feature = "envs")]
use gymnasium::VectorEnv as RustVectorEnv;
use gymnasium::{EnvSpec, RenderMode, VectorAutoResetMode, VectorResetOptions};
#[cfg(feature = "envs")]
use pyo3::exceptions::PyNotImplementedError;
#[cfg(feature = "envs")]
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyAny;
#[cfg(feature = "envs")]
use pyo3::types::{PyAnyMethods, PyBool, PyList, PyListMethods, PyTuple, PyTupleMethods};

#[cfg(feature = "envs")]
use crate::convert::limits::{PythonConversionBudget, optional_shape};
#[cfg(feature = "envs")]
use crate::convert::{
    batched_box_space_f32_to_py, batched_continuous_actions, batched_discrete_actions,
    box_space_f32_to_py, continuous_actions_from_py, discrete_actions_from_py,
    discrete_space_to_py, gymnasium_error_to_py, multi_discrete_space_to_py, vector_render_to_py,
    vector_reset_to_py, vector_step_to_py,
};
#[cfg(not(feature = "envs"))]
use crate::envs_unavailable_error;
#[cfg(feature = "envs")]
use crate::modes::parse_auto_reset_mode;
#[cfg(feature = "envs")]
use crate::modes::parse_render_mode;
use crate::modes::{metadata_to_py, render_mode_to_python};

#[cfg_attr(not(feature = "envs"), allow(dead_code))]
pub(crate) enum NativeVecEnv {
    #[cfg(feature = "envs")]
    Discrete(gymnasium::envs::AnyNativeVectorEnv),
    #[cfg(feature = "envs")]
    Continuous(gymnasium::envs::AnyNativeContinuousVectorEnv),
    #[cfg(not(feature = "envs"))]
    Unavailable,
}

#[pyclass(name = "NativeVectorEnv", unsendable)]
pub(crate) struct PyNativeVectorEnv {
    env_id: String,
    num_envs: usize,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    spec: EnvSpec,
    inner: NativeVecEnv,
}

#[pymethods]
impl PyNativeVectorEnv {
    #[new]
    #[pyo3(signature = (env_id, num_envs, *, seed=None, render_mode=None, auto_reset_mode="next_step", params=None))]
    #[cfg(feature = "envs")]
    fn new(
        env_id: &str,
        num_envs: usize,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<String>,
        auto_reset_mode: &str,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let render_mode = parse_render_mode(render_mode.as_deref())?;
        let auto_reset_mode = parse_auto_reset_mode(auto_reset_mode)?;
        let seeds = parse_vector_seed(seed, num_envs)?;
        let overrides = match params {
            Some(params) => crate::params::params_from_py(params)?,
            None => std::collections::BTreeMap::new(),
        };
        let (inner, spec) = make_native_vector_env(
            env_id,
            num_envs,
            seeds,
            render_mode.clone(),
            auto_reset_mode,
            &overrides,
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

    #[new]
    #[pyo3(signature = (env_id, num_envs, *, seed=None, render_mode=None, auto_reset_mode=None, params=None))]
    #[cfg(not(feature = "envs"))]
    fn new(
        env_id: &Bound<'_, PyAny>,
        num_envs: &Bound<'_, PyAny>,
        seed: Option<&Bound<'_, PyAny>>,
        render_mode: Option<&Bound<'_, PyAny>>,
        auto_reset_mode: Option<&Bound<'_, PyAny>>,
        params: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let _ = (env_id, num_envs, seed, render_mode, auto_reset_mode, params);
        Err(envs_unavailable_error())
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
        metadata_to_py(py, &self.spec, self.inner.render_fps())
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
        self.inner.params_py(py, self.num_envs)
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
        #[cfg(not(feature = "envs"))]
        {
            let _ = (self, py, seed, reset_mask, params);
            Err(envs_unavailable_error())
        }

        #[cfg(feature = "envs")]
        {
            let mut seeds = parse_vector_seed(seed, self.num_envs)?;
            let reset_mask = parse_reset_mask(reset_mask, self.num_envs)?;
            // An int seed expands to `seed + lane` for every lane, as in Gymnasium, which then
            // ignores the lanes a mask keeps. Only an explicit per-lane seed on a kept lane is
            // the caller's mistake worth refusing.
            let seed_is_int = seed.is_some_and(|seed| seed.extract::<u64>().is_ok());
            if seed_is_int && let (Some(seeds), Some(mask)) = (seeds.as_mut(), reset_mask.as_ref())
            {
                for (seed, &selected) in seeds.iter_mut().zip(mask) {
                    if !selected {
                        *seed = None;
                    }
                }
            }
            let worker_params = parse_worker_params(params, self.num_envs)?;
            let mut options = VectorResetOptions::new();
            if let Some(reset_mask) = reset_mask {
                options = options.with_reset_mask(reset_mask);
            }
            if let Some(seeds) = seeds.clone() {
                options = options.with_worker_seeds(seeds);
            }
            if let Some(worker_params) = worker_params {
                // Worker options carry both halves, so a per-lane seed and a per-lane parameter
                // write in the same call reach the same lane together instead of one silently
                // replacing the other.
                let worker_options = worker_params
                    .into_iter()
                    .enumerate()
                    .map(|(lane, params)| {
                        let mut lane_options = gymnasium::ResetOptions::new();
                        if let Some(Some(seed)) = seeds.as_ref().map(|seeds| seeds[lane]) {
                            lane_options = lane_options.with_seed(seed);
                        }
                        match params {
                            Some(params) if !params.is_empty() => {
                                let mut info = std::collections::BTreeMap::new();
                                info.insert(
                                    gymnasium::PARAMS_KEY.to_string(),
                                    gymnasium::InfoValue::Map(params),
                                );
                                lane_options.with_info(info)
                            }
                            _ => lane_options,
                        }
                    })
                    .collect::<Vec<_>>();
                options = options.with_worker_options(worker_options);
            }
            self.inner.reset_py(py, options)
        }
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

    fn params_py(&self, py: Python<'_>, num_envs: usize) -> PyResult<Py<PyAny>> {
        #[cfg(not(feature = "envs"))]
        {
            let _ = (py, num_envs);
            match self {
                Self::Unavailable => Err(envs_unavailable_error()),
            }
        }
        #[cfg(feature = "envs")]
        {
            let lanes = pyo3::types::PyList::empty(py);
            for lane in 0..num_envs {
                let map = match self {
                    Self::Discrete(env) => env.worker_params_map(lane),
                    Self::Continuous(env) => env.worker_params_map(lane),
                }
                .map_err(gymnasium_error_to_py)?;
                lanes.append(crate::params::params_to_py(py, &map)?)?;
            }
            Ok(lanes.into_any().unbind())
        }
    }

    fn params_schema_py(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => crate::params::schema_to_py(py, &env.params_schema()),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => crate::params::schema_to_py(py, &env.params_schema()),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => {
                let _ = py;
                Err(envs_unavailable_error())
            }
        }
    }

    fn set_params_py(&mut self, params: &Bound<'_, PyAny>, index: Option<usize>) -> PyResult<()> {
        #[cfg(not(feature = "envs"))]
        {
            let _ = (params, index);
            match self {
                Self::Unavailable => Err(envs_unavailable_error()),
            }
        }
        #[cfg(feature = "envs")]
        {
            let map = crate::params::params_from_py(params)?;
            match (self, index) {
                (Self::Discrete(env), Some(lane)) => env.set_worker_params_map(lane, &map),
                (Self::Continuous(env), Some(lane)) => env.set_worker_params_map(lane, &map),
                (Self::Discrete(env), None) => env.set_all_params_map(&map),
                (Self::Continuous(env), None) => env.set_all_params_map(&map),
            }
            .map_err(gymnasium_error_to_py)
        }
    }

    #[cfg_attr(not(feature = "envs"), allow(dead_code))]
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
                let num_envs = env.num_envs();
                // Both conversions finish before `step` needs a mutable borrow,
                // so the declared shape is read in place instead of copied.
                let action_shape = env.action_space().shape();
                let actions = continuous_actions_from_py(actions, num_envs, action_shape)?;
                let actions = batched_continuous_actions(actions, num_envs, action_shape)?;
                let step = env.step(actions).map_err(gymnasium_error_to_py)?;
                vector_step_to_py(py, step, num_envs)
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

    fn render_fps(&self) -> Option<u32> {
        match self {
            #[cfg(feature = "envs")]
            Self::Discrete(env) => env.render_fps(),
            #[cfg(feature = "envs")]
            Self::Continuous(env) => env.render_fps(),
            #[cfg(not(feature = "envs"))]
            Self::Unavailable => None,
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
pub(crate) fn make_native_vector_env(
    env_id: &str,
    num_envs: usize,
    seeds: Option<Vec<Option<u64>>>,
    render_mode: RenderMode,
    auto_reset_mode: VectorAutoResetMode,
    params: &std::collections::BTreeMap<String, gymnasium::InfoValue>,
) -> PyResult<(NativeVecEnv, EnvSpec)> {
    if num_envs == 0 {
        return Err(PyValueError::new_err(
            "NativeVectorEnv requires num_envs to be greater than zero",
        ));
    }
    PythonConversionBudget::default().charge_elements(num_envs, "vector environment")?;

    let catalog = gymnasium::envs::NativeEnvCatalog::new().map_err(gymnasium_error_to_py)?;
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

    let descriptor = catalog.descriptor(env_id).map_err(gymnasium_error_to_py)?;
    let cfg = gymnasium::envs::NativeVectorEnvConfig::new(env_id, num_envs)
        .with_worker_seeds(seeds)
        .with_render_mode(render_mode)
        .with_auto_reset_mode(auto_reset_mode)
        .with_params_map(params.clone());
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
    let spec = match &env {
        NativeVecEnv::Discrete(env) => env.spec().clone(),
        NativeVecEnv::Continuous(env) => env.spec().clone(),
    };
    Ok((env, spec))
}

#[cfg(not(feature = "envs"))]
#[allow(dead_code)]
pub(crate) fn make_native_vector_env(
    _env_id: &str,
    _num_envs: usize,
    _seeds: Option<Vec<Option<u64>>>,
    _render_mode: RenderMode,
    _auto_reset_mode: VectorAutoResetMode,
    _params: &std::collections::BTreeMap<String, gymnasium::InfoValue>,
) -> PyResult<(NativeVecEnv, EnvSpec)> {
    Err(envs_unavailable_error())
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
        return parse_seed_sequence_bounded(
            list.len(),
            num_envs,
            |index| list.get_item(index),
            budget,
        )
        .map(Some);
    }

    if let Ok(tuple) = seed.cast::<PyTuple>() {
        return parse_seed_sequence_bounded(
            tuple.len(),
            num_envs,
            |index| tuple.get_item(index),
            budget,
        )
        .map(Some);
    }

    if seed.hasattr("tolist")? {
        let shape = optional_shape(seed, "vector seed", budget)?;
        return budget.with_object(seed, "vector seed", |budget| {
            let value = seed.call_method0("tolist")?;
            if let Some(shape) = shape {
                budget.validate_shape(&shape, "vector seed")?;
            }
            parse_vector_seed_bounded(Some(&value), num_envs, budget)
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
                        .map(|name| name.to_string())
                        .unwrap_or_else(|_| "<unknown>".to_string())
                ))
            })
        })
        .collect()
}

#[cfg(feature = "envs")]
type WorkerParams = Vec<Option<std::collections::BTreeMap<String, gymnasium::InfoValue>>>;

#[cfg(feature = "envs")]
/// Parse the `params` argument of a vector reset into one optional map per lane.
///
/// Two shapes are accepted, because both are natural for different callers: a
/// single dict, which is the same level for every lane, and a per-lane sequence
/// of dicts or `None`, which is what a level-design loop assigns when each lane
/// gets its own level. A sequence of the wrong length is refused rather than
/// padded, so a lane never silently keeps the previous level. One conversion
/// budget covers all lane slots and expanded maps, including broadcast copies.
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

    if let Ok(list) = params.cast::<PyList>() {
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
                lanes.push(Some(crate::params::params_from_py_bounded(&item, budget)?));
            }
        }
        return Ok(Some(lanes));
    }

    let shared = crate::params::params_from_py_bounded(params, budget)?;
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

    if let Ok(list) = reset_mask.cast::<PyList>() {
        return parse_bool_sequence_bounded(
            list.len(),
            num_envs,
            |index| list.get_item(index),
            budget,
        )
        .map(Some);
    }

    if let Ok(tuple) = reset_mask.cast::<PyTuple>() {
        return parse_bool_sequence_bounded(
            tuple.len(),
            num_envs,
            |index| tuple.get_item(index),
            budget,
        )
        .map(Some);
    }

    if reset_mask.hasattr("tolist")? {
        let shape = optional_shape(reset_mask, "reset mask", budget)?;
        return budget.with_object(reset_mask, "reset mask", |budget| {
            let value = reset_mask.call_method0("tolist")?;
            if let Some(shape) = shape {
                budget.validate_shape(&shape, "reset mask")?;
            }
            parse_reset_mask_bounded(Some(&value), num_envs, budget)
        });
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
                .unwrap();
            let error = match parse_worker_params(Some(map.as_any()), 2) {
                Ok(_) => panic!("broadcast copies must share the string budget"),
                Err(error) => error,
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
                .unwrap();
            let lanes = PyList::new(py, [&map, &map]).unwrap();
            let error = match parse_worker_params(Some(lanes.as_any()), 2) {
                Ok(_) => panic!("per-lane maps must share the string budget"),
                Err(error) => error,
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
            let error =
                match parse_worker_params(Some(map.as_any()), PYTHON_CONVERSION_MAX_ELEMENTS + 1) {
                    Ok(_) => panic!("outer lane slots must fit the element budget"),
                    Err(error) => error,
                };
            assert!(error.is_instance_of::<PyValueError>(py));
            assert!(error.to_string().contains("element budget exceeded"));
        });
    }

    fn remaining_budget(elements: usize, string_bytes: usize) -> PythonConversionBudget {
        let mut budget = PythonConversionBudget::default();
        budget
            .charge_elements(PYTHON_CONVERSION_MAX_ELEMENTS - elements, "test prefix")
            .unwrap();
        budget
            .charge_string_bytes(
                PYTHON_CONVERSION_MAX_STRING_BYTES - string_bytes,
                "test prefix",
            )
            .unwrap();
        budget
    }

    #[test]
    fn worker_parameter_budget_counts_slots_keys_values_and_utf8_exactly() {
        Python::initialize();
        Python::attach(|py| {
            let map = PyDict::new(py);
            map.set_item("é", 5.0).unwrap();
            let lanes = PyList::new(py, [&map, &map]).unwrap();
            for input in [map.as_any(), lanes.as_any()] {
                // Two lane slots, two keys and two scalar values; two copies of a two-byte key.
                let decoded =
                    parse_worker_params_bounded(Some(input), 2, &mut remaining_budget(6, 4))
                        .unwrap()
                        .unwrap();
                assert_eq!(decoded.len(), 2);
                assert!(decoded.iter().all(|lane| {
                    lane.as_ref().unwrap()["é"] == gymnasium::InfoValue::F64(5.0)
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
                    .unwrap_err();
                    assert!(error.to_string().contains(expected), "{error}");
                }
            }
        });
    }

    #[test]
    fn worker_parameter_budget_preserves_none_empty_maps_and_lane_count_rejection() {
        Python::initialize();
        Python::attach(|py| {
            let empty = PyDict::new(py);
            let map = PyDict::new(py);
            map.set_item("g", 5.0).unwrap();
            let none = py.None().into_bound(py);
            let lanes = PyList::new(py, [none.as_any(), empty.as_any(), map.as_any()]).unwrap();
            let decoded =
                parse_worker_params_bounded(Some(lanes.as_any()), 3, &mut remaining_budget(5, 1))
                    .unwrap()
                    .unwrap();
            assert!(decoded[0].is_none());
            assert!(decoded[1].as_ref().unwrap().is_empty());
            assert_eq!(
                decoded[2].as_ref().unwrap()["g"],
                gymnasium::InfoValue::F64(5.0)
            );
            for input in [None, Some(none.as_any())] {
                assert!(
                    parse_worker_params_bounded(input, 3, &mut remaining_budget(0, 0))
                        .unwrap()
                        .is_none()
                );
            }
            let broadcast =
                parse_worker_params_bounded(Some(empty.as_any()), 3, &mut remaining_budget(3, 0))
                    .unwrap()
                    .unwrap();
            assert!(
                broadcast
                    .iter()
                    .all(|lane| lane.as_ref().unwrap().is_empty())
            );
            let error = parse_worker_params(Some(lanes.as_any()), 2).unwrap_err();
            assert!(error.to_string().contains("exactly 2 entries"), "{error}");
        });
    }
}

#[cfg(all(test, not(feature = "envs")))]
mod tests {
    use super::*;
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::types::PyAnyMethods;

    #[test]
    fn unavailable_reset_does_not_inspect_recursive_python_values() {
        let spec = EnvSpec::new_rs("rs/test_vector_env", "test::Env").unwrap();
        let mut env = PyNativeVectorEnv {
            env_id: spec.id().to_owned(),
            num_envs: usize::MAX,
            render_mode: RenderMode::None,
            auto_reset_mode: VectorAutoResetMode::NextStep,
            spec,
            inner: NativeVecEnv::Unavailable,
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
                .unwrap();
            let error = env
                .reset(py, Some(&object), Some(&object), Some(&object))
                .expect_err("unavailable vector reset must fail before parsing inputs");
            assert!(error.is_instance_of::<PyRuntimeError>(py));
            assert_eq!(
                object.getattr("calls").unwrap().extract::<usize>().unwrap(),
                0
            );
        });
    }
}
