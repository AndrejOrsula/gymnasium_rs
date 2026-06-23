use super::{
    space_extract::{
        extract_box_space, extract_discrete_space, extract_multibinary_space,
        extract_multidiscrete_space, extract_python_env_space,
    },
    transition::{
        call_reset, close_env, expect_step_output, extract_reset_info, extract_step_metadata,
        from_py_env as bind_py_env, make_env, render_env_output, validate_python_action,
    },
    PyTensor,
};
use crate::{
    backend::TensorLike,
    space::{DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace},
    DynSpaceSampleUniform, Env, EnvConfig, GymnasiumError, RenderMode, RenderOutput, ResetReturn,
    Result, Space, StepReturn,
};
use pyo3::{types::PyAnyMethods, FromPyObject, IntoPyObject};

pub struct PythonEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DynSpaceSampleUniform<T, PyTensor<T>>,
    pub observation_space: DynSpaceSampleUniform<T, PyTensor<T>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonDiscreteActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DiscreteSpace,
    pub observation_space: DynSpaceSampleUniform<T, PyTensor<T>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiDiscreteActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiDiscreteSpace<usize>,
    pub observation_space: DynSpaceSampleUniform<T, PyTensor<T>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiBinaryActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiBinarySpace,
    pub observation_space: DynSpaceSampleUniform<T, PyTensor<T>>,
    pub dtype: std::marker::PhantomData<T>,
}

fn render_tensor_env<T>(
    env: &pyo3::Py<pyo3::types::PyAny>,
    render_mode: &RenderMode,
    adapter_name: &str,
) -> Result<Box<dyn RenderOutput>>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py> + 'static,
{
    render_env_output(env, render_mode, |render_output| {
        let render_output = PyTensor::<T>::from_py_any_with_context(
            &render_output,
            &format!("{adapter_name} render output"),
        )?;
        Ok(Box::new(render_output) as Box<dyn RenderOutput>)
    })
}

fn extract_tensor_tuple_item<T>(
    output: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    index: usize,
    context: &str,
) -> Result<PyTensor<T>>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    PyTensor::from_py_any_with_context(&output.get_item(index)?, context)
}

fn extract_tensor_box_bound_values<T>(
    low: &pyo3::Bound<'_, pyo3::PyAny>,
    high: &pyo3::Bound<'_, pyo3::PyAny>,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    Ok((
        extract_tensor_box_bound(low, "Box.low")?,
        extract_tensor_box_bound(high, "Box.high")?,
    ))
}

fn extract_tensor_box_bound<T>(value: &pyo3::Bound<'_, pyo3::PyAny>, label: &str) -> Result<Vec<T>>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    let value = PyTensor::<T>::from_py_any(value).map_err(|err| {
        GymnasiumError::TypeError(format!("Python object {label} is invalid: {err}"))
    })?;

    value.to_vec().map_err(|err| {
        GymnasiumError::TypeError(format!("Python object {label} is invalid: {err}"))
    })
}

fn validate_tensor_observation<T>(
    observation_space: &DynSpaceSampleUniform<T, PyTensor<T>>,
    observation: &PyTensor<T>,
    adapter_name: &str,
    method_name: &str,
) -> Result<()>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    let observation_check = observation_space.check(observation);
    if let Some(issue) = observation_check.issue() {
        return Err(GymnasiumError::ValueError(format!(
            "Observation returned by {adapter_name} {method_name} was rejected by the \
             observation space: {issue}"
        )));
    }

    Ok(())
}

fn with_step_action_context(err: GymnasiumError, context: &str) -> GymnasiumError {
    match err {
        GymnasiumError::SpaceError(message) => {
            GymnasiumError::SpaceError(format!("{context}: {message}"))
        }
        GymnasiumError::TypeError(message) => {
            GymnasiumError::TypeError(format!("{context}: {message}"))
        }
        GymnasiumError::ValueError(message) => {
            GymnasiumError::ValueError(format!("{context}: {message}"))
        }
        err => GymnasiumError::ValueError(format!("{context}: {err}")),
    }
}

fn extract_tensor_adapter_spaces<T, A, F>(
    env: &pyo3::Bound<'_, pyo3::PyAny>,
    extract_action_space: F,
) -> Result<(A, DynSpaceSampleUniform<T, PyTensor<T>>)>
where
    T: Copy
        + num_traits::FromPrimitive
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + for<'py> IntoPyObject<'py>
        + for<'a, 'py> FromPyObject<'a, 'py>
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    F: FnOnce(&pyo3::Bound<'_, pyo3::PyAny>, &str) -> Result<A>,
{
    let action_space = extract_action_space(
        &extract_python_env_space(env, "action_space")?,
        "action_space",
    )?;
    let observation_space = PythonEnv::<T>::extract_space(
        &extract_python_env_space(env, "observation_space")?,
        "observation_space",
    )?;

    Ok((action_space, observation_space))
}

impl<T> Env for PythonEnv<T>
where
    T: Copy
        + num_traits::FromPrimitive
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + for<'py> IntoPyObject<'py>
        + for<'a, 'py> FromPyObject<'a, 'py>
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = PyTensor<T>;
    type ActionDType = T;
    type ActionTensorLike = PyTensor<T>;
    type Config = PythonEnvConfig;
    type ActionSpace = DynSpaceSampleUniform<Self::DType, Self::TensorLike>;
    type ObservationSpace = DynSpaceSampleUniform<Self::DType, Self::TensorLike>;
    type RewardType = f32;
    type InfoType = pyo3::Py<pyo3::types::PyDict>;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let env = make_env(py, &cfg.env_id, &cfg.render_mode)?;
            Self::from_bound_env(cfg, &env)
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        validate_python_action(&self.action_space, &action, "PythonEnv")
            .map_err(|err| with_step_action_context(err, "PythonEnv step action"))?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.as_py_any(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_tensor_tuple_item(&output, 0, "PythonEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonEnv",
                "step",
            )?;

            Ok(StepReturn {
                observation,
                reward,
                terminated,
                truncated,
                info,
            })
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = call_reset(env, self.cfg.seed)?;

            let observation = extract_tensor_tuple_item(&output, 0, "PythonEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_tensor_env::<T>(&self.env, &self.cfg.render_mode, "PythonEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T> Env for PythonDiscreteActionEnv<T>
where
    T: Copy
        + num_traits::FromPrimitive
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + for<'py> IntoPyObject<'py>
        + for<'a, 'py> FromPyObject<'a, 'py>
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = PyTensor<T>;
    type ActionDType = usize;
    type ActionTensorLike = PyTensor<usize>;
    type Config = PythonEnvConfig;
    type ActionSpace = DiscreteSpace;
    type ObservationSpace = DynSpaceSampleUniform<Self::DType, Self::TensorLike>;
    type RewardType = f32;
    type InfoType = pyo3::Py<pyo3::types::PyDict>;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let env = make_env(py, &cfg.env_id, &cfg.render_mode)?;
            Self::from_bound_env(cfg, &env)
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action_context = "PythonDiscreteActionEnv step action";
        validate_python_action(&self.action_space, &action, "PythonDiscreteActionEnv")
            .map_err(|err| with_step_action_context(err, action_context))?;
        let action_values = action
            .to_vec()
            .map_err(|err| with_step_action_context(err, action_context))?;
        let action_value = *action_values.first().ok_or_else(|| {
            with_step_action_context(
                GymnasiumError::ValueError(
                    "Discrete Python action tensor must contain one value".to_string(),
                ),
                action_context,
            )
        })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action_value,))?;
            let output = expect_step_output(output)?;

            let observation =
                extract_tensor_tuple_item(&output, 0, "PythonDiscreteActionEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonDiscreteActionEnv",
                "step",
            )?;

            Ok(StepReturn {
                observation,
                reward,
                terminated,
                truncated,
                info,
            })
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = call_reset(env, self.cfg.seed)?;

            let observation =
                extract_tensor_tuple_item(&output, 0, "PythonDiscreteActionEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_tensor_env::<T>(&self.env, &self.cfg.render_mode, "PythonDiscreteActionEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T> Env for PythonMultiDiscreteActionEnv<T>
where
    T: Copy
        + num_traits::FromPrimitive
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + for<'py> IntoPyObject<'py>
        + for<'a, 'py> FromPyObject<'a, 'py>
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = PyTensor<T>;
    type ActionDType = usize;
    type ActionTensorLike = PyTensor<usize>;
    type Config = PythonEnvConfig;
    type ActionSpace = MultiDiscreteSpace<usize>;
    type ObservationSpace = DynSpaceSampleUniform<Self::DType, Self::TensorLike>;
    type RewardType = f32;
    type InfoType = pyo3::Py<pyo3::types::PyDict>;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let env = make_env(py, &cfg.env_id, &cfg.render_mode)?;
            Self::from_bound_env(cfg, &env)
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        validate_python_action(&self.action_space, &action, "PythonMultiDiscreteActionEnv")
            .map_err(|err| {
                with_step_action_context(err, "PythonMultiDiscreteActionEnv step action")
            })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.as_py_any(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_tensor_tuple_item(
                &output,
                0,
                "PythonMultiDiscreteActionEnv step observation",
            )?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonMultiDiscreteActionEnv",
                "step",
            )?;

            Ok(StepReturn {
                observation,
                reward,
                terminated,
                truncated,
                info,
            })
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = call_reset(env, self.cfg.seed)?;

            let observation = extract_tensor_tuple_item(
                &output,
                0,
                "PythonMultiDiscreteActionEnv reset observation",
            )?;
            let info = extract_reset_info(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonMultiDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_tensor_env::<T>(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiDiscreteActionEnv",
        )
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T> Env for PythonMultiBinaryActionEnv<T>
where
    T: Copy
        + num_traits::FromPrimitive
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + for<'py> IntoPyObject<'py>
        + for<'a, 'py> FromPyObject<'a, 'py>
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = PyTensor<T>;
    type ActionDType = u8;
    type ActionTensorLike = PyTensor<u8>;
    type Config = PythonEnvConfig;
    type ActionSpace = MultiBinarySpace;
    type ObservationSpace = DynSpaceSampleUniform<Self::DType, Self::TensorLike>;
    type RewardType = f32;
    type InfoType = pyo3::Py<pyo3::types::PyDict>;

    fn action_space(&self) -> &Self::ActionSpace {
        &self.action_space
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        &self.observation_space
    }

    fn new(cfg: Self::Config) -> Result<Self>
    where
        Self: Sized,
    {
        pyo3::Python::initialize();
        pyo3::Python::attach(|py| {
            let env = make_env(py, &cfg.env_id, &cfg.render_mode)?;
            Self::from_bound_env(cfg, &env)
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        validate_python_action(&self.action_space, &action, "PythonMultiBinaryActionEnv").map_err(
            |err| with_step_action_context(err, "PythonMultiBinaryActionEnv step action"),
        )?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.as_py_any(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_tensor_tuple_item(
                &output,
                0,
                "PythonMultiBinaryActionEnv step observation",
            )?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonMultiBinaryActionEnv",
                "step",
            )?;

            Ok(StepReturn {
                observation,
                reward,
                terminated,
                truncated,
                info,
            })
        })
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = call_reset(env, self.cfg.seed)?;

            let observation = extract_tensor_tuple_item(
                &output,
                0,
                "PythonMultiBinaryActionEnv reset observation",
            )?;
            let info = extract_reset_info(&output)?;

            validate_tensor_observation(
                &self.observation_space,
                &observation,
                "PythonMultiBinaryActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_tensor_env::<T>(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiBinaryActionEnv",
        )
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T> PythonEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        bind_py_env(cfg, env, Self::from_bound_env)
    }

    fn from_bound_env<'py>(
        cfg: PythonEnvConfig,
        env: &'py pyo3::Bound<'py, pyo3::PyAny>,
    ) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let action_space = Self::extract_space(
            &extract_python_env_space(env, "action_space")?,
            "action_space",
        )?;
        let observation_space = Self::extract_space(
            &extract_python_env_space(env, "observation_space")?,
            "observation_space",
        )?;

        Ok(PythonEnv {
            cfg,
            env: env.clone().unbind(),
            action_space,
            observation_space,
            dtype: std::marker::PhantomData,
        })
    }

    fn extract_space<'py>(
        space: &'py pyo3::Bound<'py, pyo3::PyAny>,
        space_label: &str,
    ) -> Result<DynSpaceSampleUniform<T, PyTensor<T>>>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let space = extract_box_space(space, space_label, extract_tensor_box_bound_values)?;

        Ok(DynSpaceSampleUniform(Box::new(space)))
    }
}

impl<T> PythonDiscreteActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        bind_py_env(cfg, env, Self::from_bound_env)
    }

    fn from_bound_env<'py>(
        cfg: PythonEnvConfig,
        env: &'py pyo3::Bound<'py, pyo3::PyAny>,
    ) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_tensor_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        Ok(PythonDiscreteActionEnv {
            cfg,
            env: env.clone().unbind(),
            action_space,
            observation_space,
            dtype: std::marker::PhantomData,
        })
    }

    fn extract_action_space(
        space: &pyo3::Bound<'_, pyo3::PyAny>,
        space_label: &str,
    ) -> Result<DiscreteSpace> {
        extract_discrete_space(space, space_label, "PythonDiscreteActionEnv")
    }
}

impl<T> PythonMultiBinaryActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        bind_py_env(cfg, env, Self::from_bound_env)
    }

    fn from_bound_env<'py>(
        cfg: PythonEnvConfig,
        env: &'py pyo3::Bound<'py, pyo3::PyAny>,
    ) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_tensor_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        Ok(PythonMultiBinaryActionEnv {
            cfg,
            env: env.clone().unbind(),
            action_space,
            observation_space,
            dtype: std::marker::PhantomData,
        })
    }

    fn extract_action_space(
        space: &pyo3::Bound<'_, pyo3::PyAny>,
        space_label: &str,
    ) -> Result<MultiBinarySpace> {
        extract_multibinary_space(space, space_label, "PythonMultiBinaryActionEnv")
    }
}

impl<T> PythonMultiDiscreteActionEnv<T>
where
    T: crate::DType + for<'py> IntoPyObject<'py> + for<'a, 'py> FromPyObject<'a, 'py>,
{
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        bind_py_env(cfg, env, Self::from_bound_env)
    }

    fn from_bound_env<'py>(
        cfg: PythonEnvConfig,
        env: &'py pyo3::Bound<'py, pyo3::PyAny>,
    ) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_tensor_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        Ok(PythonMultiDiscreteActionEnv {
            cfg,
            env: env.clone().unbind(),
            action_space,
            observation_space,
            dtype: std::marker::PhantomData,
        })
    }

    fn extract_action_space(
        space: &pyo3::Bound<'_, pyo3::PyAny>,
        space_label: &str,
    ) -> Result<MultiDiscreteSpace<usize>> {
        extract_multidiscrete_space(space, space_label, "PythonMultiDiscreteActionEnv")
    }
}

pub struct PythonEnvConfig {
    pub env_id: String,
    pub seed: Option<u64>,
    pub render_mode: RenderMode,
}

impl EnvConfig for PythonEnvConfig {
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}
