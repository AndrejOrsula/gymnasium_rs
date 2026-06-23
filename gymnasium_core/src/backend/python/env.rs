use super::space_extract::{
    extract_box_space, extract_discrete_space, extract_multibinary_space,
    extract_multidiscrete_space, extract_python_env_space,
};
use super::transition::{
    call_reset, close_env, expect_step_output, extract_reset_info, extract_step_metadata,
    from_py_env as bind_py_env, make_env, render_env_output, validate_python_action,
};
use crate::{
    backend::TensorLike,
    space::{DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace},
    DynSpaceSampleUniform, Env, EnvConfig, GymnasiumError, RenderMode, RenderOutput, ResetReturn,
    Result, Space, StepReturn,
};
use pyo3::types::PyAnyMethods;

type NumpyTensor<T> = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
type NumpyDynSpace<T> = DynSpaceSampleUniform<T, NumpyTensor<T>>;

pub struct PythonEnv<T: ::numpy::Element + Clone + 'static> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub observation_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonDiscreteActionEnv<T: ::numpy::Element + Clone + 'static> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DiscreteSpace,
    pub observation_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiDiscreteActionEnv<T: ::numpy::Element + Clone + 'static> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiDiscreteSpace<usize>,
    pub observation_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiBinaryActionEnv<T: ::numpy::Element + Clone + 'static> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiBinarySpace,
    pub observation_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub dtype: std::marker::PhantomData<T>,
}

fn extract_numpy_value<T>(
    value: pyo3::Bound<'_, pyo3::PyAny>,
    context: &str,
) -> Result<pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>
where
    T: numpy::Element + 'static,
{
    let value: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = value.cast_into().map_err(|err| {
        GymnasiumError::TypeError(format!(
            "Python Gymnasium {context} is not a NumPy array: {err}"
        ))
    })?;

    Ok(value.unbind())
}

fn extract_numpy_box_bound_values<T>(
    low: &pyo3::Bound<'_, pyo3::PyAny>,
    high: &pyo3::Bound<'_, pyo3::PyAny>,
) -> Result<(Vec<T>, Vec<T>)>
where
    T: numpy::Element + Clone + 'static,
{
    Ok((
        extract_numpy_box_bound(low, "Box.low")?,
        extract_numpy_box_bound(high, "Box.high")?,
    ))
}

fn extract_numpy_box_bound<T>(value: &pyo3::Bound<'_, pyo3::PyAny>, label: &str) -> Result<Vec<T>>
where
    T: numpy::Element + Clone + 'static,
{
    let value: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = value
        .clone()
        .cast_into()
        .map_err(|err| GymnasiumError::TypeError(format!("NumPy {label} is invalid: {err}")))?;

    value
        .to_owned()
        .unbind()
        .to_vec()
        .map_err(|err| GymnasiumError::TypeError(format!("NumPy {label} is invalid: {err}")))
}

fn extract_numpy_tuple_item<T>(
    output: &pyo3::Bound<'_, pyo3::types::PyTuple>,
    index: usize,
    context: &str,
) -> Result<pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>
where
    T: numpy::Element + 'static,
{
    extract_numpy_value(output.get_item(index)?, context)
}

fn validate_numpy_observation<T>(
    observation_space: &DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    observation: &pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>,
    adapter_name: &str,
    method_name: &str,
) -> Result<()>
where
    T: Copy
        + num_traits::FromPrimitive
        + numpy::Element
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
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

fn render_numpy_env<T>(
    env: &pyo3::Py<pyo3::types::PyAny>,
    render_mode: &RenderMode,
    adapter_name: &str,
) -> Result<Box<dyn RenderOutput>>
where
    T: numpy::Element + 'static,
{
    render_env_output(env, render_mode, |render_output| {
        let render_output =
            extract_numpy_value::<T>(render_output, &format!("{adapter_name} render output"))?;
        Ok(Box::new(render_output) as Box<dyn RenderOutput>)
    })
}

fn extract_numpy_adapter_spaces<T, A, F>(
    env: &pyo3::Bound<'_, pyo3::PyAny>,
    extract_action_space: F,
) -> Result<(A, NumpyDynSpace<T>)>
where
    T: Copy
        + num_traits::FromPrimitive
        + numpy::Element
        + rand::distr::uniform::SampleUniform
        + std::cmp::PartialOrd
        + std::fmt::Debug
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

impl<
        T: Copy
            + num_traits::FromPrimitive
            + numpy::Element
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
    type ActionDType = T;
    type ActionTensorLike = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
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
        validate_python_action(&self.action_space, &action, "PythonEnv")?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.bind(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_numpy_tuple_item(&output, 0, "step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_numpy_observation(&self.observation_space, &observation, "PythonEnv", "step")?;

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

            let observation = extract_numpy_tuple_item(&output, 0, "reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_numpy_observation(
                &self.observation_space,
                &observation,
                "PythonEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_numpy_env::<T>(&self.env, &self.cfg.render_mode, "PythonEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + numpy::Element
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonMultiBinaryActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
    type ActionDType = u8;
    type ActionTensorLike = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;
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
        validate_python_action(&self.action_space, &action, "PythonMultiBinaryActionEnv")?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.bind(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_numpy_tuple_item(&output, 0, "step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_numpy_observation(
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

            let observation = extract_numpy_tuple_item(&output, 0, "reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_numpy_observation(
                &self.observation_space,
                &observation,
                "PythonMultiBinaryActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_numpy_env::<T>(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiBinaryActionEnv",
        )
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + numpy::Element
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonDiscreteActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
    type ActionDType = usize;
    type ActionTensorLike = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;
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
        validate_python_action(&self.action_space, &action, "PythonDiscreteActionEnv")?;
        let action_values = action.to_vec()?;
        let action_value = *action_values.first().ok_or_else(|| {
            GymnasiumError::ValueError(
                "Discrete Python action tensor must contain one value".to_string(),
            )
        })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action_value,))?;
            let output = expect_step_output(output)?;

            let observation = extract_numpy_tuple_item(&output, 0, "step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_numpy_observation(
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

            let observation = extract_numpy_tuple_item(&output, 0, "reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_numpy_observation(
                &self.observation_space,
                &observation,
                "PythonDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_numpy_env::<T>(&self.env, &self.cfg.render_mode, "PythonDiscreteActionEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + numpy::Element
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonMultiDiscreteActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>;
    type ActionDType = usize;
    type ActionTensorLike = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;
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
        validate_python_action(&self.action_space, &action, "PythonMultiDiscreteActionEnv")?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.bind(py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_numpy_tuple_item(&output, 0, "step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_numpy_observation(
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

            let observation = extract_numpy_tuple_item(&output, 0, "reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_numpy_observation(
                &self.observation_space,
                &observation,
                "PythonMultiDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_numpy_env::<T>(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiDiscreteActionEnv",
        )
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T: numpy::Element + Clone + 'static> PythonEnv<T> {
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
    ) -> Result<DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let space = extract_box_space(space, space_label, extract_numpy_box_bound_values)?;

        Ok(DynSpaceSampleUniform(Box::new(space)))
    }
}

impl<T: numpy::Element + Clone + 'static> PythonDiscreteActionEnv<T> {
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
            extract_numpy_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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

impl<T: numpy::Element + Clone + 'static> PythonMultiBinaryActionEnv<T> {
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
            extract_numpy_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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

impl<T: numpy::Element + Clone + 'static> PythonMultiDiscreteActionEnv<T> {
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
            extract_numpy_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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
    /// The seed for the pseudo-random number generator of the environment.
    fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// The render mode of the environment.
    fn render_mode(&self) -> RenderMode {
        self.render_mode.clone()
    }
}
