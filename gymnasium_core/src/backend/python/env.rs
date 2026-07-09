// The public `Python*Env` structs are generic over a crate-private
// `ObsElement` bound, which is the single knob that unifies the NumPy and
// Python-object backends. The trait is an implementation detail and is not
// re-exported, so the `private_bounds` lint is intentionally allowed here.
#![allow(private_bounds)]

use super::env_backend::{
    action_to_py, extract_box_bounds, extract_obs, render_output, validate_obs, wrap_action_err,
    ObsElement, ObsTensor,
};
use super::space_extract::{
    extract_box_space, extract_discrete_space, extract_multibinary_space,
    extract_multidiscrete_space, extract_python_env_space,
};
use super::transition::{
    call_reset, close_env, expect_step_output, extract_reset_info, extract_step_metadata,
    from_py_env as bind_py_env, make_env, validate_python_action,
};
use crate::{
    backend::TensorLike,
    space::{DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace},
    DynSpaceSampleUniform, Env, EnvConfig, GymnasiumError, RenderMode, RenderOutput, ResetReturn,
    Result, StepReturn,
};
use pyo3::types::PyAnyMethods;

type ObsDynSpace<T> = DynSpaceSampleUniform<T, ObsTensor<T>>;

pub struct PythonEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: ObsDynSpace<T>,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonDiscreteActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DiscreteSpace,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiDiscreteActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiDiscreteSpace<usize>,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
}

pub struct PythonMultiBinaryActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiBinarySpace,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
}

fn extract_adapter_spaces<T, A, F>(
    env: &pyo3::Bound<'_, pyo3::PyAny>,
    extract_action_space: F,
) -> Result<(A, ObsDynSpace<T>)>
where
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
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
            + crate::DType
            + ObsElement
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = ObsTensor<T>;
    type ActionDType = T;
    type ActionTensorLike = ObsTensor<T>;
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
            .map_err(|err| wrap_action_err(err, "PythonEnv step action"))?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action_to_py(&action, py),))?;
            let output = expect_step_output(output)?;

            let observation = extract_obs(&output, 0, "PythonEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_obs(&self.observation_space, &observation, "PythonEnv", "step")?;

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

            let observation = extract_obs(&output, 0, "PythonEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_obs(&self.observation_space, &observation, "PythonEnv", "reset")?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_output::<T>(&self.env, &self.cfg.render_mode, "PythonEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + crate::DType
            + ObsElement
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonMultiBinaryActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = ObsTensor<T>;
    type ActionDType = u8;
    type ActionTensorLike = ObsTensor<u8>;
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
        validate_python_action(&self.action_space, &action, "PythonMultiBinaryActionEnv")
            .map_err(|err| wrap_action_err(err, "PythonMultiBinaryActionEnv step action"))?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action_to_py(&action, py),))?;
            let output = expect_step_output(output)?;

            let observation =
                extract_obs(&output, 0, "PythonMultiBinaryActionEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_obs(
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

            let observation =
                extract_obs(&output, 0, "PythonMultiBinaryActionEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_obs(
                &self.observation_space,
                &observation,
                "PythonMultiBinaryActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_output::<T>(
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
            + crate::DType
            + ObsElement
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonDiscreteActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = ObsTensor<T>;
    type ActionDType = usize;
    type ActionTensorLike = ObsTensor<usize>;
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
            .map_err(|err| wrap_action_err(err, action_context))?;
        let action_values = action
            .to_vec()
            .map_err(|err| wrap_action_err(err, action_context))?;
        let action_value = *action_values.first().ok_or_else(|| {
            wrap_action_err(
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

            let observation = extract_obs(&output, 0, "PythonDiscreteActionEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_obs(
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

            let observation = extract_obs(&output, 0, "PythonDiscreteActionEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_obs(
                &self.observation_space,
                &observation,
                "PythonDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_output::<T>(&self.env, &self.cfg.render_mode, "PythonDiscreteActionEnv")
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + crate::DType
            + ObsElement
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonMultiDiscreteActionEnv<T>
where
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    type DType = T;
    type TensorLike = ObsTensor<T>;
    type ActionDType = usize;
    type ActionTensorLike = ObsTensor<usize>;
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
            .map_err(|err| wrap_action_err(err, "PythonMultiDiscreteActionEnv step action"))?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action_to_py(&action, py),))?;
            let output = expect_step_output(output)?;

            let observation =
                extract_obs(&output, 0, "PythonMultiDiscreteActionEnv step observation")?;
            let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

            validate_obs(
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

            let observation =
                extract_obs(&output, 0, "PythonMultiDiscreteActionEnv reset observation")?;
            let info = extract_reset_info(&output)?;

            validate_obs(
                &self.observation_space,
                &observation,
                "PythonMultiDiscreteActionEnv",
                "reset",
            )?;

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        render_output::<T>(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiDiscreteActionEnv",
        )
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T: crate::DType + ObsElement> PythonEnv<T> {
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
    ) -> Result<ObsDynSpace<T>>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let space = extract_box_space(space, space_label, extract_box_bounds::<T>)?;

        Ok(DynSpaceSampleUniform(Box::new(space)))
    }
}

impl<T: crate::DType + ObsElement> PythonDiscreteActionEnv<T> {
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
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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

impl<T: crate::DType + ObsElement> PythonMultiBinaryActionEnv<T> {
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
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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

impl<T: crate::DType + ObsElement> PythonMultiDiscreteActionEnv<T> {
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
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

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
