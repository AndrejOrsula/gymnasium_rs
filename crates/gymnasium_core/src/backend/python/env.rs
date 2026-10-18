// The public `Python*Env` structs are generic over a crate-private
// `ObsElement` bound, which is the single knob that unifies the NumPy and
// Python-object backends. The trait is an implementation detail and is not
// re-exported, so the `private_bounds` lint is intentionally allowed here.
#![expect(
    private_bounds,
    reason = "the backend trait is an implementation detail and is not re-exported"
)]

use super::env_backend::{
    ObsElement, ObsTensor, action_to_py, extract_box_bounds, extract_obs, render_output,
    snapshot_action, validate_obs, wrap_action_err,
};
use super::space_extract::{
    extract_box_space, extract_discrete_space, extract_multibinary_space,
    extract_multidiscrete_space, extract_python_env_space,
};
use super::transition::{
    call_reset, close_env, close_on_build_error, expect_step_output, extract_reset_info,
    extract_step_metadata, from_py_env as bind_py_env, make_env, python_render_fps,
    validate_python_action,
};
use crate::{
    DynSpaceSampleUniform, Env, EnvConfig, EnvironmentOperation, GymnasiumError, InfoValue,
    MutationDisposition, RenderMode, RenderOutput, ResetOptions, ResetReturn, Result, StepReturn,
    backend::TensorLike,
    space::{DiscreteSpace, MultiBinarySpace, MultiDiscreteSpace},
    utils::error::{environment_operation_error as operation_error, provider_unknown},
};
use pyo3::types::PyAnyMethods;
use std::collections::BTreeMap;

type ObsDynSpace<T> = DynSpaceSampleUniform<T, ObsTensor<T>>;
type PythonResetOutput<T> = (ObsTensor<T>, pyo3::Py<pyo3::types::PyDict>);
type PythonStepOutput<T> = (ObsTensor<T>, f32, bool, bool, pyo3::Py<pyo3::types::PyDict>);

#[derive(Debug)]
pub struct PythonEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: ObsDynSpace<T>,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
    /// The configured seed, cleared by the first reset that reaches the
    /// provider. Mirrors Python Gymnasium: the configured seed applies only to
    /// the first reset; subsequent resets advance the environment's own
    /// internal RNG instead of pinning it back to the same seed. A reset
    /// refused before the provider runs (`Unchanged`) keeps it.
    pending_seed: Option<u64>,
}

#[derive(Debug)]
pub struct PythonDiscreteActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DiscreteSpace,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
    /// See [`PythonEnv::pending_seed`].
    pending_seed: Option<u64>,
}

#[derive(Debug)]
pub struct PythonMultiDiscreteActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiDiscreteSpace<usize>,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
    /// See [`PythonEnv::pending_seed`].
    pending_seed: Option<u64>,
}

#[derive(Debug)]
pub struct PythonMultiBinaryActionEnv<T: crate::DType + ObsElement> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: MultiBinarySpace,
    pub observation_space: ObsDynSpace<T>,
    pub dtype: std::marker::PhantomData<T>,
    /// See [`PythonEnv::pending_seed`].
    pending_seed: Option<u64>,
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
        + PartialOrd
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

/// Shared body of every adapter's `Env::reset`: takes the pending seed,
/// resets the Python env, and extracts+validates the resulting observation.
/// Returned as a plain tuple (rather than [`ResetReturn`]) so this stays
/// generic over `T` alone; call sites convert via [`Into::into`].
fn python_reset<T>(
    env: &pyo3::Py<pyo3::types::PyAny>,
    pending_seed: &mut Option<u64>,
    obs_space: &ObsDynSpace<T>,
    label: &str,
    info: Option<&BTreeMap<String, InfoValue>>,
) -> Result<PythonResetOutput<T>>
where
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
        + rand::distr::uniform::SampleUniform
        + PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let seed = *pending_seed;
    python_reset_attempt(env, pending_seed, obs_space, label, seed, info)
}

fn python_reset_attempt<T>(
    env: &pyo3::Py<pyo3::types::PyAny>,
    pending_seed: &mut Option<u64>,
    obs_space: &ObsDynSpace<T>,
    label: &str,
    seed: Option<u64>,
    info: Option<&BTreeMap<String, InfoValue>>,
) -> Result<PythonResetOutput<T>>
where
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
        + rand::distr::uniform::SampleUniform
        + PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let result = pyo3::Python::attach(|py| {
        let env = env.bind(py);
        let output = call_reset(env, seed, info)?;

        let observation = extract_obs(&output, 0, format_args!("{label} reset observation"))
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;
        let info = extract_reset_info(&output)
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;

        validate_obs(obs_space, &observation, label, "reset")
            .map_err(|err| provider_unknown(EnvironmentOperation::Reset, err))?;

        Ok((observation, info))
    });

    let provider_was_called = !matches!(
        &result,
        Err(GymnasiumError::EnvironmentOperationError {
            operation: EnvironmentOperation::Reset,
            disposition: MutationDisposition::Unchanged,
            ..
        })
    );
    if provider_was_called {
        *pending_seed = None;
    }

    result
}

/// Shared `Env::reset_with` path for all four Python adapters. An explicit seed
/// takes precedence over the configured pending seed and is consumed by this
/// reset; reset metadata is forwarded as Python's `options` dictionary.
fn python_reset_with_options<T>(
    env: &pyo3::Py<pyo3::types::PyAny>,
    pending_seed: &mut Option<u64>,
    obs_space: &ObsDynSpace<T>,
    label: &str,
    options: ResetOptions,
) -> Result<PythonResetOutput<T>>
where
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
        + rand::distr::uniform::SampleUniform
        + PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let seed = options.seed().or(*pending_seed);
    let info = (!options.info().is_empty()).then_some(options.info());
    python_reset_attempt(env, pending_seed, obs_space, label, seed, info)
}

/// Shared tail of every adapter's `Env::step`, starting right after the
/// action-specific `env.step(...)` call has produced its raw output: expects
/// the tuple shape, extracts+validates the observation, and gathers the rest
/// of the transition. Returned as a plain tuple; call sites convert via
/// [`Into::into`].
fn python_step_tail<T>(
    output: pyo3::Bound<'_, pyo3::PyAny>,
    obs_space: &ObsDynSpace<T>,
    label: &str,
) -> Result<PythonStepOutput<T>>
where
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
        + rand::distr::uniform::SampleUniform
        + PartialOrd
        + std::fmt::Debug
        + 'static,
    <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
{
    let output = expect_step_output(output)?;

    let observation = extract_obs(&output, 0, format_args!("{label} step observation"))?;
    let (reward, terminated, truncated, info) = extract_step_metadata(&output)?;

    validate_obs(obs_space, &observation, label, "step")?;

    Ok((observation, reward, terminated, truncated, info))
}

/// Shared tail of every adapter's `from_bound_env`: the `pending_seed`/`cfg`/
/// `env`/`dtype` fields are always derived from `cfg` and `env` the same way,
/// only `action_space`/`observation_space` differ per adapter.
fn python_env_ctor_fields<T>(
    cfg: PythonEnvConfig,
    env: &pyo3::Bound<'_, pyo3::PyAny>,
) -> (
    Option<u64>,
    PythonEnvConfig,
    pyo3::Py<pyo3::types::PyAny>,
    std::marker::PhantomData<T>,
) {
    (
        cfg.seed,
        cfg,
        env.clone().unbind(),
        std::marker::PhantomData,
    )
}

impl<
    T: Copy
        + num_traits::FromPrimitive
        + crate::DType
        + ObsElement
        + rand::distr::uniform::SampleUniform
        + PartialOrd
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
            close_on_build_error(&env, Self::from_bound_env(cfg, &env))
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = snapshot_action(action).map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, "PythonEnv step action"),
            )
        })?;
        validate_python_action(&self.action_space, &action, "PythonEnv").map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, "PythonEnv step action"),
            )
        })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let action = action_to_py(&action, env).map_err(|err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    err,
                )
            })?;
            let output = env
                .call_method1("step", (action,))
                .map_err(GymnasiumError::from)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            python_step_tail(output, &self.observation_space, "PythonEnv")
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))
        })
        .map(Into::into)
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonEnv",
            None,
        )
        .map(Into::into)
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset_with_options(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonEnv",
            options,
        )
        .map(Into::into)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        render_output(&self.env, &self.cfg.render_mode, "PythonEnv")
    }

    fn render_fps(&self) -> Option<u32> {
        python_render_fps(&self.env)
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
        + PartialOrd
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
            close_on_build_error(&env, Self::from_bound_env(cfg, &env))
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = snapshot_action(action).map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, "PythonMultiBinaryActionEnv step action"),
            )
        })?;
        validate_python_action(&self.action_space, &action, "PythonMultiBinaryActionEnv").map_err(
            |err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    wrap_action_err(err, "PythonMultiBinaryActionEnv step action"),
                )
            },
        )?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let action = action_to_py(&action, env).map_err(|err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    err,
                )
            })?;
            let output = env
                .call_method1("step", (action,))
                .map_err(GymnasiumError::from)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            python_step_tail(
                output,
                &self.observation_space,
                "PythonMultiBinaryActionEnv",
            )
            .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))
        })
        .map(Into::into)
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonMultiBinaryActionEnv",
            None,
        )
        .map(Into::into)
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset_with_options(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonMultiBinaryActionEnv",
            options,
        )
        .map(Into::into)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        render_output(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiBinaryActionEnv",
        )
    }

    fn render_fps(&self) -> Option<u32> {
        python_render_fps(&self.env)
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
        + PartialOrd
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
            close_on_build_error(&env, Self::from_bound_env(cfg, &env))
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action_context = "PythonDiscreteActionEnv step action";
        let action = snapshot_action(action).map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, action_context),
            )
        })?;
        validate_python_action(&self.action_space, &action, "PythonDiscreteActionEnv").map_err(
            |err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    wrap_action_err(err, action_context),
                )
            },
        )?;
        let action_values = action.to_vec().map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, action_context),
            )
        })?;
        let action_value = *action_values.first().ok_or_else(|| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(
                    GymnasiumError::ValueError(
                        "Discrete Python action tensor must contain one value".to_string(),
                    ),
                    action_context,
                ),
            )
        })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env
                .call_method1("step", (action_value,))
                .map_err(GymnasiumError::from)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            python_step_tail(output, &self.observation_space, "PythonDiscreteActionEnv")
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))
        })
        .map(Into::into)
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonDiscreteActionEnv",
            None,
        )
        .map(Into::into)
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset_with_options(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonDiscreteActionEnv",
            options,
        )
        .map(Into::into)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        render_output(&self.env, &self.cfg.render_mode, "PythonDiscreteActionEnv")
    }

    fn render_fps(&self) -> Option<u32> {
        python_render_fps(&self.env)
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
        + PartialOrd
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
            close_on_build_error(&env, Self::from_bound_env(cfg, &env))
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action = snapshot_action(action).map_err(|err| {
            operation_error(
                EnvironmentOperation::Step,
                MutationDisposition::Unchanged,
                wrap_action_err(err, "PythonMultiDiscreteActionEnv step action"),
            )
        })?;
        validate_python_action(&self.action_space, &action, "PythonMultiDiscreteActionEnv")
            .map_err(|err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    wrap_action_err(err, "PythonMultiDiscreteActionEnv step action"),
                )
            })?;

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let action = action_to_py(&action, env).map_err(|err| {
                operation_error(
                    EnvironmentOperation::Step,
                    MutationDisposition::Unchanged,
                    err,
                )
            })?;
            let output = env
                .call_method1("step", (action,))
                .map_err(GymnasiumError::from)
                .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))?;
            python_step_tail(
                output,
                &self.observation_space,
                "PythonMultiDiscreteActionEnv",
            )
            .map_err(|err| provider_unknown(EnvironmentOperation::Step, err))
        })
        .map(Into::into)
    }

    fn reset(&mut self) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonMultiDiscreteActionEnv",
            None,
        )
        .map(Into::into)
    }

    fn reset_with(&mut self, options: ResetOptions) -> Result<ResetReturn<Self>>
    where
        Self: Sized,
    {
        python_reset_with_options(
            &self.env,
            &mut self.pending_seed,
            &self.observation_space,
            "PythonMultiDiscreteActionEnv",
            options,
        )
        .map(Into::into)
    }

    fn render(&mut self) -> Result<RenderOutput> {
        render_output(
            &self.env,
            &self.cfg.render_mode,
            "PythonMultiDiscreteActionEnv",
        )
    }

    fn render_fps(&self) -> Option<u32> {
        python_render_fps(&self.env)
    }

    fn close(&mut self) -> Result<()> {
        close_env(&self.env)
    }
}

impl<T: crate::DType + ObsElement> PythonEnv<T> {
    /// Bind an existing Python Gymnasium environment whose action and
    /// observation spaces are both `Box` spaces of `T`.
    ///
    /// # Errors
    ///
    /// Returns [`GymnasiumError::VersionMismatchError`] when the installed
    /// Python `gymnasium` package has a different major version than the one
    /// `gymnasium_sys` was generated against, and [`GymnasiumError::PyError`]
    /// when that version cannot be read. Returns [`GymnasiumError::SpaceError`]
    /// when `env` lacks a readable `action_space` or `observation_space`, or a
    /// space is of an unsupported kind or has missing or invalid attributes or
    /// bounds,
    /// [`GymnasiumError::UnsupportedPythonSpace`] when either space is an
    /// integer space (`Discrete`, `MultiBinary` or `MultiDiscrete`) rather than
    /// `Box`, and [`GymnasiumError::TypeError`] when a space cannot be
    /// classified or its values converted to the element type. On any of these
    /// failures `env.close()` is called once; if it also raises, the result is
    /// [`GymnasiumError::PrimaryAndCleanupError`].
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + PartialOrd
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
            + PartialOrd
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

        let (pending_seed, cfg, env, dtype) = python_env_ctor_fields(cfg, env);

        Ok(Self {
            cfg,
            env,
            action_space,
            observation_space,
            dtype,
            pending_seed,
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
            + PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let space = extract_box_space(space, space_label, extract_box_bounds::<T>)?;

        Ok(DynSpaceSampleUniform::new(space))
    }
}

impl<T: crate::DType + ObsElement> PythonDiscreteActionEnv<T> {
    /// Bind an existing Python Gymnasium environment with a `Discrete` action
    /// space and a `Box` observation space of `T`.
    ///
    /// # Errors
    ///
    /// The action space must be `Discrete`; any other kind is rejected with
    /// [`GymnasiumError::SpaceError`].
    ///
    /// Returns [`GymnasiumError::VersionMismatchError`] when the installed
    /// Python `gymnasium` package has a different major version than the one
    /// `gymnasium_sys` was generated against, and [`GymnasiumError::PyError`]
    /// when that version cannot be read. Returns [`GymnasiumError::SpaceError`]
    /// when `env` lacks a readable `action_space` or `observation_space`, or a
    /// space is of an unsupported kind or has missing or invalid attributes or
    /// bounds,
    /// [`GymnasiumError::UnsupportedPythonSpace`] when the observation space is
    /// an integer space (`Discrete`, `MultiBinary` or `MultiDiscrete`) rather
    /// than `Box`, and [`GymnasiumError::TypeError`] when a space cannot be
    /// classified or its values converted to the element type. On any of these
    /// failures `env.close()` is called once; if it also raises, the result is
    /// [`GymnasiumError::PrimaryAndCleanupError`].
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + PartialOrd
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
            + PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        let (pending_seed, cfg, env, dtype) = python_env_ctor_fields(cfg, env);

        Ok(Self {
            cfg,
            env,
            action_space,
            observation_space,
            dtype,
            pending_seed,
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
    /// Bind an existing Python Gymnasium environment with a `MultiBinary`
    /// action space and a `Box` observation space of `T`.
    ///
    /// # Errors
    ///
    /// The action space must be `MultiBinary`; any other kind is rejected with
    /// [`GymnasiumError::SpaceError`].
    ///
    /// Returns [`GymnasiumError::VersionMismatchError`] when the installed
    /// Python `gymnasium` package has a different major version than the one
    /// `gymnasium_sys` was generated against, and [`GymnasiumError::PyError`]
    /// when that version cannot be read. Returns [`GymnasiumError::SpaceError`]
    /// when `env` lacks a readable `action_space` or `observation_space`, or a
    /// space is of an unsupported kind or has missing or invalid attributes or
    /// bounds,
    /// [`GymnasiumError::UnsupportedPythonSpace`] when the observation space is
    /// an integer space (`Discrete`, `MultiBinary` or `MultiDiscrete`) rather
    /// than `Box`, and [`GymnasiumError::TypeError`] when a space cannot be
    /// classified or its values converted to the element type. On any of these
    /// failures `env.close()` is called once; if it also raises, the result is
    /// [`GymnasiumError::PrimaryAndCleanupError`].
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + PartialOrd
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
            + PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        let (pending_seed, cfg, env, dtype) = python_env_ctor_fields(cfg, env);

        Ok(Self {
            cfg,
            env,
            action_space,
            observation_space,
            dtype,
            pending_seed,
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
    /// Bind an existing Python Gymnasium environment with a `MultiDiscrete`
    /// action space and a `Box` observation space of `T`.
    ///
    /// # Errors
    ///
    /// The action space must be `MultiDiscrete`; any other kind is rejected
    /// with [`GymnasiumError::SpaceError`].
    ///
    /// Returns [`GymnasiumError::VersionMismatchError`] when the installed
    /// Python `gymnasium` package has a different major version than the one
    /// `gymnasium_sys` was generated against, and [`GymnasiumError::PyError`]
    /// when that version cannot be read. Returns [`GymnasiumError::SpaceError`]
    /// when `env` lacks a readable `action_space` or `observation_space`, or a
    /// space is of an unsupported kind or has missing or invalid attributes or
    /// bounds,
    /// [`GymnasiumError::UnsupportedPythonSpace`] when the observation space is
    /// an integer space (`Discrete`, `MultiBinary` or `MultiDiscrete`) rather
    /// than `Box`, and [`GymnasiumError::TypeError`] when a space cannot be
    /// classified or its values converted to the element type. On any of these
    /// failures `env.close()` is called once; if it also raises, the result is
    /// [`GymnasiumError::PrimaryAndCleanupError`].
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distr::uniform::SampleUniform
            + PartialOrd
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
            + PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distr::uniform::SampleUniform>::Sampler: Clone,
    {
        let (action_space, observation_space) =
            extract_adapter_spaces::<T, _, _>(env, Self::extract_action_space)?;

        let (pending_seed, cfg, env, dtype) = python_env_ctor_fields(cfg, env);

        Ok(Self {
            cfg,
            env,
            action_space,
            observation_space,
            dtype,
            pending_seed,
        })
    }

    fn extract_action_space(
        space: &pyo3::Bound<'_, pyo3::PyAny>,
        space_label: &str,
    ) -> Result<MultiDiscreteSpace<usize>> {
        extract_multidiscrete_space(space, space_label, "PythonMultiDiscreteActionEnv")
    }
}

#[derive(Debug)]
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
