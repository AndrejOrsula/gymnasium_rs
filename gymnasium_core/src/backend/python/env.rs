use crate::{
    space::BoxSpace, DynSpaceSampleUniform, Env, EnvConfig, GymnasiumError, RenderMode,
    RenderOutput, ResetReturn, Result, Space, StepReturn,
};
use numpy::PyArrayMethods;
use pyo3::types::{IntoPyDict, PyAnyMethods, PyDict, PyTuple};

pub struct PythonEnv<T: ::numpy::Element + Clone + 'static> {
    pub cfg: PythonEnvConfig,
    pub env: pyo3::Py<pyo3::types::PyAny>,
    pub action_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub observation_space: DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>,
    pub dtype: std::marker::PhantomData<T>,
}

impl<
        T: Copy
            + num_traits::FromPrimitive
            + numpy::Element
            + rand::distributions::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
    > Env for PythonEnv<T>
where
    <T as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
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
            let gymnasium = py.import("gymnasium")?;
            let env = if cfg.render_mode == RenderMode::None {
                gymnasium.call_method1("make", (&cfg.env_id,))?
            } else {
                let kwargs = [("render_mode", cfg.render_mode.to_string_py())].into_py_dict(py)?;
                gymnasium.call_method("make", (&cfg.env_id,), Some(&kwargs))?
            };

            Self::from_bound_env(cfg, &env)
        })
    }

    fn step(&mut self, action: Self::ActionTensorLike) -> Result<StepReturn<Self>>
    where
        Self: Sized,
    {
        let action_check = self.action_space.check(&action);
        if let Some(issue) = action_check.issue() {
            return Err(GymnasiumError::ValueError(format!(
                "Action rejected by PythonEnv action space: {issue}"
            )));
        }

        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let output = env.call_method1("step", (action.bind(py),))?;
            let output = output.cast_into::<PyTuple>().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python Gymnasium env.step did not return a tuple: {err}"
                ))
            })?;

            let output_len = output.len()?;
            if output_len != 5 {
                return Err(GymnasiumError::ValueError(format!(
                    "Python Gymnasium env.step must return 5 values, got {}",
                    output_len
                )));
            }

            let observation: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> =
                output.get_item(0)?.cast_into().map_err(|err| {
                    GymnasiumError::TypeError(format!(
                        "Python Gymnasium step observation is not a NumPy array: {err}"
                    ))
                })?;
            let observation = observation.unbind();

            let reward = output.get_item(1)?.extract()?;
            let terminated = output.get_item(2)?.extract()?;
            let truncated = output.get_item(3)?.extract()?;
            let info: pyo3::Bound<PyDict> = output.get_item(4)?.cast_into().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python Gymnasium step info is not a dict: {err}"
                ))
            })?;
            let info = info.unbind();

            let observation_check = self.observation_space.check(&observation);
            if let Some(issue) = observation_check.issue() {
                return Err(GymnasiumError::ValueError(format!(
                    "Observation returned by PythonEnv step was rejected by the observation space: \
                     {issue}"
                )));
            }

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
            let output = if let Some(seed) = self.cfg.seed {
                let kwargs = [("seed", seed)].into_py_dict(py)?;
                env.call_method("reset", (), Some(&kwargs))
            } else {
                env.call_method0("reset")
            }?;
            let output = output.cast_into::<PyTuple>().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python Gymnasium env.reset did not return a tuple: {err}"
                ))
            })?;

            let output_len = output.len()?;
            if output_len != 2 {
                return Err(GymnasiumError::ValueError(format!(
                    "Python Gymnasium env.reset must return 2 values, got {}",
                    output_len
                )));
            }

            let observation: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> =
                output.get_item(0)?.cast_into().map_err(|err| {
                    GymnasiumError::TypeError(format!(
                        "Python Gymnasium reset observation is not a NumPy array: {err}"
                    ))
                })?;
            let observation = observation.unbind();

            let info: pyo3::Bound<PyDict> = output.get_item(1)?.cast_into().map_err(|err| {
                GymnasiumError::TypeError(format!(
                    "Python Gymnasium reset info is not a dict: {err}"
                ))
            })?;
            let info = info.unbind();

            let observation_check = self.observation_space.check(&observation);
            if let Some(issue) = observation_check.issue() {
                return Err(GymnasiumError::ValueError(format!(
                    "Observation returned by PythonEnv reset was rejected by the observation \
                     space: {issue}"
                )));
            }

            Ok(ResetReturn { observation, info })
        })
    }

    fn render(&mut self) -> Result<Box<dyn RenderOutput>> {
        match &self.cfg.render_mode {
            RenderMode::Image => pyo3::Python::attach(|py| {
                let env = self.env.bind(py);
                let render_output = env.call_method0("render")?;

                let render_output: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> =
                    render_output.cast_into().map_err(|err| {
                        GymnasiumError::TypeError(format!(
                            "Python Gymnasium render output is not a NumPy array: {err}"
                        ))
                    })?;
                let render_output = render_output.unbind();

                Ok(Box::new(render_output) as Box<dyn RenderOutput>)
            }),
            RenderMode::Text => pyo3::Python::attach(|py| {
                let env = self.env.bind(py);
                let render_output = env.call_method0("render")?;

                let render_output: String = render_output.extract()?;

                Ok(Box::new(render_output) as Box<dyn RenderOutput>)
            }),
            RenderMode::Human | RenderMode::Other(_) => pyo3::Python::attach(|py| {
                let env = self.env.bind(py);
                let _render_output = env.call_method0("render")?;

                Ok(Box::new(()) as Box<dyn RenderOutput>)
            }),
            RenderMode::None => Ok(Box::new(())),
        }
    }

    fn close(&mut self) -> Result<()> {
        pyo3::Python::attach(|py| {
            let env = self.env.bind(py);
            let _ = env.call_method0("close")?;
            Ok(())
        })
    }
}

impl<T: numpy::Element + Clone + 'static> PythonEnv<T> {
    pub fn from_py_env(cfg: PythonEnvConfig, env: pyo3::Py<pyo3::types::PyAny>) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distributions::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
    {
        pyo3::Python::attach(|py| Self::from_bound_env(cfg, env.bind(py)))
    }

    fn from_bound_env<'py>(
        cfg: PythonEnvConfig,
        env: &'py pyo3::Bound<'py, pyo3::PyAny>,
    ) -> Result<Self>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distributions::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
    {
        let action_space = Self::extract_space(&env.getattr("action_space")?)?;
        let observation_space = Self::extract_space(&env.getattr("observation_space")?)?;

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
    ) -> Result<DynSpaceSampleUniform<T, pyo3::Py<numpy::PyArray<T, numpy::IxDyn>>>>
    where
        T: Copy
            + num_traits::FromPrimitive
            + rand::distributions::uniform::SampleUniform
            + std::cmp::PartialOrd
            + std::fmt::Debug
            + 'static,
        <T as rand::distributions::uniform::SampleUniform>::Sampler: Clone,
    {
        let space_name: String = space.getattr("__class__")?.getattr("__name__")?.extract()?;

        Result::Ok(match space_name.as_str() {
            "Box" => {
                let shape = space.getattr("shape")?.extract::<Vec<usize>>()?;

                let low: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = space
                    .getattr("low")?
                    .cast_into()
                    .map_err(|err| GymnasiumError::TypeError(err.to_string()))?;
                let high: pyo3::Bound<numpy::PyArray<T, numpy::IxDyn>> = space
                    .getattr("high")?
                    .cast_into()
                    .map_err(|err| GymnasiumError::TypeError(err.to_string()))?;

                // Simplify by checking if bounds are identical
                let low = low.readonly();
                let high = high.readonly();
                let low_slice = low.as_slice().map_err(|err| {
                    GymnasiumError::SpaceError(format!("Box.low must be contiguous: {err}"))
                })?;
                let high_slice = high.as_slice().map_err(|err| {
                    GymnasiumError::SpaceError(format!("Box.high must be contiguous: {err}"))
                })?;

                if low_slice.is_empty() || high_slice.is_empty() {
                    return Err(GymnasiumError::SpaceError(
                        "Box.low and Box.high must contain at least one element".to_string(),
                    ));
                }

                let mut all_identical = true;
                let first_low = low_slice[0];
                let first_high = high_slice[0];
                for i in 1..low_slice.len() {
                    if low_slice[i] != first_low || high_slice[i] != first_high {
                        all_identical = false;
                        break;
                    }
                }

                let space = if all_identical {
                    BoxSpace::new_identical_bounds(shape, first_low, first_high)?
                } else {
                    let bounds = low_slice
                        .iter()
                        .zip(high_slice.iter())
                        .map(|(&l, &h)| (l, h))
                        .collect::<Vec<_>>();
                    BoxSpace::new_independent_bounds(shape, bounds)?
                };

                DynSpaceSampleUniform(Box::new(space))
            }
            "Discrete" => {
                return Err(GymnasiumError::SpaceError(
                    "Discrete Python spaces need typed integer action support before they can be \
                     represented by PythonEnv<T>"
                        .to_string(),
                ));
            }
            _ => {
                return Err(GymnasiumError::SpaceError(format!(
                    "Unsupported Python space: {space_name}"
                )));
            }
        })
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
