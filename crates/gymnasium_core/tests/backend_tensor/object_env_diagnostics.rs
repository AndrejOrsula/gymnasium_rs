//! Python env adapters over the object backend: space-translation and conversion rejection diagnostics with context-rich errors.

#[cfg(all(feature = "python", not(feature = "numpy")))]
use gymnasium_core::IntoInfo;

#[cfg(all(feature = "python", not(feature = "numpy")))]
struct InfoPythonEnv(gymnasium_core::PythonEnv<f32>);

#[cfg(all(feature = "python", not(feature = "numpy")))]
impl gymnasium_core::Env for InfoPythonEnv {
    type DType = f32;
    type TensorLike = gymnasium_core::PyTensor<f32>;
    type ActionDType = f32;
    type ActionTensorLike = gymnasium_core::PyTensor<f32>;
    type Config = gymnasium_core::PythonEnvConfig;
    type ActionSpace = gymnasium_core::DynSpaceSampleUniform<f32, Self::ActionTensorLike>;
    type ObservationSpace = gymnasium_core::DynSpaceSampleUniform<f32, Self::TensorLike>;
    type RewardType = f32;
    type InfoType = gymnasium_core::Info;

    fn action_space(&self) -> &Self::ActionSpace {
        self.0.action_space()
    }

    fn observation_space(&self) -> &Self::ObservationSpace {
        self.0.observation_space()
    }

    fn new(cfg: Self::Config) -> gymnasium_core::GymnasiumResult<Self>
    where
        Self: Sized,
    {
        gymnasium_core::PythonEnv::new(cfg).map(Self)
    }

    fn step(
        &mut self,
        action: Self::ActionTensorLike,
    ) -> gymnasium_core::GymnasiumResult<gymnasium_core::StepReturn<Self>>
    where
        Self: Sized,
    {
        let step = self.0.step(action)?;
        Ok(gymnasium_core::StepReturn {
            observation: step.observation,
            reward: step.reward,
            terminated: step.terminated,
            truncated: step.truncated,
            info: step.info.into_info()?,
        })
    }

    fn reset(&mut self) -> gymnasium_core::GymnasiumResult<gymnasium_core::ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = self.0.reset()?;
        Ok(gymnasium_core::ResetReturn {
            observation: reset.observation,
            info: reset.info.into_info()?,
        })
    }

    fn reset_with(
        &mut self,
        options: gymnasium_core::ResetOptions,
    ) -> gymnasium_core::GymnasiumResult<gymnasium_core::ResetReturn<Self>>
    where
        Self: Sized,
    {
        let reset = self.0.reset_with(options)?;
        Ok(gymnasium_core::ResetReturn {
            observation: reset.observation,
            info: reset.info.into_info()?,
        })
    }

    fn render(&mut self) -> gymnasium_core::GymnasiumResult<gymnasium_core::RenderOutput> {
        self.0.render()
    }

    fn render_fps(&self) -> Option<u32> {
        self.0.render_fps()
    }

    fn close(&mut self) -> gymnasium_core::GymnasiumResult<()> {
        self.0.close()
    }
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_tensor_conversion_context() {
    use gymnasium_core::{Env, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class BrokenToListAvailability:
    shape = (1,)

    def __getattribute__(self, name):
        if name == "tolist":
            raise ValueError("broken reset observation tolist availability")
        return object.__getattribute__(self, name)

class BrokenToListCall:
    shape = (1,)

    def tolist(self):
        raise ValueError("broken step observation tolist")

class BaseEnv:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

class BadResetEnv(BaseEnv):
    def reset(self, seed=None):
        return BrokenToListAvailability(), {"seed": seed}

    def step(self, action):
        return [0.0], 0.0, False, False, {}

class BadStepEnv(BaseEnv):
    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return BrokenToListCall(), 0.0, False, False, {}

bad_reset_env = BadResetEnv()
bad_step_env = BadStepEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let bad_reset_env = locals.get_item("bad_reset_env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-reset-observation-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_reset_env,
        )
        .unwrap();
        let Err(err) = env.reset() else {
            panic!("broken reset observation tensor conversion should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonEnv reset observation"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken reset observation tolist availability"),
            "unexpected error: {message}"
        );

        let bad_step_env = locals.get_item("bad_step_env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-step-observation-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_step_env,
        )
        .unwrap();
        env.reset().unwrap();
        let action = <PyTensor<f32> as TensorLike<f32>>::from_vec(vec![0.0]).unwrap();
        let Err(err) = env.step(action) else {
            panic!("broken step observation tensor conversion should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonEnv step observation"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken step observation tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_consumes_one_owned_action_snapshot() {
    use gymnasium_core::{
        Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class ChangesOnSecondToList:
    shape = (1,)

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        if self.calls == 1:
            return [0]
        return [99]

class Env:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = 3
        self.action_space.start = 0
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action)], 0.0, False, False, {}

env = Env()
changing_action = ChangesOnSecondToList()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-action-conversion-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let changing_action = locals.get_item("changing_action").unwrap().unwrap();
        let action = PyTensor::<usize>::from_py_any(&changing_action).unwrap();
        let step = env
            .step(action)
            .expect("the validated action snapshot must be forwarded");
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(
            changing_action
                .getattr("calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1,
            "action import must invoke tolist exactly once"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_action_adapters_consume_one_snapshot_per_family() {
    use gymnasium_core::{
        Env, PyTensor, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
        PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAny, PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})
Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})

class ChangingAction:
    def __init__(self, first, later, shape):
        self.first = first
        self.later = later
        self.shape = shape
        self.calls = 0

    def tolist(self):
        self.calls += 1
        return self.first if self.calls == 1 else self.later

def box(shape=(1,)):
    space = Box()
    space.shape = shape
    space.low = [-100.0] * shape[0]
    space.high = [100.0] * shape[0]
    return space

class ContinuousEnv:
    def __init__(self):
        self.action_space = box((1,))
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = box()

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action[0])], 0.0, False, False, {}

class DiscreteEnv:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = 3
        self.action_space.start = 0
        self.observation_space = box()

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action)], 0.0, False, False, {}

class MultiBinaryEnv:
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)
        self.action_space.shape = (2, 2)
        self.observation_space = box()

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action[0][0])], 0.0, False, False, {}

class MultiDiscreteEnv:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 3]
        self.action_space.start = [0, 0]
        self.action_space.shape = (2,)
        self.observation_space = box()

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action[0])], 0.0, False, False, {}

continuous_env = ContinuousEnv()
discrete_env = DiscreteEnv()
multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
continuous_action = ChangingAction([0.0], [99.0], (1,))
discrete_action = ChangingAction([0], [99], (1,))
multibinary_action = ChangingAction([[0, 1], [1, 0]], [[9, 9], [9, 9]], (2, 2))
multidiscrete_action = ChangingAction([0, 1], [99, 99], (2,))
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_owned(),
            seed: None,
            render_mode: RenderMode::None,
        };
        let calls = |action: &pyo3::Bound<'_, PyAny>| {
            action.getattr("calls").unwrap().extract::<usize>().unwrap()
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(config("snapshot-continuous"), continuous_object)
                .unwrap();
        let continuous_action = locals.get_item("continuous_action").unwrap().unwrap();
        let step = continuous_env
            .step(PyTensor::<f32>::from_py_any(&continuous_action).unwrap())
            .unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(calls(&continuous_action), 1);

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            config("snapshot-discrete"),
            discrete_object,
        )
        .unwrap();
        let discrete_action = locals.get_item("discrete_action").unwrap().unwrap();
        let step = discrete_env
            .step(PyTensor::<usize>::from_py_any(&discrete_action).unwrap())
            .unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(calls(&discrete_action), 1);

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            config("snapshot-multibinary"),
            multibinary_object,
        )
        .unwrap();
        let multibinary_action = locals.get_item("multibinary_action").unwrap().unwrap();
        let step = multibinary_env
            .step(PyTensor::<u8>::from_py_any(&multibinary_action).unwrap())
            .unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(calls(&multibinary_action), 1);

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            config("snapshot-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        let multidiscrete_action = locals.get_item("multidiscrete_action").unwrap().unwrap();
        let step = multidiscrete_env
            .step(PyTensor::<usize>::from_py_any(&multidiscrete_action).unwrap())
            .unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(calls(&multidiscrete_action), 1);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_snapshot_survives_wrapper_and_sync_vector_ingress() {
    use gymnasium_core::{
        ActionClipping, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, SyncVectorEnv,
        TensorLike, VectorAutoResetMode, VectorEnv, VectorResetOptions, WrappedEnv,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAny, PyAnyMethods, PyDict, PyDictMethods, PyListMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class ChangingAction:
    def __init__(self, first, later, shape):
        self.first = first
        self.later = later
        self.shape = shape
        self.calls = 0

    def tolist(self):
        self.calls += 1
        return self.first if self.calls == 1 else self.later

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-100.0]
        self.observation_space.high = [100.0]

    def reset(self, seed=None):
        return [0.0], {"seed": seed}

    def step(self, action):
        return [float(action[0])], 0.0, False, False, {}

wrapped_env = Env()
vector_envs = [Env(), Env()]
wrapped_action = ChangingAction([0.0], [99.0], (1,))
vector_action = ChangingAction([[0.0], [0.0]], [[99.0], [99.0]], (2, 1))
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_owned(),
            seed: None,
            render_mode: RenderMode::None,
        };
        let calls = |action: &pyo3::Bound<'_, PyAny>| {
            action.getattr("calls").unwrap().extract::<usize>().unwrap()
        };

        let wrapped_object = locals.get_item("wrapped_env").unwrap().unwrap().unbind();
        let env =
            PythonEnv::<f32>::from_py_env(config("snapshot-wrapper"), wrapped_object).unwrap();
        let mut wrapped = WrappedEnv::new(env).with_wrapper(ActionClipping::new(-1.0, 1.0));
        wrapped.reset().unwrap();
        let wrapped_action = locals.get_item("wrapped_action").unwrap().unwrap();
        let wrapped_step = wrapped
            .step(PyTensor::<f32>::from_py_any(&wrapped_action).unwrap())
            .expect("wrapper validation and provider forwarding must consume one snapshot");
        assert_eq!(wrapped_step.observation.to_vec().unwrap(), vec![0.0]);
        assert_eq!(calls(&wrapped_action), 1);

        let vector_objects = locals.get_item("vector_envs").unwrap().unwrap();
        let vector_objects = vector_objects.cast::<pyo3::types::PyList>().unwrap();
        let vector_envs = vector_objects
            .iter()
            .enumerate()
            .map(|(index, env)| {
                PythonEnv::<f32>::from_py_env(
                    config(&format!("snapshot-vector-{index}")),
                    env.unbind(),
                )
                .map(InfoPythonEnv)
            })
            .collect::<gymnasium_core::GymnasiumResult<Vec<_>>>()
            .unwrap();
        let mut vector =
            SyncVectorEnv::from_envs(vector_envs, VectorAutoResetMode::Disabled).unwrap();
        vector.reset(VectorResetOptions::new()).unwrap();
        let vector_action = locals.get_item("vector_action").unwrap().unwrap();
        let vector_step = vector
            .step(PyTensor::<f32>::from_py_any(&vector_action).unwrap())
            .expect("vector admission, splitting, and workers must consume one snapshot");
        assert_eq!(vector_step.observations.to_vec().unwrap(), vec![0.0, 0.0]);
        assert_eq!(calls(&vector_action), 1);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_observations_keep_live_reads() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class ChangingObservation:
    shape = (1,)

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        return [float(self.calls - 1)]

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-100.0]
        self.observation_space.high = [100.0]
        self.observation = ChangingObservation()

    def reset(self, seed=None):
        return self.observation, {"seed": seed}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-live-observation-reads".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();
        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![2.0]);
        let calls = env
            .env
            .bind(py)
            .getattr("observation")
            .unwrap()
            .getattr("calls")
            .unwrap()
            .extract::<usize>()
            .unwrap();
        assert_eq!(
            calls, 3,
            "observation import, validation, and read stay live"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_rejects_negative_start() {
    use gymnasium_core::{PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

action_space = Discrete()
action_space.n = 3
action_space.start = -1

observation_space = Box()
observation_space.shape = (2,)
observation_space.low = [-1.0, -1.0]
observation_space.high = [1.0, 1.0]

Env = type("Env", (), {})
env = Env()
env.action_space = action_space
env.observation_space = observation_space
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "negative-start-discrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("negative Discrete action starts cannot be represented as usize actions")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete action space start must be a non-negative usize"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_box_bound_conversion_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = ["bad"]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("Python object backend should reject non-f32 Box.low values")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python object Box.low"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_rejects_box_bounds_that_do_not_match_shape() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (2, 2)
        self.action_space.low = [-1.0, -1.0, -1.0]
        self.action_space.high = [1.0, 1.0, 1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-10.0]
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-shape-mismatch".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("Python object backend should reject Box bounds that do not match shape")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_bounds_space_class_metadata() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class HugeName:
    pass

HugeName.__name__ = "x" * 1_048_577

Env = type("Env", (), {})
env = Env()
env.action_space = HugeName()
env.observation_space = HugeName()

class First:
    pass

class Second:
    pass

First.__name__ = "a" * 600_000
Second.__name__ = "b" * 600_000

class Combined(First, Second):
    pass

mro_env = Env()
mro_env.action_space = Combined()
mro_env.observation_space = Combined()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "oversized-space-class-name".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("oversized Python space class metadata must be rejected")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("string byte budget exceeded"),
            "unexpected error: {message}"
        );
        assert!(
            message.len() < 4_096,
            "error copied oversized provider metadata: {} bytes",
            message.len()
        );

        let env_object = locals.get_item("mro_env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "oversized-space-mro-names".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("aggregate Python space MRO metadata must be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("string byte budget exceeded"),
            "unexpected error: {message}"
        );
        assert!(
            message.len() < 4_096,
            "error copied oversized MRO metadata: {} bytes",
            message.len()
        );
    });
}

#[cfg(feature = "python")]
#[test]
fn python_string_admission_bounds_space_names_without_subclass_hooks() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        for aggregate in [false, true] {
            let locals = PyDict::new(py);
            locals.set_item("aggregate", aggregate).unwrap();
            py.run(
                c_str!(
                    r#"
class MisleadingLength(str):
    calls = 0
    def __len__(self):
        type(self).calls += 1
        return 0

class ClassMetadata:
    pass

text = MisleadingLength(chr(0x100) * (4 if aggregate else 1_048_577))
before = str.__sizeof__(text)
metadata = ClassMetadata()
if aggregate:
    metadata.__name__ = "x" * (1_048_576 - 3)
    base = ClassMetadata()
    base.__name__ = text
    metadata.__mro__ = (base,)
else:
    metadata.__name__ = text
    metadata.__mro__ = ()

class Space:
    @property
    def __class__(self):
        return metadata

class Env:
    action_space = Space()
    observation_space = Space()
    close_calls = 0
    def close(self):
        self.close_calls += 1

env = Env()
"#
                ),
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
            let env_object = locals.get_item("env").unwrap().unwrap().unbind();
            let Err(error) = PythonEnv::<f32>::from_py_env(
                PythonEnvConfig {
                    env_id: "unicode-space-metadata".to_owned(),
                    seed: None,
                    render_mode: RenderMode::None,
                },
                env_object,
            ) else {
                panic!("oversized space metadata accepted")
            };
            assert!(
                error.to_string().contains("string byte budget exceeded"),
                "{error}"
            );
            let unchanged = py
                .eval(
                    c_str!("str.__sizeof__(text) == before"),
                    Some(&locals),
                    Some(&locals),
                )
                .unwrap()
                .extract::<bool>()
                .unwrap();
            assert!(
                unchanged,
                "UTF-8 cache grew for rejected space metadata: aggregate={aggregate}"
            );
            py.run(
                c_str!("assert MisleadingLength.calls == 0\nassert env.close_calls == 1"),
                Some(&locals),
                Some(&locals),
            )
            .unwrap();
        }
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_box_shape_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (2, 2)
        self.observation_space.low = [-10.0, -10.0, -10.0]
        self.observation_space.high = [10.0, 10.0, 10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-shape-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!(
                "Python object backend should reject observation Box bounds that do not match \
                     shape"
            )
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_observation_box_low_attr_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.high = [10.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-low-attr-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("Python object backend should reject observation Box without low")
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.low"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_missing_observation_space_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = [1.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-missing-observation-space-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("Python object backend should reject env without observation_space")
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python env"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_space_classification_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})

class BrokenActionClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken action class metadata")
        return object.__getattribute__(self, name)

class BrokenObservationClassSpace:
    def __getattribute__(self, name):
        if name == "__class__":
            raise ValueError("broken observation class metadata")
        return object.__getattribute__(self, name)

class BaseEnv:
    def make_box(self):
        space = Box()
        space.shape = (1,)
        space.low = [-1.0]
        space.high = [1.0]
        return space

class BadActionEnv(BaseEnv):
    def __init__(self):
        self.action_space = BrokenActionClassSpace()
        self.observation_space = self.make_box()

class BadObservationEnv(BaseEnv):
    def __init__(self):
        self.action_space = self.make_box()
        self.observation_space = BrokenObservationClassSpace()

bad_action_env = BadActionEnv()
bad_observation_env = BadObservationEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let bad_action_env = locals.get_item("bad_action_env").unwrap().unwrap().unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-action-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_action_env,
        ) else {
            panic!("broken action-space classification should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken action class metadata"),
            "unexpected error: {message}"
        );

        let bad_observation_env = locals
            .get_item("bad_observation_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_observation_env,
        ) else {
            panic!("broken observation-space classification should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken observation class metadata"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_reports_typed_integer_action_adapter_for_multibinary_and_multidiscrete() {
    use gymnasium_core::{GymnasiumError, PythonEnv, PythonEnvConfig, PythonSpaceKind, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Box = type("Box", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})

class BaseEnv:
    def __init__(self):
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

    def close(self):
        pass

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)

class MultiDiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) else {
            panic!("MultiBinary action space should require a typed integer adapter")
        };
        assert!(
            err.to_string()
                .contains("MultiBinary Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiBinary,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) else {
            panic!("MultiDiscrete action space should require a typed integer adapter")
        };
        assert!(
            err.to_string()
                .contains("MultiDiscrete Python spaces need typed integer action support"),
            "unexpected error: {err}"
        );
        assert!(matches!(
            &err,
            GymnasiumError::UnsupportedPythonSpace {
                space_label,
                space_kind: PythonSpaceKind::MultiDiscrete,
                adapter: "PythonEnv<T>",
            } if space_label == "action_space"
        ));
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multibinary_scalar_n_enforces_conversion_budget() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = 1_000_001
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-1.0]
        self.observation_space.high = [1.0]

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(error) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-scalar-budget".to_owned(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("an oversized scalar MultiBinary.n must be rejected")
        };
        let message = error.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("budget"), "unexpected error: {message}");
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multibinary_array_dimensions_enforce_conversion_budget() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self, n):
        self.action_space = MultiBinary()
        self.action_space.n = n
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = [-1.0]
        self.observation_space.high = [1.0]

usize_max = (1 << (8 * __import__("struct").calcsize("P"))) - 1
list_env = Env([1_000_001])
tuple_env = Env((usize_max,))
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let assert_rejected = |env_name: &str, env: pyo3::Py<pyo3::types::PyAny>| {
            let Err(error) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
                PythonEnvConfig {
                    env_id: format!("object-multibinary-{env_name}-dimension-budget"),
                    seed: None,
                    render_mode: RenderMode::None,
                },
                env,
            ) else {
                panic!("oversized MultiBinary dimensions must be rejected before sampling")
            };
            let message = error.to_string();
            assert!(
                message.contains("MultiBinary.n"),
                "unexpected error: {message}"
            );
            assert!(message.contains("dimension"), "unexpected error: {message}");
            assert!(message.contains("budget"), "unexpected error: {message}");
        };

        let list_env = locals.get_item("list_env").unwrap().unwrap().unbind();
        assert_rejected("list", list_env);

        let tuple_env = locals.get_item("tuple_env").unwrap().unwrap().unbind();
        assert_rejected("tuple", tuple_env);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multidiscrete_action_env_reports_nvec_attr_context() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.start = [0, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

env = Env()

class BadStartEnv:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]
        self.action_space.start = [-1, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

bad_start_env = BadStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-missing-nvec-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("MultiDiscrete action spaces without nvec should be rejected")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );

        let bad_start_env = locals.get_item("bad_start_env").unwrap().unwrap().unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-bad-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_start_env,
        ) else {
            panic!("negative MultiDiscrete starts should be rejected")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_reject_failing_start_accessors() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class Box:
    shape = (2,)
    low = [-10.0, -10.0]
    high = [10.0, 10.0]

class Discrete:
    n = 3

    @property
    def start(self):
        raise ValueError("broken discrete start")

class MultiDiscrete:
    nvec = [3, 2]

    @property
    def start(self):
        raise ValueError("broken multidiscrete start")

class DiscreteEnv:
    action_space = Discrete()
    observation_space = Box()

class MultiDiscreteEnv:
    action_space = MultiDiscrete()
    observation_space = Box()

discrete_env = DiscreteEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let Err(err) = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) else {
            panic!("failing Discrete.start accessors should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken discrete start"),
            "unexpected error: {message}"
        );

        let multidiscrete_env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) else {
            panic!("failing MultiDiscrete.start accessors should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_report_missing_action_attr_context() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class BaseEnv:
    def __init__(self):
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]

class DiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = Discrete()

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()

discrete_env = DiscreteEnv()
multibinary_env = MultiBinaryEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let discrete_env = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let Err(err) = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) else {
            panic!("Discrete action spaces without n should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Discrete.n"),
            "unexpected error: {message}"
        );

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) else {
            panic!("MultiBinary action spaces without n should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_report_tolist_failure_context() {
    use gymnasium_core::{
        PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class Box:
    shape = (2,)
    low = [-10.0, -10.0]
    high = [10.0, 10.0]

class BadArray:
    def __init__(self, message):
        self.message = message

    def tolist(self):
        raise ValueError(self.message)

class MultiBinary:
    pass

class MultiDiscrete:
    pass

class MultiBinaryEnv:
    action_space = MultiBinary()
    action_space.n = BadArray("broken multibinary n tolist")
    observation_space = Box()

class MultiDiscreteNvecEnv:
    action_space = MultiDiscrete()
    action_space.nvec = BadArray("broken multidiscrete nvec tolist")
    action_space.start = [0, 0]
    observation_space = Box()

class MultiDiscreteStartEnv:
    action_space = MultiDiscrete()
    action_space.nvec = [3, 2]
    action_space.start = BadArray("broken multidiscrete start tolist")
    observation_space = Box()

multibinary_env = MultiBinaryEnv()
multidiscrete_nvec_env = MultiDiscreteNvecEnv()
multidiscrete_start_env = MultiDiscreteStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-n-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) else {
            panic!("failing MultiBinary.n tolist conversion should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiBinary.n"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multibinary n tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_nvec_env = locals
            .get_item("multidiscrete_nvec_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-nvec-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_nvec_env,
        ) else {
            panic!("failing MultiDiscrete.nvec tolist conversion should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.nvec"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete nvec tolist"),
            "unexpected error: {message}"
        );

        let multidiscrete_start_env = locals
            .get_item("multidiscrete_start_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-start-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_start_env,
        ) else {
            panic!("failing MultiDiscrete.start tolist conversion should be rejected")
        };
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("MultiDiscrete.start"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken multidiscrete start tolist"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multidiscrete_nvec_preflights_zero_product_shape_before_tolist() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
class Box:
    shape = (2,)
    low = [-10.0, -10.0]
    high = [10.0, 10.0]

class ZeroProductArray:
    # Product 0 passes the rank, per-dimension and product checks, yet the
    # nested-list form of this shape is one million empty lists.
    shape = (1_000_000, 0)

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        return []

class MultiDiscrete:
    pass

nvec = ZeroProductArray()

class MultiDiscreteEnv:
    action_space = MultiDiscrete()
    action_space.nvec = nvec
    observation_space = Box()

multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-nvec-zero-product-shape".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env,
        ) else {
            panic!("a MultiDiscrete.nvec shape over the structural budget should be rejected")
        };
        let calls = locals
            .get_item("nvec")
            .unwrap()
            .unwrap()
            .getattr("calls")
            .unwrap()
            .extract::<usize>()
            .unwrap();
        assert_eq!(
            calls, 0,
            "MultiDiscrete.nvec tolist() must not run for a shape the structural budget refuses: \
             {err}"
        );
        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("Python MultiDiscrete.nvec structural element budget exceeded"),
            "unexpected error: {message}"
        );
    });
}
