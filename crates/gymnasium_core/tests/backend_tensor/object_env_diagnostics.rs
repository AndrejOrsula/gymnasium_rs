//! Python env adapters over the object backend: space-translation and conversion rejection diagnostics with context-rich errors.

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
        let err = match env.reset() {
            Ok(_) => panic!("broken reset observation tensor conversion should be rejected"),
            Err(err) => err,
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
        let err = match env.step(action) {
            Ok(_) => panic!("broken step observation tensor conversion should be rejected"),
            Err(err) => err,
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
fn python_object_discrete_action_env_reports_action_tensor_conversion_context() {
    use gymnasium_core::{Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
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

class FailsOnSecondToList:
    shape = (1,)

    def __init__(self):
        self.calls = 0

    def tolist(self):
        self.calls += 1
        if self.calls == 1:
            return [2]
        raise ValueError("broken discrete action tolist")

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
broken_action = FailsOnSecondToList()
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

        let broken_action = locals.get_item("broken_action").unwrap().unwrap();
        let action = PyTensor::<usize>::from_py_any(&broken_action).unwrap();
        let err = match env.step(action) {
            Ok(_) => panic!("broken discrete action tensor conversion should be rejected"),
            Err(err) => err,
        };
        let message = err.to_string();
        assert!(
            message.contains("PythonDiscreteActionEnv step action"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("broken discrete action tolist"),
            "unexpected error: {message}"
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
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "negative-start-discrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("negative Discrete action starts cannot be represented as usize actions")
            }
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject non-f32 Box.low values"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-box-bound-shape-mismatch".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!("Python object backend should reject Box bounds that do not match shape")
            }
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "oversized-space-class-name".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("oversized Python space class metadata must be rejected"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "oversized-space-mro-names".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("aggregate Python space MRO metadata must be rejected"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-shape-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => {
                panic!(
                    "Python object backend should reject observation Box bounds that do not match \
                     shape"
                )
            }
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-box-low-attr-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject observation Box without low"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-missing-observation-space-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("Python object backend should reject env without observation_space"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-action-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_action_env,
        ) {
            Ok(_) => panic!("broken action-space classification should be rejected"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-observation-space-classification-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_observation_env,
        ) {
            Ok(_) => panic!("broken observation-space classification should be rejected"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action space should require a typed integer adapter"),
            Err(err) => err,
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
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-as-box-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("MultiDiscrete action space should require a typed integer adapter"),
            Err(err) => err,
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
        let error = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-scalar-budget".to_owned(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("an oversized scalar MultiBinary.n must be rejected"),
            Err(error) => error,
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
            let error = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
                PythonEnvConfig {
                    env_id: format!("object-multibinary-{env_name}-dimension-budget"),
                    seed: None,
                    render_mode: RenderMode::None,
                },
                env,
            ) {
                Ok(_) => {
                    panic!("oversized MultiBinary dimensions must be rejected before sampling")
                }
                Err(error) => error,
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
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-missing-nvec-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) {
            Ok(_) => panic!("MultiDiscrete action spaces without nvec should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-bad-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_start_env,
        ) {
            Ok(_) => panic!("negative MultiDiscrete starts should be rejected"),
            Err(err) => err,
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
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("failing Discrete.start accessors should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-failing-start-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start accessors should be rejected"),
            Err(err) => err,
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
        let err = match PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-discrete-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            discrete_env,
        ) {
            Ok(_) => panic!("Discrete action spaces without n should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-missing-n-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("MultiBinary action spaces without n should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multibinary-n-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_env,
        ) {
            Ok(_) => panic!("failing MultiBinary.n tolist conversion should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-nvec-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_nvec_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.nvec tolist conversion should be rejected"),
            Err(err) => err,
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
        let err = match PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-multidiscrete-start-tolist-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_start_env,
        ) {
            Ok(_) => panic!("failing MultiDiscrete.start tolist conversion should be rejected"),
            Err(err) => err,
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
