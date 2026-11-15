//! Python env adapters over the NumPy backend: space-translation and step/render rejection diagnostics with context-rich errors and mutation dispositions.

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_render_output_context() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        return np.array([0.0], dtype=np.float32), 0.0, False, False, {}

    def render(self):
        return "not a numpy array"

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-output-context".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            env_object,
        )
        .unwrap();

        let Err(err) = env.render() else {
            panic!("render output should require a NumPy array in image mode")
        };
        assert!(
            err.to_string().contains("PythonEnv render output"),
            "unexpected error: {err}"
        );
        assert!(
            err.to_string().contains("not a NumPy array"),
            "unexpected error: {err}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_step_errors_distinguish_preflight_from_post_provider_conversion() {
    use gymnasium_core::{
        Env, EnvironmentOperation, GymnasiumError, MutationDisposition, PythonEnv, PythonEnvConfig,
        RenderMode, TensorLike,
    };
    use pyo3::ffi::c_str;
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)
        self.step_calls = 0

    def reset(self, seed=None):
        return np.array([0.0], dtype=np.float32), {}

    def step(self, action):
        self.step_calls += 1
        return np.array([2.0], dtype=np.float32), 0.0, False, False, {}

    def close(self):
        pass

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "provider-mutation-disposition".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let conversion_error = env
            .step(<PyArrayF32 as TensorLike<f32>>::from_vec(vec![0.0]).unwrap())
            .expect_err("out-of-space provider observation must fail conversion");
        assert!(matches!(
            conversion_error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::ProviderUnknown,
                ..
            }
        ));
        assert_eq!(
            env.env
                .bind(py)
                .getattr("step_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );

        let preflight_error = env
            .step(<PyArrayF32 as TensorLike<f32>>::from_vec(vec![2.0]).unwrap())
            .expect_err("out-of-space action must fail before provider call");
        assert!(matches!(
            preflight_error,
            GymnasiumError::EnvironmentOperationError {
                operation: EnvironmentOperation::Step,
                disposition: MutationDisposition::Unchanged,
                ..
            }
        ));
        assert_eq!(
            env.env
                .bind(py)
                .getattr("step_calls")
                .unwrap()
                .extract::<usize>()
                .unwrap(),
            1
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_discrete_action_env_rejects_negative_start() {
    use gymnasium_core::{PythonDiscreteActionEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyAnyMethods, PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

action_space = Discrete()
action_space.n = 3
action_space.start = -1

observation_space = Box()
observation_space.shape = (2,)
observation_space.low = np.array([-1.0, -1.0], dtype=np.float32)
observation_space.high = np.array([1.0, 1.0], dtype=np.float32)

Env = type("Env", (), {})
env = Env()
env.action_space = action_space
env.observation_space = observation_space
env.close_attempts = 0
def close():
    env.close_attempts += 1
env.close = close
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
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
        let close_attempts: usize = locals
            .get_item("env")
            .unwrap()
            .unwrap()
            .getattr("close_attempts")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(close_attempts, 1);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multidiscrete_action_env_reports_nvec_attr_context() {
    use gymnasium_core::{PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.start = np.array([0, 0], dtype=np.int64)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

env = Env()

class BadStartEnv:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)
        self.action_space.start = np.array([-1, 0], dtype=np.int64)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

bad_start_env = BadStartEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-missing-nvec-context".to_string(),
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

        let bad_start_env = locals
            .get_item("bad_start_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines bad_start_env")
            .unbind();
        let Err(err) = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multidiscrete-bad-start-context".to_string(),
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_reject_failing_start_accessors() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

class Box:
    shape = (2,)
    low = np.array([-10.0, -10.0], dtype=np.float32)
    high = np.array([10.0, 10.0], dtype=np.float32)

class Discrete:
    n = 3

    @property
    def start(self):
        raise ValueError("broken discrete start")

class MultiDiscrete:
    nvec = np.array([3, 2], dtype=np.int64)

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
        .expect("Python fixture source executes");

        let discrete_env = locals
            .get_item("discrete_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines discrete_env")
            .unbind();
        let Err(err) = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-discrete-failing-start-context".to_string(),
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
                env_id: "numpy-multidiscrete-failing-start-context".to_string(),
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_report_missing_action_attr_context() {
    use gymnasium_core::{
        PythonDiscreteActionEnv, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode,
    };
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class BaseEnv:
    def __init__(self):
        self.close_attempts = 0
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

    def close(self):
        self.close_attempts += 1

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
        .expect("Python fixture source executes");

        let discrete_env = locals
            .get_item("discrete_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines discrete_env")
            .unbind();
        let Err(err) = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-discrete-missing-n-context".to_string(),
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
                env_id: "numpy-multibinary-missing-n-context".to_string(),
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multibinary_array_dimensions_enforce_conversion_budget() {
    use pyo3::types::PyAny;

    use gymnasium_core::{PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self, n):
        self.action_space = MultiBinary()
        self.action_space.n = n
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-1.0], dtype=np.float32)
        self.observation_space.high = np.array([1.0], dtype=np.float32)

usize_max = (1 << (8 * __import__("struct").calcsize("P"))) - 1
million_env = Env(np.array([1_000_001], dtype=np.uint64))
max_env = Env(np.array([usize_max], dtype=np.uint64))
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let assert_rejected = |env_name: &str, env: pyo3::Py<PyAny>| {
            let Err(error) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
                PythonEnvConfig {
                    env_id: format!("numpy-multibinary-{env_name}-dimension-budget"),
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

        let million_env = locals
            .get_item("million_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines million_env")
            .unbind();
        assert_rejected("million", million_env);

        let max_env = locals
            .get_item("max_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines max_env")
            .unbind();
        assert_rejected("max", max_env);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_report_tolist_failure_context() {
    use gymnasium_core::{
        PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
    };
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

class Box:
    shape = (2,)
    low = np.array([-10.0, -10.0], dtype=np.float32)
    high = np.array([10.0, 10.0], dtype=np.float32)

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
    action_space.start = np.array([0, 0], dtype=np.int64)
    observation_space = Box()

class MultiDiscreteStartEnv:
    action_space = MultiDiscrete()
    action_space.nvec = np.array([3, 2], dtype=np.int64)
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
        .expect("Python fixture source executes");

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-multibinary-n-tolist-context".to_string(),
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
                env_id: "numpy-multidiscrete-nvec-tolist-context".to_string(),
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
                env_id: "numpy-multidiscrete-start-tolist-context".to_string(),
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_box_bound_conversion_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = [-1.0]
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-box-bound-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("NumPy backend should reject non-NumPy Box.low values")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("NumPy Box.low"),
            "unexpected error: {message}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_rejects_box_bounds_that_do_not_match_shape() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (2, 2)
        self.action_space.low = np.array([-1.0, -1.0, -1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-box-bound-shape-mismatch".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("NumPy backend should reject Box bounds that do not match shape")
        };

        let message = err.to_string();
        assert!(
            message.contains("action_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_observation_box_shape_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (2, 2)
        self.observation_space.low = np.array([-10.0, -10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0, 10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-observation-box-shape-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("NumPy backend should reject observation Box bounds that do not match shape")
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.shape"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_observation_box_low_attr_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (1,)
        self.observation_space.high = np.array([10.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-observation-box-low-attr-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("NumPy backend should reject observation Box without low")
        };

        let message = err.to_string();
        assert!(
            message.contains("observation_space"),
            "unexpected error: {message}"
        );
        assert!(message.contains("Box.low"), "unexpected error: {message}");
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_missing_observation_space_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let env_object = locals
            .get_item("env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-missing-observation-space-context".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        ) else {
            panic!("NumPy backend should reject env without observation_space")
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_space_classification_context() {
    use gymnasium_core::{PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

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
        space.low = np.array([-1.0], dtype=np.float32)
        space.high = np.array([1.0], dtype=np.float32)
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
        .expect("Python fixture source executes");

        let bad_action_env = locals
            .get_item("bad_action_env")
            .expect("Python locals lookup succeeds")
            .expect("Python fixture defines bad_action_env")
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-action-space-classification-context".to_string(),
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
                env_id: "numpy-observation-space-classification-context".to_string(),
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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_typed_integer_action_adapter_for_multibinary_and_multidiscrete() {
    use gymnasium_core::{GymnasiumError, PythonEnv, PythonEnvConfig, PythonSpaceKind, RenderMode};
    use pyo3::ffi::c_str;
    use pyo3::types::{PyDict, PyDictMethods};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})

class BaseEnv:
    def __init__(self):
        self.close_attempts = 0
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)

    def close(self):
        self.close_attempts += 1

class MultiBinaryEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)

class MultiDiscreteEnv(BaseEnv):
    def __init__(self):
        super().__init__()
        self.action_space = MultiDiscrete()
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .expect("Python fixture source executes");

        let multibinary_env = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let Err(err) = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "multibinary-as-box-env".to_string(),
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
                env_id: "multidiscrete-as-box-env".to_string(),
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
