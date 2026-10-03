//! Python env adapters over the NumPy tensor backend: observation/action round-trips per space family, seed-once and reset-options forwarding, and render surfaces.

#[cfg(feature = "numpy")]
use gymnasium_core::{BackendKind, Space, TensorLike};

#[cfg(feature = "numpy")]
#[test]
fn python_gymnasium_env_observations_use_numpy_conversion() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, space::SpaceSampleUniform};

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() {
            eprintln!("Skipping Python Gymnasium smoke because gymnasium is not installed");
            return;
        }

        let mut env = PythonEnv::<f32>::new(PythonEnvConfig {
            env_id: "MountainCarContinuous-v0".to_string(),
            seed: Some(7),
            render_mode: RenderMode::None,
        })
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.metadata().backend, BackendKind::NumPy);
        assert_eq!(reset.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&reset.observation));

        let action = env.action_space().sample_seeded(11).unwrap();
        assert_eq!(action.metadata().backend, BackendKind::NumPy);
        assert_eq!(action.shape().as_ref(), &[1]);
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(step.observation.metadata().backend, BackendKind::NumPy);
        assert_eq!(step.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&step.observation));

        env.close().unwrap();
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_reports_render_fps_from_metadata() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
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
import numpy as np

Box = type("Box", (), {})

class Env:
    metadata = {"render_modes": ["human"], "render_fps": 50}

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

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-fps-metadata".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        // Mirrors Python Gymnasium's own `env.metadata["render_fps"]` instead of reinventing it.
        assert_eq!(env.render_fps(), Some(50));
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_render_fps_is_none_without_metadata() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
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

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-fps-missing-metadata".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        assert_eq!(env.render_fps(), None);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_render_image_is_not_tied_to_observation_dtype() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;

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
        # Gymnasium's rgb_array render contract always returns a uint8 array,
        # regardless of the environment's observation dtype (float32 here).
        return np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        // The observation/action element type is `f32`, deliberately different
        // from the `uint8` render pixel type, to prove image rendering does
        // not depend on the adapter's `T`.
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "numpy-render-image-dtype".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            env_object,
        )
        .unwrap();

        let render = env.render().unwrap();
        let image = render
            .opaque_ref::<PyArrayU8>()
            .expect("render output should be a uint8 NumPy array");
        assert_eq!(image.to_vec().unwrap(), vec![1, 2, 3, 4, 5, 6]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_discrete_action_env_passes_scalar_int_to_python_step() {
    use gymnasium_core::{Env, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Discrete()
        self.action_space.n = np.int64(3)
        self.action_space.start = np.int64(1)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None
        self.last_action_type = None

    def reset(self, seed=None):
        self.seed = seed
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        self.last_action_type = type(action).__name__
        return np.array([float(action), 0.25], dtype=np.float32), 1.5, False, False, {"action": action}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-discrete".to_string(),
                seed: Some(13),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyArrayUsize as TensorLike<usize>>::from_vec(vec![2]).unwrap();
        let step = env.step(action).unwrap();

        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 0.25]);

        let py_env = env.env.bind(py);
        let last_action: usize = py_env.getattr("last_action").unwrap().extract().unwrap();
        let last_action_type: String = py_env
            .getattr("last_action_type")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(last_action, 2);
        assert_eq!(last_action_type, "int");
    });
}

/// Regression test: the configured seed must apply to the FIRST `reset()` only
/// (matching Python Gymnasium), not to every reset. Previously every adapter
/// passed `cfg.seed` unconditionally on every reset, so a seeded env replayed
/// the exact same episode forever.
#[cfg(feature = "numpy")]
#[test]
fn python_numpy_python_envs_apply_configured_seed_only_on_first_reset() {
    use gymnasium_core::{
        Env, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig, PythonMultiBinaryActionEnv,
        PythonMultiDiscreteActionEnv, RenderMode,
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
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class SeedTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [2]
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.seeds_seen = []

    def reset(self, seed=None):
        self.seeds_seen.append(seed)
        return np.array([0.0, 0.5], dtype=np.float32), {}

box_action = Box()
box_action.shape = [1]
box_action.low = np.array([-1.0], dtype=np.float32)
box_action.high = np.array([1.0], dtype=np.float32)
continuous_env = SeedTrackingEnv(box_action)

discrete_action = Discrete()
discrete_action.n = 3
discrete_env = SeedTrackingEnv(discrete_action)

multibinary_action = MultiBinary()
multibinary_action.n = 2
multibinary_env = SeedTrackingEnv(multibinary_action)

multidiscrete_action = MultiDiscrete()
multidiscrete_action.nvec = [2, 3]
multidiscrete_env = SeedTrackingEnv(multidiscrete_action)
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let seeded_config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_string(),
            seed: Some(13),
            render_mode: RenderMode::None,
        };

        let assert_seeded_once_then_unseeded = |py_env: &pyo3::Bound<'_, pyo3::PyAny>| {
            let seeds_seen: Vec<Option<u64>> =
                py_env.getattr("seeds_seen").unwrap().extract().unwrap();
            assert_eq!(seeds_seen, vec![Some(13), None]);
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(seeded_config("seed-once-continuous"), continuous_object)
                .unwrap();
        continuous_env.reset().unwrap();
        continuous_env.reset().unwrap();
        assert_seeded_once_then_unseeded(continuous_env.env.bind(py));

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-discrete"),
            discrete_object,
        )
        .unwrap();
        discrete_env.reset().unwrap();
        discrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(discrete_env.env.bind(py));

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multibinary"),
            multibinary_object,
        )
        .unwrap();
        multibinary_env.reset().unwrap();
        multibinary_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multibinary_env.env.bind(py));

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            seeded_config("seed-once-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        multidiscrete_env.reset().unwrap();
        multidiscrete_env.reset().unwrap();
        assert_seeded_once_then_unseeded(multidiscrete_env.env.bind(py));
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_python_envs_forward_reset_options_to_all_adapters() {
    use gymnasium_core::{
        Env, InfoValue, PythonDiscreteActionEnv, PythonEnv, PythonEnvConfig,
        PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode, ResetOptions,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };
    use std::collections::BTreeMap;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class ResetOptionsTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [1]
        self.observation_space.low = np.array([-10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0], dtype=np.float32)
        self.reset_calls = []

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs.copy())
        return np.array([0.0], dtype=np.float32), {}

box_action = Box()
box_action.shape = [1]
box_action.low = np.array([-1.0], dtype=np.float32)
box_action.high = np.array([1.0], dtype=np.float32)

discrete_action = Discrete()
discrete_action.n = 3
discrete_action.start = 0

multibinary_action = MultiBinary()
multibinary_action.n = 2

multidiscrete_action = MultiDiscrete()
multidiscrete_action.nvec = [2, 3]

continuous_env = ResetOptionsTrackingEnv(box_action)
discrete_env = ResetOptionsTrackingEnv(discrete_action)
multibinary_env = ResetOptionsTrackingEnv(multibinary_action)
multidiscrete_env = ResetOptionsTrackingEnv(multidiscrete_action)
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let info = BTreeMap::from([
            ("null".to_string(), InfoValue::Null),
            ("bool".to_string(), InfoValue::Bool(true)),
            ("i64".to_string(), InfoValue::I64(-7)),
            ("u64".to_string(), InfoValue::U64(u64::MAX)),
            ("f64".to_string(), InfoValue::F64(2.5)),
            ("string".to_string(), InfoValue::String("hello".to_string())),
            (
                "list".to_string(),
                InfoValue::List(vec![
                    InfoValue::I64(1),
                    InfoValue::Map(BTreeMap::from([(
                        "deep".to_string(),
                        InfoValue::String("value".to_string()),
                    )])),
                ]),
            ),
            (
                "map".to_string(),
                InfoValue::Map(BTreeMap::from([(
                    "nested".to_string(),
                    InfoValue::List(vec![InfoValue::Bool(false), InfoValue::Null]),
                )])),
            ),
        ]);
        let reset_options = ResetOptions::new().with_seed(29).with_info(info);

        let config = |env_id: &str| PythonEnvConfig {
            env_id: env_id.to_string(),
            seed: Some(13),
            render_mode: RenderMode::None,
        };

        let continuous_object = locals.get_item("continuous_env").unwrap().unwrap().unbind();
        let mut continuous_env =
            PythonEnv::<f32>::from_py_env(config("reset-options-continuous"), continuous_object)
                .unwrap();
        continuous_env.reset().unwrap();
        continuous_env.reset_with(reset_options.clone()).unwrap();
        continuous_env.reset().unwrap();

        let discrete_object = locals.get_item("discrete_env").unwrap().unwrap().unbind();
        let mut discrete_env = PythonDiscreteActionEnv::<f32>::from_py_env(
            config("reset-options-discrete"),
            discrete_object,
        )
        .unwrap();
        discrete_env.reset().unwrap();
        discrete_env.reset_with(reset_options.clone()).unwrap();
        discrete_env.reset().unwrap();

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            config("reset-options-multibinary"),
            multibinary_object,
        )
        .unwrap();
        multibinary_env.reset().unwrap();
        multibinary_env.reset_with(reset_options.clone()).unwrap();
        multibinary_env.reset().unwrap();

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            config("reset-options-multidiscrete"),
            multidiscrete_object,
        )
        .unwrap();
        multidiscrete_env.reset().unwrap();
        multidiscrete_env.reset_with(reset_options).unwrap();
        multidiscrete_env.reset().unwrap();

        py.run(
            c_str!(
                r#"
expected_options = {
    "null": None,
    "bool": True,
    "i64": -7,
    "u64": 18446744073709551615,
    "f64": 2.5,
    "string": "hello",
    "list": [1, {"deep": "value"}],
    "map": {"nested": [False, None]},
}

for env in (continuous_env, discrete_env, multibinary_env, multidiscrete_env):
    assert env.reset_calls == [
        {"seed": 13},
        {"seed": 29, "options": expected_options},
        {},
    ]
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_integer_action_envs_accept_real_gymnasium_spaces() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv, RenderMode,
        TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;
    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python NumPy integer action smoke because gymnasium/numpy is not installed"
            );
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class MultiBinaryEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiBinary((2, 2))
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

class MultiDiscreteEnv:
    def __init__(self):
        self.action_space = gym.spaces.MultiDiscrete(
            np.array([[3, 2], [4, 5]], dtype=np.int64),
            start=np.array([[1, 5], [0, 2]], dtype=np.int64),
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        # Gymnasium environments commonly assert this; it refuses a uint64 MultiDiscrete array.
        assert self.action_space.contains(action), action.dtype
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

multibinary_env = MultiBinaryEnv()
multidiscrete_env = MultiDiscreteEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let multibinary_object = locals
            .get_item("multibinary_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multibinary_env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_object,
        )
        .unwrap();
        let action =
            <PyArrayU8 as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = multibinary_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);
        let last_action = multibinary_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);

        let multidiscrete_object = locals
            .get_item("multidiscrete_env")
            .unwrap()
            .unwrap()
            .unbind();
        let mut multidiscrete_env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "real-gymnasium-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_object,
        )
        .unwrap();
        let action =
            <PyArrayUsize as TensorLike<usize>>::from_shape_vec(&[2, 2], vec![2, 6, 3, 4]).unwrap();
        let step = multidiscrete_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 4.0]);
        let last_action = multidiscrete_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<usize>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![2, 6], vec![3, 4]]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multibinary_action_env_passes_array_to_python_step() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    type PyArrayU8 = pyo3::Py<numpy::PyArray<u8, numpy::IxDyn>>;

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
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)
        self.action_space.shape = (2, 2)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0][0]), float(action[1][1])], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiBinaryActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action =
            <PyArrayU8 as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_multidiscrete_action_env_passes_array_to_python_step() {
    use gymnasium_core::{
        Env, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods, PyListMethods},
    };

    type PyArrayUsize = pyo3::Py<numpy::PyArray<usize, numpy::IxDyn>>;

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
        self.action_space.nvec = np.array([3, 2], dtype=np.int64)
        self.action_space.start = np.array([1, 5], dtype=np.int64)
        self.action_space.shape = (2,)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -10.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 10.0], dtype=np.float32)
        self.last_action = None

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        self.last_action = action
        return np.array([float(action[0]), float(action[1])], dtype=np.float32), 0.0, False, False, {}

env = Env()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unwrap().unbind();
        let mut env = PythonMultiDiscreteActionEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "positive-numpy-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyArrayUsize as TensorLike<usize>>::from_vec(vec![2, 6]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 6.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .call_method0("tolist")
            .unwrap()
            .cast_into::<pyo3::types::PyList>()
            .unwrap();
        assert_eq!(last_action.len(), 2);
        assert_eq!(
            last_action.get_item(0).unwrap().extract::<usize>().unwrap(),
            2
        );
        assert_eq!(
            last_action.get_item(1).unwrap().extract::<usize>().unwrap(),
            6
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_noncontiguous_box_bounds() {
    use gymnasium_core::{
        Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike, space::SpaceSampleUniform,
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
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        bounds = np.array(
            [[-1.0, -10.0], [1.0, 10.0], [-0.5, -5.0], [0.5, 5.0]],
            dtype=np.float32,
        )
        self.action_space = Box()
        self.action_space.shape = (2,)
        self.action_space.low = bounds[0::2, 0]
        self.action_space.high = bounds[1::2, 0]
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = bounds[0::2, 1]
        self.observation_space.high = bounds[1::2, 1]

    def reset(self, seed=None):
        return np.array([-10.0, -5.0], dtype=np.float32), {"seed": seed}

    def step(self, action):
        return np.array([10.0, 5.0], dtype=np.float32), 0.0, False, False, {}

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
                env_id: "noncontiguous-box-bounds".to_string(),
                seed: Some(3),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![-10.0, -5.0]);

        let action = env.action_space().sample_seeded(5).unwrap();
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![10.0, 5.0]);
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_noncontiguous_observations() {
    // CarRacing returns `np.transpose` views; the adapter copies them into C order instead of
    // refusing the provider's output.
    use gymnasium_core::{
        Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike, space::SpaceSampleUniform,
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
import numpy as np

Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = Box()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = Box()
        self.observation_space.shape = (2, 3)
        self.observation_space.low = np.full((2, 3), -10.0, dtype=np.float32)
        self.observation_space.high = np.full((2, 3), 10.0, dtype=np.float32)

    def observation(self):
        frame = np.arange(6, dtype=np.float32).reshape(3, 2).T
        assert not frame.flags["C_CONTIGUOUS"]
        return frame

    def reset(self, seed=None):
        return self.observation(), {}

    def step(self, action):
        return self.observation(), 0.0, False, False, {}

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
                env_id: "noncontiguous-observation".to_string(),
                seed: Some(3),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert!(reset.observation.is_contiguous());
        assert_eq!(
            reset.observation.to_vec().unwrap(),
            vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]
        );

        let action = env.action_space().sample_seeded(5).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(
            step.observation.to_vec().unwrap(),
            vec![0.0, 2.0, 4.0, 1.0, 3.0, 5.0]
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_subclassed_box_spaces() {
    use gymnasium_core::{
        Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike, space::SpaceSampleUniform,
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
import numpy as np

Box = type("Box", (), {})

class MyBox(Box):
    pass

class Env:
    def __init__(self):
        self.action_space = MyBox()
        self.action_space.shape = (1,)
        self.action_space.low = np.array([-1.0], dtype=np.float32)
        self.action_space.high = np.array([1.0], dtype=np.float32)
        self.observation_space = MyBox()
        self.observation_space.shape = (2,)
        self.observation_space.low = np.array([-10.0, -5.0], dtype=np.float32)
        self.observation_space.high = np.array([10.0, 5.0], dtype=np.float32)

    def reset(self, seed=None):
        return np.array([0.0, 0.5], dtype=np.float32), {"seed": seed}

    def step(self, action):
        return np.array([1.0, -0.5], dtype=np.float32), 0.0, False, False, {}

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
                env_id: "subclassed-box-spaces".to_string(),
                seed: Some(5),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = env.action_space().sample_seeded(17).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, -0.5]);
    });
}
