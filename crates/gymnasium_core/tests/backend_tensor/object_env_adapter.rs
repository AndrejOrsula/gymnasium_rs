//! Python env adapters over the object (non-NumPy) tensor backend: action/observation round-trips per space family, seed-once policy, and render/close lifecycle.

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_gymnasium_env_runs_without_numpy_rust_feature() {
    use gymnasium_core::{
        BackendKind, Env, PythonEnv, PythonEnvConfig, RenderMode, Space, TensorLike,
        space::SpaceSampleUniform,
    };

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
        assert_eq!(
            reset.observation.metadata().backend,
            BackendKind::PythonObject
        );
        assert_eq!(reset.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&reset.observation));

        let action = env.action_space().sample_seeded(11).unwrap();
        assert_eq!(action.metadata().backend, BackendKind::PythonObject);
        assert_eq!(action.shape().as_ref(), &[1]);
        assert!(env.action_space().contains(&action));

        let step = env.step(action).unwrap();
        assert_eq!(
            step.observation.metadata().backend,
            BackendKind::PythonObject
        );
        assert_eq!(step.observation.shape().as_ref(), &[2]);
        assert!(env.observation_space().contains(&step.observation));

        env.close().unwrap();
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_passes_scalar_int_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonDiscreteActionEnv, PythonEnvConfig, RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python object Discrete metadata smoke because Python NumPy is not \
                 installed"
            );
            return;
        }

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
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None
        self.last_action_type = None

    def reset(self, seed=None):
        self.seed = seed
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        self.last_action_type = type(action).__name__
        return [float(action), 0.25], 1.5, False, False, {"action": action}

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
                env_id: "positive-object-discrete".to_string(),
                seed: Some(13),
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2]).unwrap();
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
/// the exact same episode forever. This is the object-observation-backend twin
/// of `python_numpy_python_envs_apply_configured_seed_only_on_first_reset`.
#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_python_envs_apply_configured_seed_only_on_first_reset() {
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
Discrete = type("Discrete", (), {})
MultiBinary = type("MultiBinary", (), {})
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class SeedTrackingEnv:
    def __init__(self, action_space):
        self.action_space = action_space
        self.observation_space = Box()
        self.observation_space.shape = [2]
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.seeds_seen = []

    def reset(self, seed=None):
        self.seeds_seen.append(seed)
        return [0.0, 0.5], {}

box_action = Box()
box_action.shape = [1]
box_action.low = [-1.0]
box_action.high = [1.0]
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

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_discrete_action_env_accepts_subclassed_spaces() {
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

class MyDiscrete(Discrete):
    pass

class MyBox(Box):
    pass

class Env:
    def __init__(self):
        self.action_space = MyDiscrete()
        self.action_space.n = 3
        self.action_space.start = 1
        self.observation_space = MyBox()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action), -0.5], 0.0, False, False, {}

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
                env_id: "subclassed-discrete-box-spaces".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, -0.5]);

        let last_action: usize = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract()
            .unwrap();
        assert_eq!(last_action, 2);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_integer_action_envs_accept_real_gymnasium_spaces() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiBinaryActionEnv, PythonMultiDiscreteActionEnv,
        RenderMode, TensorLike,
    };
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python object integer action smoke because gymnasium/numpy is not installed"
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
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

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
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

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
                env_id: "real-gymnasium-object-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multibinary_object,
        )
        .unwrap();
        let action =
            <PyTensor<u8> as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = multibinary_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);
        let last_action = multibinary_env
            .env
            .bind(py)
            .getattr("last_action")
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
                env_id: "real-gymnasium-object-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            multidiscrete_object,
        )
        .unwrap();
        let action =
            <PyTensor<usize> as TensorLike<usize>>::from_shape_vec(&[2, 2], vec![2, 6, 3, 4])
                .unwrap();
        let step = multidiscrete_env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 4.0]);
        let last_action = multidiscrete_env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<Vec<usize>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![2, 6], vec![3, 4]]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multibinary_action_env_passes_vector_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiBinaryActionEnv, RenderMode, TensorLike,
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
MultiBinary = type("MultiBinary", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiBinary()
        self.action_space.n = (2, 2)
        self.action_space.shape = (2, 2)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0][0]), float(action[1][1])], 0.0, False, False, {}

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
                env_id: "positive-object-multibinary".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action =
            <PyTensor<u8> as TensorLike<u8>>::from_shape_vec(&[2, 2], vec![1, 0, 0, 1]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![1.0, 1.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<Vec<u8>>>()
            .unwrap();
        assert_eq!(last_action, vec![vec![1, 0], vec![0, 1]]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_multidiscrete_action_env_passes_vector_to_python_step() {
    use gymnasium_core::{
        Env, PyTensor, PythonEnvConfig, PythonMultiDiscreteActionEnv, RenderMode, TensorLike,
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
MultiDiscrete = type("MultiDiscrete", (), {})
Box = type("Box", (), {})

class Env:
    def __init__(self):
        self.action_space = MultiDiscrete()
        self.action_space.nvec = [3, 2]
        self.action_space.start = [1, 5]
        self.action_space.shape = (2,)
        self.observation_space = Box()
        self.observation_space.shape = (2,)
        self.observation_space.low = [-10.0, -10.0]
        self.observation_space.high = [10.0, 10.0]
        self.last_action = None

    def reset(self, seed=None):
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        self.last_action = action
        return [float(action[0]), float(action[1])], 0.0, False, False, {}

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
                env_id: "positive-object-multidiscrete".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let action = <PyTensor<usize> as TensorLike<usize>>::from_vec(vec![2, 6]).unwrap();
        let step = env.step(action).unwrap();
        assert_eq!(step.observation.to_vec().unwrap(), vec![2.0, 6.0]);

        let last_action = env
            .env
            .bind(py)
            .getattr("last_action")
            .unwrap()
            .extract::<Vec<usize>>()
            .unwrap();
        assert_eq!(last_action, vec![2, 6]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_render_close_and_unsupported_space_diagnostics() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!("Skipping Python object env smoke because gymnasium/numpy is not installed");
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class TextBoxEnv:
    def __init__(self):
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-10.0, -10.0], dtype=np.float32),
            high=np.array([10.0, 10.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.closed = False

    def reset(self, seed=None):
        self.seed = seed
        return [0.0, 0.5], {"seed": seed}

    def step(self, action):
        return [float(action[0]), 0.0], 1.25, False, False, {"action": action}

    def render(self):
        return "frame"

    def close(self):
        self.closed = True

class DiscreteActionEnv(TextBoxEnv):
    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Discrete(2)

env = TextBoxEnv()
bad_env = DiscreteActionEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let env_object = locals.get_item("env").unwrap().unbind();
        let mut env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "text-box".to_string(),
                seed: Some(23),
                render_mode: RenderMode::Text,
            },
            env_object,
        )
        .unwrap();

        let reset = env.reset().unwrap();
        assert_eq!(reset.observation.to_vec().unwrap(), vec![0.0, 0.5]);

        let render = env.render().unwrap();
        assert_eq!(render.as_text(), Some("frame"));

        env.close().unwrap();
        let closed: bool = env
            .env
            .bind(py)
            .getattr("closed")
            .unwrap()
            .extract()
            .unwrap();
        assert!(closed);

        let bad_env_object = locals.get_item("bad_env").unwrap().unbind();
        let err = match PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "bad-env".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            bad_env_object,
        ) {
            Ok(_) => panic!("Discrete action space should be rejected"),
            Err(err) => err,
        };
        assert!(
            err.to_string()
                .contains("Discrete Python spaces need typed integer action support")
        );
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_env_render_image_requires_uint8_dtype() {
    use gymnasium_core::{Env, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() || py.import("numpy").is_err() {
            eprintln!(
                "Skipping Python object render dtype smoke because gymnasium/numpy is not \
                 installed"
            );
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class ImageEnv:
    def __init__(self):
        self.action_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.observation_space = gym.spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(self, seed=None):
        return [0.0], {}

    def step(self, action):
        return [float(action[0])], 0.0, False, False, {}

class Uint8ImageEnv(ImageEnv):
    def render(self):
        # A well-formed rgb_array frame: (H, W, 3) uint8.
        return np.array([[[1, 2, 3], [4, 5, 6]]], dtype=np.uint8)

class Float32ImageEnv(ImageEnv):
    def render(self):
        # Same shape, wrong dtype: must be rejected, not silently coerced.
        return np.array([[[0.1, 0.2, 0.3]]], dtype=np.float32)

good_env = Uint8ImageEnv()
bad_env = Float32ImageEnv()
"#
            ),
            Some(&locals),
            Some(&locals),
        )
        .unwrap();

        let good_env_object = locals.get_item("good_env").unwrap().unwrap().unbind();
        let mut good_env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-render-image-uint8".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            good_env_object,
        )
        .unwrap();

        let render = good_env.render().unwrap();
        let image = render
            .opaque_ref::<PyTensor<u8>>()
            .expect("valid uint8 render output should convert to PyTensor<u8>");
        assert_eq!(image.to_vec().unwrap(), vec![1, 2, 3, 4, 5, 6]);

        let bad_env_object = locals.get_item("bad_env").unwrap().unwrap().unbind();
        let mut bad_env = PythonEnv::<f32>::from_py_env(
            PythonEnvConfig {
                env_id: "object-render-image-float32".to_string(),
                seed: None,
                render_mode: RenderMode::Image,
            },
            bad_env_object,
        )
        .unwrap();

        let err = match bad_env.render() {
            Ok(_) => panic!("float32 render output should be rejected, not silently coerced"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("float32"),
            "error should name the offending dtype: {err}"
        );
        assert!(
            err.to_string().contains("uint8"),
            "error should name the expected dtype: {err}"
        );
    });
}

#[cfg(feature = "python")]
#[test]
fn python_custom_render_mode_returns_the_provider_frames() {
    use gymnasium_core::{Env, PythonEnv, PythonEnvConfig, RenderMode};
    use pyo3::{
        Py,
        ffi::c_str,
        types::{PyAny, PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        if py.import("numpy").is_err() {
            eprintln!("Skipping custom render smoke because Python NumPy is not installed");
            return;
        }

        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import numpy as np

Box = type("Box", (), {})

class Env:
    metadata = {"render_modes": ["ansi"]}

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
        # Gymnasium's RenderCollection returns every frame collected since the last call.
        return ["frame-0", "frame-1"]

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
                env_id: "custom-render-list".to_string(),
                seed: None,
                render_mode: "Ansi_List".parse::<RenderMode>().unwrap(),
            },
            env_object,
        )
        .unwrap();
        assert_eq!(
            "Ansi_List".parse::<RenderMode>().unwrap().to_string(),
            "Ansi_List",
            "a custom mode name keeps its case"
        );

        let output = env.render().unwrap();
        let frames = output
            .opaque_ref::<Py<PyAny>>()
            .expect("a custom mode returns the provider's own output");
        let frames: Vec<String> = frames.bind(py).extract().unwrap();
        assert_eq!(frames, ["frame-0", "frame-1"]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_box_actions_reach_python_as_arrays_of_the_space_dtype() {
    use gymnasium_core::{Env, PyTensor, PythonEnv, PythonEnvConfig, RenderMode, TensorLike};
    use pyo3::{
        ffi::c_str,
        types::{PyAnyMethods, PyDict, PyDictMethods},
    };

    pyo3::Python::initialize();
    pyo3::Python::attach(|py| {
        if py.import("gymnasium").is_err() {
            eprintln!("Skipping Box action smoke because gymnasium is not installed");
            return;
        }
        let locals = PyDict::new(py);
        py.run(
            c_str!(
                r#"
import gymnasium as gym
import numpy as np

class Env(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.observation_space = gym.spaces.Box(-10.0, 10.0, (2,), np.float32)
        self.last_dtype = None

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        # CarRacing does the same; a list has no `astype`.
        self.last_dtype = str(action.dtype)
        return action.astype(np.float32), 0.0, False, False, {}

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
                env_id: "object-box-astype".to_string(),
                seed: None,
                render_mode: RenderMode::None,
            },
            env_object,
        )
        .unwrap();
        env.reset().unwrap();
        let action =
            <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2], vec![0.25, -0.5]).unwrap();
        let step = env
            .step(action)
            .expect("a Box action reaches Python as an array");
        assert_eq!(step.observation.to_vec().unwrap(), vec![0.25, -0.5]);
        let dtype = env
            .env
            .bind(py)
            .getattr("last_dtype")
            .unwrap()
            .extract::<String>()
            .unwrap();
        assert_eq!(dtype, "float32");
    });
}
