#[cfg(any(feature = "burn", feature = "candle", feature = "ndarray"))]
use gymnasium_core::space::BoxSpace;
#[cfg(any(
    feature = "burn",
    feature = "candle",
    feature = "ndarray",
    feature = "numpy"
))]
use gymnasium_core::Space;
#[cfg(any(feature = "burn", feature = "candle", feature = "ndarray"))]
use gymnasium_core::{batch_tensors, split_batched_tensor};
#[cfg(any(
    feature = "burn",
    feature = "candle",
    feature = "ndarray",
    feature = "numpy"
))]
use gymnasium_core::{BackendKind, DeviceKind, TensorLike};

#[cfg(feature = "ndarray")]
type ArrayF32 = ndarray::Array<f32, ndarray::IxDyn>;
#[cfg(feature = "ndarray")]
type ArrayI32 = ndarray::Array<i32, ndarray::IxDyn>;

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_from_vec_and_shape_errors_are_fallible() {
    let tensor = <ArrayF32 as TensorLike<f32>>::from_vec(vec![1.0, 2.0, 3.0]).unwrap();
    assert_eq!(tensor.shape(), &[3]);
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0]);

    let bad_shape = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0]);
    assert!(bad_shape.is_err());
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_metadata_scalar_space_and_batch_roundtrip() {
    let scalar = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[], vec![1.5]).unwrap();
    assert_eq!(scalar.shape(), &[] as &[usize]);
    assert_eq!(scalar.to_vec().unwrap(), vec![1.5]);

    let metadata = scalar.metadata();
    assert_eq!(metadata.backend, BackendKind::Ndarray);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.dtype, std::any::type_name::<f32>());
    assert_eq!(metadata.shape, Vec::<usize>::new());
    assert!(metadata.is_contiguous);

    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second = <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();
    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = batch_tensors::<f32, ArrayF32>([&first, &second]).unwrap();
    assert_eq!(batch.shape(), &[2, 2]);
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = split_batched_tensor::<f32, ArrayF32>(&batch, 2, &[2]).unwrap();
    assert_eq!(split[0].to_vec().unwrap(), first.to_vec().unwrap());
    assert_eq!(split[1].to_vec().unwrap(), second.to_vec().unwrap());
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_ensure_contiguous_repacks_view_layout() {
    let mut tensor = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), (0..6).collect())
        .unwrap()
        .reversed_axes();

    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));

    <ArrayI32 as TensorLike<i32>>::ensure_contiguous(&mut tensor).unwrap();

    assert!(<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
    assert_eq!(
        <ArrayI32 as TensorLike<i32>>::as_slice(&tensor).unwrap(),
        &[0, 3, 1, 4, 2, 5]
    );
}

#[cfg(feature = "ndarray")]
#[test]
fn ndarray_to_vec_exports_noncontiguous_views_without_mutating() {
    let tensor = ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), (0..6).collect())
        .unwrap()
        .reversed_axes();

    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
    assert_eq!(tensor.shape(), &[3, 2]);
    assert_eq!(tensor.to_vec().unwrap(), vec![0, 3, 1, 4, 2, 5]);
    assert!(!<ArrayI32 as TensorLike<i32>>::is_contiguous(&tensor));
}

#[cfg(feature = "candle")]
#[test]
fn candle_from_shape_vec_uses_cpu_metadata_and_owned_value_access() {
    let mut tensor =
        <candle_core::Tensor as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0])
            .unwrap();

    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::shape(&tensor).as_ref(),
        &[2, 2]
    );
    assert!(<candle_core::Tensor as TensorLike<f32>>::is_contiguous(
        &tensor
    ));
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&tensor).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let metadata = <candle_core::Tensor as TensorLike<f32>>::metadata(&tensor);
    assert_eq!(metadata.backend, BackendKind::Candle);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.shape, vec![2, 2]);
    assert!(metadata.is_contiguous);

    <candle_core::Tensor as TensorLike<f32>>::ensure_contiguous(&mut tensor).unwrap();

    assert!(<candle_core::Tensor as TensorLike<f32>>::as_slice(&tensor).is_none());
    assert!(<candle_core::Tensor as TensorLike<f32>>::as_slice_mut(&mut tensor).is_none());
}

#[cfg(feature = "candle")]
#[test]
fn candle_spaces_and_batches_can_use_owned_value_export() {
    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first =
        <candle_core::Tensor as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second =
        <candle_core::Tensor as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();

    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = batch_tensors::<f32, candle_core::Tensor>([&first, &second]).unwrap();
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::shape(&batch).as_ref(),
        &[2, 2]
    );
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&batch).unwrap(),
        vec![-0.5, 0.25, 0.75, 1.25]
    );

    let split = split_batched_tensor::<f32, candle_core::Tensor>(&batch, 2, &[2]).unwrap();
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&split[0]).unwrap(),
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&first).unwrap()
    );
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&split[1]).unwrap(),
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&second).unwrap()
    );
}

#[cfg(feature = "burn")]
#[test]
fn burn_ndarray_float_tensors_expose_metadata_spaces_and_batches() {
    type BurnTensor = gymnasium_core::BurnTensor<f32>;
    type RankedBurnTensor2 = burn::tensor::Tensor<burn_ndarray::NdArray<f32>, 2>;

    let mut tensor =
        <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();

    assert_eq!(
        <BurnTensor as TensorLike<f32>>::shape(&tensor).as_ref(),
        &[2, 2]
    );
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    let metadata = tensor.metadata();
    assert_eq!(metadata.backend, BackendKind::Burn);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.shape, vec![2, 2]);
    assert!(metadata.is_contiguous);

    <BurnTensor as TensorLike<f32>>::ensure_contiguous(&mut tensor).unwrap();
    assert!(<BurnTensor as TensorLike<f32>>::as_slice(&tensor).is_none());
    assert!(<BurnTensor as TensorLike<f32>>::as_slice_mut(&mut tensor).is_none());

    let ranked: RankedBurnTensor2 = tensor.clone().into_ranked().unwrap();
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::shape(&ranked).as_ref(),
        &[2, 2]
    );
    assert_eq!(
        <RankedBurnTensor2 as TensorLike<f32>>::to_vec(&ranked).unwrap(),
        vec![1.0, 2.0, 3.0, 4.0]
    );
    let dynamic_roundtrip = BurnTensor::from_ranked(ranked);
    assert_eq!(
        dynamic_roundtrip.to_vec().unwrap(),
        tensor.to_vec().unwrap()
    );

    let space: BoxSpace<f32> = BoxSpace::new_identical_bounds(vec![2], -2.0, 2.0).unwrap();
    let first = <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2], vec![-0.5, 0.25]).unwrap();
    let second = <BurnTensor as TensorLike<f32>>::from_shape_vec(&[2], vec![0.75, 1.25]).unwrap();
    assert!(space.contains(&first));
    assert!(space.contains(&second));

    let batch = batch_tensors::<f32, BurnTensor>([&first, &second]).unwrap();
    assert_eq!(
        <BurnTensor as TensorLike<f32>>::shape(&batch).as_ref(),
        &[2, 2]
    );
    assert_eq!(batch.to_vec().unwrap(), vec![-0.5, 0.25, 0.75, 1.25]);

    let split = split_batched_tensor::<f32, BurnTensor>(&batch, 2, &[2]).unwrap();
    assert_eq!(split[0].to_vec().unwrap(), first.to_vec().unwrap());
    assert_eq!(split[1].to_vec().unwrap(), second.to_vec().unwrap());
}

#[cfg(all(feature = "ndarray", feature = "burn"))]
#[test]
fn tensorlike_from_tensor_converts_ndarray_burn_and_repacks_layout() {
    type BurnTensor = gymnasium_core::BurnTensor<f32>;

    let source: ArrayF32 =
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            .unwrap()
            .reversed_axes();

    assert!(!<ArrayF32 as TensorLike<f32>>::is_contiguous(&source));

    let burn = BurnTensor::from_tensor(source).unwrap();

    assert_eq!(burn.metadata().backend, BackendKind::Burn);
    assert_eq!(burn.metadata().device, DeviceKind::Cpu);
    assert_eq!(burn.shape().as_ref(), &[3, 2]);
    assert_eq!(burn.to_vec().unwrap(), vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);

    let roundtrip = <ArrayF32 as TensorLike<f32>>::from_tensor(burn).unwrap();
    assert_eq!(roundtrip.shape(), &[3, 2]);
    assert_eq!(
        roundtrip.to_vec().unwrap(),
        vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
}

#[cfg(all(feature = "ndarray", feature = "candle"))]
#[test]
fn tensorlike_from_tensor_converts_ndarray_candle_and_repacks_layout() {
    let source: ArrayF32 =
        ndarray::Array::from_shape_vec(ndarray::IxDyn(&[2, 3]), vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
            .unwrap()
            .reversed_axes();

    assert!(!<ArrayF32 as TensorLike<f32>>::is_contiguous(&source));

    let candle = <candle_core::Tensor as TensorLike<f32>>::from_tensor(source).unwrap();

    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::shape(&candle).as_ref(),
        &[3, 2]
    );
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&candle).unwrap(),
        vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );

    let roundtrip = <ArrayF32 as TensorLike<f32>>::from_tensor(candle).unwrap();
    assert_eq!(roundtrip.shape(), &[3, 2]);
    assert_eq!(
        roundtrip.to_vec().unwrap(),
        vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
}

#[cfg(all(feature = "ndarray", feature = "numpy"))]
#[test]
fn tensorlike_from_tensor_converts_ndarray_numpy_and_noncontiguous_views() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let source =
        <ArrayF32 as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let py_array = <PyArrayF32 as TensorLike<f32>>::from_tensor(source).unwrap();
    assert_eq!(py_array.metadata().backend, BackendKind::NumPy);
    assert_eq!(py_array.shape().as_ref(), &[2, 2]);

    let roundtrip = <ArrayF32 as TensorLike<f32>>::from_tensor(py_array).unwrap();
    assert_eq!(roundtrip.shape(), &[2, 2]);
    assert_eq!(roundtrip.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float32').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f32, numpy::IxDyn>>()
            .unwrap();

        let converted =
            <ArrayF32 as TensorLike<f32>>::from_tensor(view.to_owned().unbind()).unwrap();

        assert_eq!(converted.shape(), &[2, 2]);
        assert_eq!(converted.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
    });
}

#[cfg(all(feature = "candle", feature = "numpy"))]
#[test]
fn tensorlike_from_tensor_converts_candle_numpy_directly() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let candle =
        <candle_core::Tensor as TensorLike<f32>>::from_shape_vec(&[2, 2], vec![0.5, 1.5, 2.5, 3.5])
            .unwrap();
    let py_array = <PyArrayF32 as TensorLike<f32>>::from_tensor(candle).unwrap();

    assert_eq!(py_array.metadata().backend, BackendKind::NumPy);
    assert_eq!(py_array.shape().as_ref(), &[2, 2]);
    assert_eq!(py_array.to_vec().unwrap(), vec![0.5, 1.5, 2.5, 3.5]);

    let candle_roundtrip = <candle_core::Tensor as TensorLike<f32>>::from_tensor(py_array).unwrap();
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::shape(&candle_roundtrip).as_ref(),
        &[2, 2]
    );
    assert_eq!(
        <candle_core::Tensor as TensorLike<f32>>::to_vec(&candle_roundtrip).unwrap(),
        vec![0.5, 1.5, 2.5, 3.5]
    );
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_shape_errors_and_contiguity_repair_are_fallible() {
    type PyArrayF64 = pyo3::Py<numpy::PyArray<f64, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let bad_shape = <PyArrayF64 as TensorLike<f64>>::from_shape_vec(&[2, 2], vec![1.0, 2.0, 3.0]);
    assert!(bad_shape.is_err());

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float64').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f64, numpy::IxDyn>>()
            .unwrap();
        let mut tensor = view.to_owned().unbind();

        assert!(!<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));

        <PyArrayF64 as TensorLike<f64>>::ensure_contiguous(&mut tensor).unwrap();

        assert!(<PyArrayF64 as TensorLike<f64>>::is_contiguous(&tensor));
        assert_eq!(
            <PyArrayF64 as TensorLike<f64>>::as_slice(&tensor).unwrap(),
            &[0.0, 2.0, 3.0, 5.0]
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_to_vec_exports_noncontiguous_views_without_mutating() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let view = py
            .eval(
                c_str!("__import__('numpy').arange(6, dtype='float32').reshape(2, 3)[:, ::2]"),
                None,
                None,
            )
            .unwrap()
            .cast_into::<numpy::PyArray<f32, numpy::IxDyn>>()
            .unwrap();
        let tensor = view.to_owned().unbind();

        assert!(!<PyArrayF32 as TensorLike<f32>>::is_contiguous(&tensor));
        assert_eq!(tensor.shape().as_ref(), &[2, 2]);
        assert_eq!(tensor.to_vec().unwrap(), vec![0.0, 2.0, 3.0, 5.0]);
        assert!(!<PyArrayF32 as TensorLike<f32>>::is_contiguous(&tensor));
    });
}

#[cfg(feature = "numpy")]
#[test]
fn numpy_scalar_metadata_and_dtype_mismatch_are_explicit() {
    type PyArrayF32 = pyo3::Py<numpy::PyArray<f32, numpy::IxDyn>>;

    pyo3::Python::initialize();

    let scalar = <PyArrayF32 as TensorLike<f32>>::from_shape_vec(&[], vec![1.5]).unwrap();
    assert_eq!(scalar.shape().as_ref(), &[] as &[usize]);
    assert_eq!(scalar.to_vec().unwrap(), vec![1.5]);

    let metadata = scalar.metadata();
    assert_eq!(metadata.backend, BackendKind::NumPy);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.dtype, std::any::type_name::<f32>());
    assert_eq!(metadata.shape, Vec::<usize>::new());
    assert!(metadata.is_contiguous);

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let float64_array = py
            .eval(
                c_str!("__import__('numpy').array([1.0], dtype='float64')"),
                None,
                None,
            )
            .unwrap();
        let dtype_error = float64_array.cast_into::<numpy::PyArray<f32, numpy::IxDyn>>();
        assert!(dtype_error.is_err());
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_gymnasium_env_observations_use_numpy_conversion() {
    use gymnasium_core::{space::SpaceSampleUniform, Env, PythonEnv, PythonEnvConfig, RenderMode};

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

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_discrete_action_env_rejects_negative_start() {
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

        assert!(
            err.to_string()
                .contains("Discrete action space start must be a non-negative usize"),
            "unexpected error: {err}"
        );
    });
}

#[cfg(feature = "numpy")]
#[test]
fn python_numpy_env_accepts_noncontiguous_box_bounds() {
    use gymnasium_core::{
        space::SpaceSampleUniform, Env, PythonEnv, PythonEnvConfig, RenderMode, TensorLike,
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

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_object_tensor_converts_lists_and_numpy_protocol_without_numpy_feature() {
    use gymnasium_core::{BackendKind, DeviceKind, PyTensor, TensorLike};

    pyo3::Python::initialize();

    let tensor = <PyTensor<f32> as TensorLike<f32>>::from_shape_vec(&[2], vec![1.0, 2.5])
        .expect("Python list tensor should be constructible without the numpy Rust feature");
    assert_eq!(tensor.shape().as_ref(), &[2]);
    assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.5]);

    let metadata = tensor.metadata();
    assert_eq!(metadata.backend, BackendKind::PythonObject);
    assert_eq!(metadata.device, DeviceKind::Cpu);
    assert_eq!(metadata.shape, vec![2]);
    assert!(metadata.is_contiguous);

    pyo3::Python::attach(|py| {
        use pyo3::ffi::c_str;

        let Ok(array) = py.eval(
            c_str!("__import__('numpy').array([[1.0, 2.0], [3.0, 4.0]], dtype='float32')"),
            None,
            None,
        ) else {
            eprintln!("Skipping NumPy protocol smoke because Python NumPy is not installed");
            return;
        };

        let tensor = PyTensor::<f32>::from_py_any(&array).unwrap();
        assert_eq!(tensor.shape().as_ref(), &[2, 2]);
        assert_eq!(tensor.to_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
    });
}

#[cfg(all(feature = "python", not(feature = "numpy")))]
#[test]
fn python_gymnasium_env_runs_without_numpy_rust_feature() {
    use gymnasium_core::{
        space::SpaceSampleUniform, BackendKind, Env, PythonEnv, PythonEnvConfig, RenderMode, Space,
        TensorLike,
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

        assert!(
            err.to_string()
                .contains("Discrete action space start must be a non-negative usize"),
            "unexpected error: {err}"
        );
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
        assert_eq!(render.as_any().downcast_ref::<String>().unwrap(), "frame");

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
        assert!(err
            .to_string()
            .contains("Discrete Python spaces need typed integer action support"));
    });
}
